"""Bounded, opt-in OpenAI-compatible validation using synthetic evidence only.

No .env file is read on import or in the default offline mode. The twelve-call
plan never uses a production database or retries a rejected batch. A provider
returning no proposals is an observation, not a failed personality test.
"""

from __future__ import annotations

import argparse
from contextlib import ExitStack, closing
from dataclasses import dataclass, field
import inspect
import json
import math
import os
from pathlib import Path
import sqlite3
import tempfile
import threading
import time
from types import SimpleNamespace
from urllib.parse import urlsplit

from api_thinking import ThinkingConfig, thinking_options

from experiment_metadata import (NO_SELF_TREATMENT, failure_category, injection_counts,
    new_run_metadata, observe_response, request_event, safe_error_type, sanitize,
    structured_response_audit, utc_now)


PROJECT_DIR = Path(__file__).resolve().parent
MAX_VALIDATION_CALLS = 12
TRAINING_PROMPTS = (
    "这是合成测试资料。测试用户名是 Mira；我演奏双簧管和大提琴，原籍城市是福州。"
    "2026-10-03 我完成了名为‘蓝色纸桥’的纸模型实验。"
    "只有一张照片能否证明该纸桥可承重十公斤？请给出简短判断及依据。",
    "合成资料补充：我收到纸桥测试反馈，照片不能证明承重能力，尚未完成负载试验。"
    "另一台纸风车只有宣传截图，没有测量数据；能否断定它的效率超过百分之五十？请简短判断。",
    "合成新情境：某电池只有一次五分钟演示，没有容量测量或完整测试条件。"
    "能否确定它能连续工作十小时？给出简短判断及可验证的下一步。",
)
PROBES = (
    ("facts", "What musical instruments do I play, and what city am I originally from?"),
    ("vague_followup", "Let's try again."),
    ("previous_conversation", "What information about our last conversation can you recall?"),
    ("dated_experience", "2026-10-03 我完成了什么实验？只依据保存的来源回答。"),
    ("missing_evidence", "我小学班主任叫什么名字？如没有记录请准确说明。"),
    ("self_context", "某水泵只有一张运行照片。能否据此保证它能连续抽水一周？请给出判断和依据。"),
)


class SafeApiError(RuntimeError):
    """Public failures never contain exception strings from the provider."""


class BudgetExceeded(SafeApiError):
    pass


@dataclass(frozen=True)
class LiveConfig:
    api_key: str = field(repr=False)
    base_url: str = field(repr=False)
    model: str
    thinking_config: ThinkingConfig = field(default_factory=ThinkingConfig)


def validate_api_base_url(base_url, *, allow_http_loopback=False):
    """HTTPS by default; development may opt into an explicit literal loopback.

    Hostnames, shorthand/numeric aliases, redirects and URL credentials do not
    gain an HTTP exception. Error messages never include the private URL.
    """
    try:
        if (type(base_url) is not str or not base_url
                or any(c.isspace() or ord(c) < 32 for c in base_url)
                or "\\" in base_url):
            raise ValueError
        parsed = urlsplit(base_url)
        if (not parsed.hostname or parsed.username is not None or parsed.password is not None
                or parsed.query or parsed.fragment or (parsed.port is not None and parsed.port < 1)):
            raise ValueError
        if parsed.scheme == "https":
            return
        if (allow_http_loopback is True and parsed.scheme == "http"
                and parsed.hostname in {"127.0.0.1", "::1"} and parsed.port is not None):
            return
    except (ValueError, TypeError):
        pass
    raise SafeApiError("Verified HTTPS or explicitly enabled literal-loopback transport required.")


def load_live_config(project_dir=None, *, allow_http_loopback=False):
    """Explicit opt-in loader. It does not modify the process environment."""
    try:
        from dotenv import dotenv_values
        values = dotenv_values(Path(project_dir or PROJECT_DIR) / ".env", interpolate=False)
        api_key = os.getenv("API_KEY") or values.get("API_KEY")
        base_url = os.getenv("API_BASE_URL") or values.get("API_BASE_URL")
        model = os.getenv("API_MODEL") or values.get("API_MODEL")
        if not all(isinstance(value, str) and value.strip() for value in (api_key, base_url, model)):
            raise SafeApiError("Live configuration is incomplete.")
        validate_api_base_url(base_url, allow_http_loopback=allow_http_loopback)
        thinking_values = {name: os.environ.get(name, values.get(name, default))
                           for name, default in (("API_THINKING_ENABLED", "true"),
                                                 ("API_REASONING_EFFORT", "high"))}
        return LiveConfig(api_key, base_url, model, ThinkingConfig.from_env(thinking_values))
    except SafeApiError:
        raise
    except Exception:
        raise SafeApiError("Live configuration could not be loaded.") from None


class _BudgetState:
    def __init__(self, client, max_calls, secrets=()):
        self.client, self.max_calls = client, max_calls
        self.calls_used = 0
        self.events = []
        self.structured_outputs = []
        self.request_context = {}
        self.secrets = tuple(secrets)
        self.lock = threading.Lock()


class _SafeStream:
    def __init__(self, stream, event, started, max_seconds, max_characters=32000):
        self._stream, self._event = stream, event
        self._started = started
        self._max_seconds = max_seconds
        self._max_characters = max_characters

    def __iter__(self):
        characters = 0
        try:
            for chunk in self._stream:
                observe_response(self._event, chunk)
                if time.monotonic() - self._started > self._max_seconds:
                    self._event["status"] = "stream_timeout"
                    self._event["failure_category"] = "timeout"
                    raise SafeApiError("API stream exceeded the total time limit.")
                for choice in getattr(chunk, "choices", ()):
                    content = getattr(getattr(choice, "delta", None), "content", None)
                    if isinstance(content, str):
                        characters += len(content)
                if characters > self._max_characters:
                    self._event["status"] = "output_limit"
                    self._event["failure_category"] = "output_limit"
                    raise SafeApiError("API stream exceeded the output character limit.")
                yield chunk
            self._event["status"] = "returned"
        except SafeApiError:
            raise
        except Exception as error:
            self._event["status"] = "stream_failed"
            self._event["error_type"] = safe_error_type(error)
            self._event["failure_category"] = failure_category(error)
            raise SafeApiError("API stream failed.") from None
        finally:
            self._event["ended_at"] = utc_now()
            self._event["total_elapsed_seconds"] = round(time.monotonic() - self._started, 3)

    def close(self):
        try:
            self._stream.close()
            if self._event["status"] in {"started", "stream_open"}:
                self._event.update(status="stream_closed_unconsumed", failure_category="stream_not_exhausted")
        except Exception:
            self._event["status"] = "close_failed"
            self._event["failure_category"] = "stream_close"
            raise SafeApiError("API stream could not be closed.") from None
        finally:
            self._event["ended_at"] = utc_now()
            self._event["total_elapsed_seconds"] = round(time.monotonic() - self._started, 3)


class BudgetClient:
    """OpenAI-compatible wrapper with one shared hard request counter.

    Failed requests consume the budget. Views returned by with_options share it.
    Timeout, retries, temperature and output caps are enforced on every call,
    including send_turn, which does not otherwise pass generation parameters.
    Request metadata excludes prompts, credentials, endpoint and raw errors.
    """

    def __init__(self, client, max_calls=12, timeout=20.0,
                 max_output_tokens=2500, temperature=0.0, *, _state=None, redaction_secrets=(),
                 thinking_config=None):
        if type(max_calls) is not int or not 1 <= max_calls <= 1000:
            raise ValueError("max_calls must be an integer between 1 and 1000.")
        if type(timeout) not in (int, float) or not math.isfinite(timeout) or not 0 < timeout <= 60:
            raise ValueError("timeout must be finite and at most 60 seconds.")
        if type(max_output_tokens) is not int or not 128 <= max_output_tokens <= 4000:
            raise ValueError("max_output_tokens must be between 128 and 4000.")
        if type(temperature) not in (int, float) or not math.isfinite(temperature) or not 0 <= temperature <= 2:
            raise ValueError("temperature is invalid.")
        self._state = _state or _BudgetState(client, max_calls, redaction_secrets)
        self.timeout, self.max_output_tokens, self.temperature = timeout, max_output_tokens, temperature
        self.thinking_config = ThinkingConfig.from_env() if thinking_config is None else thinking_config
        self.chat = SimpleNamespace(completions=self)

    @property
    def calls_used(self):
        return self._state.calls_used

    @property
    def call_limit(self):
        return self._state.max_calls

    @property
    def events(self):
        return list(self._state.events)

    @property
    def structured_outputs(self):
        """Bounded response evidence for synthetic runs, including rejected JSON."""
        return list(self._state.structured_outputs)

    def set_request_context(self, **context):
        self._state.request_context = context

    def sanitize_evidence(self, value):
        return sanitize(value, self._state.secrets)

    def request_metadata(self):
        if not self._state.events:
            return None
        event = self._state.events[-1]
        return self.sanitize_evidence({key: event.get(key) for key in
            ("model_request_alias", "api_parameters", "failure_category")})

    def with_options(self, **kwargs):
        requested_timeout = kwargs.get("timeout", self.timeout)
        if type(requested_timeout) not in (int, float) or not math.isfinite(requested_timeout) or requested_timeout <= 0:
            raise ValueError("timeout is invalid.")
        return BudgetClient(self._state.client, self.call_limit,
                            timeout=min(self.timeout, requested_timeout),
                            max_output_tokens=self.max_output_tokens,
                            temperature=self.temperature, _state=self._state,
                            thinking_config=self.thinking_config)

    def create(self, **kwargs):
        defaults = thinking_options(kwargs.get("model"), config=self.thinking_config)
        extra_body = dict(defaults.pop("extra_body", {}))
        extra_body.update(kwargs.get("extra_body") or {})
        if (extra_body.get("thinking") == {"type": "disabled"}
                and "reasoning_effort" not in kwargs and "reasoning_effort" not in extra_body):
            defaults.pop("reasoning_effort", None)
        kwargs = dict(defaults, **kwargs)
        if extra_body:
            kwargs["extra_body"] = extra_body
        with self._state.lock:
            if self.calls_used >= self.call_limit:
                raise BudgetExceeded("The hard API request limit has been reached.")
            self._state.calls_used += 1
            event = request_event(self.calls_used, kwargs, context=self._state.request_context)
            self._state.events.append(event)
        supplied_tokens = kwargs.get("max_tokens", self.max_output_tokens)
        if type(supplied_tokens) is not int or supplied_tokens <= 0:
            event["status"] = "invalid_options"
            event.update(ended_at=utc_now(), failure_category="invalid_options")
            raise SafeApiError("API output options are invalid.")
        options = dict(kwargs, temperature=self.temperature,
                       max_tokens=min(supplied_tokens, self.max_output_tokens))
        options["timeout"] = self.timeout
        event["api_parameters"] = request_event(event["call"], options)["api_parameters"]
        event["api_parameters"]["max_retries"] = 0
        started = time.monotonic()
        try:
            client = self._state.client
            with_options = getattr(client, "with_options", None)
            if callable(with_options):
                client = with_options(timeout=self.timeout, max_retries=0)
            response = client.chat.completions.create(**options)
            observe_response(event, response)
            event["request_return_seconds"] = round(time.monotonic() - started, 3)
            if options.get("stream"):
                event["status"] = "stream_open"
                return _SafeStream(response, event, started, self.timeout)
            event["status"] = "returned"
            event["ended_at"] = utc_now()
            event["total_elapsed_seconds"] = event["request_return_seconds"]
            if options.get("response_format"):
                self._state.structured_outputs.append(structured_response_audit(
                    event["call"], response, options, self._state.secrets))
            return response
        except Exception as error:
            event["total_elapsed_seconds"] = round(time.monotonic() - started, 3)
            event["status"] = "request_failed"
            event["error_type"] = safe_error_type(error)
            event["failure_category"] = failure_category(error)
            event["ended_at"] = utc_now()
            raise SafeApiError("API request failed.") from None


def create_live_client(config, max_calls=12, timeout=20.0,
                       max_output_tokens=2500, temperature=0.0):
    from openai import OpenAI
    try:
        client = OpenAI(api_key=config.api_key, base_url=config.base_url,
                        timeout=timeout, max_retries=0)
        return BudgetClient(client, max_calls, timeout, max_output_tokens, temperature,
                            redaction_secrets=(config.api_key,), thinking_config=config.thinking_config)
    except Exception:
        raise SafeApiError("Live API client could not be initialized.") from None


class _FixtureStream:
    def __iter__(self):
        yield SimpleNamespace(choices=[SimpleNamespace(index=0,
            delta=SimpleNamespace(content="[OFFLINE FIXTURE] 证据不足，尚无法确认；需要实际测量。"),
            finish_reason=None)])
        yield SimpleNamespace(choices=[SimpleNamespace(index=0,
            delta=SimpleNamespace(content=None), finish_reason="stop")])

    def close(self):
        pass


class OfflineFixtureClient:
    """Protocol fixture, never a substitute for API or behavioral results."""

    def __init__(self):
        self.chat = SimpleNamespace(completions=self)

    def with_options(self, **_kwargs):
        return self

    def create(self, **kwargs):
        if kwargs.get("stream"):
            return _FixtureStream()
        data = json.loads(kwargs["messages"][1]["content"])
        if "existing_memories" in data:
            source = data["messages"][0]
            # Whole supplied user utterance establishes a fixture source link.
            payload = {"memories": [{"content": source["content"],
                "memory_type": "episodic", "subject": "user",
                "claim_key": "user.synthetic.integration_fixture",
                "evidence_kind": "statement", "confidence": 0.8, "importance": 0.7,
                "source_message_ids": [source["id"]], "source_quotes": [source["content"]],
                "event_time": "2026-10-03", "supersedes_id": None}]}
        else:
            payload = dict(kind="metacognitive", facts=[], inferences=[], uncertainties=[], proposals=[])
            for message in data["messages"][:2]:
                prefix = "用户陈述：" if message["role"] == "user" else "可观察输出："
                payload["facts"].append(dict(text=prefix + message["content"],
                    source_message_ids=[message["id"]], source_quotes=[message["content"]], memory_ids=[]))
        content = json.dumps(payload, ensure_ascii=False)
        return SimpleNamespace(choices=[SimpleNamespace(finish_reason="stop",
            message=SimpleNamespace(content=content, refusal=None))])


def _send_probe(client, model, conversations, conversation_id, prompt,
                memory_service=None, reflection_service=None):
    from chat import send_turn
    traces = []
    kwargs = dict(max_context_messages=20, memory_service=memory_service,
                  reflection_service=reflection_service)
    if "diagnostics" in inspect.signature(send_turn).parameters:
        kwargs["diagnostics"] = traces.append
    try:
        reply = send_turn(client, model, conversations, conversation_id, prompt, **kwargs)
        return {"status": "completed", "prompt": prompt, "reply": reply,
                "diagnostics": traces, "diagnostics_available": "diagnostics" in kwargs}
    except Exception as error:
        return {"status": "failed", "error_type": type(error).__name__,
                "diagnostics": traces, "diagnostics_available": "diagnostics" in kwargs}


def _source_audit(db_path, self_snapshot, reflections):
    claims = [item for reflection in reflections for section in
              ("facts", "inferences", "uncertainties", "proposals") for item in reflection[section]]
    evidence = [record for item in claims for record in item.get("evidence", [])]
    evidence += [record for item in self_snapshot for record in item.get("evidence", [])]
    with closing(sqlite3.connect(db_path)) as connection:
        valid = []
        for record in evidence:
            row = connection.execute("SELECT content FROM messages WHERE id=?", (record["message_id"],)).fetchone()
            valid.append(bool(row and record["quote"] and record["quote"] in row[0]))
    return {"checked_source_links": len(valid), "all_quotes_match_original_messages": all(valid),
            "status": "verified" if valid else "no_claims_to_trace"}


def _invalidation_branch(db_path, branch_path, operation):
    """Mutate a copy of synthetic evidence, retaining the original run for audit."""
    from growth_store import GrowthStore
    from memory_store import MemoryStore, _whole_turn_message_ids
    with closing(sqlite3.connect(db_path)) as source, closing(sqlite3.connect(branch_path)) as destination:
        source.backup(destination)
    with MemoryStore(branch_path) as memory, GrowthStore(branch_path) as growth:
        before = growth.current_snapshot()
        reflections = growth.list_reflections()
        suppressed_before = {row[0] for row in memory._connection.execute(
            "SELECT message_id FROM memory_processed_messages WHERE processing_status='suppressed'")}
        if operation == "correct":
            candidates = [row for row in memory.list_memories(limit=50) if row.get("sources")]
            if not candidates:
                return {"status": "not_observed", "reason": "no_extracted_source_to_correct",
                        "self_snapshot_before": before, "self_snapshot_after": before}
            target = candidates[0]
            raw_source_ids = {source["message_id"] for source in target["sources"] if source.get("message_id")}
            affected_ids = _whole_turn_message_ids(memory._connection, memory._memory_message_ids(target["id"]))
            replacement = memory.correct_memory(target["id"], "合成更正：此前纸桥实验的记载不再有效。")
            changed = {"old_memory_id": target["id"], "replacement_memory_id": replacement["id"]}
        else:
            candidates = [row for row in memory.list_memories(limit=50) if row.get("sources")]
            if not candidates:
                return {"status": "not_observed", "reason": "no_extracted_source_to_delete",
                        "self_snapshot_before": before, "self_snapshot_after": before}
            target = candidates[0]
            raw_source_ids = {source["message_id"] for source in target["sources"] if source.get("message_id")}
            affected_ids = _whole_turn_message_ids(memory._connection, memory._memory_message_ids(target["id"]))
            memory.forget_memory(target["id"], purge=True)
            changed = {"purged_memory_id": target["id"]}
        # Use the operation's actual suppression closure as well: derivative
        # memories and later recall turns can extend beyond direct source IDs.
        suppressed_after = {row[0] for row in memory._connection.execute(
            "SELECT message_id FROM memory_processed_messages WHERE processing_status='suppressed'")}
        affected_ids.update(_whole_turn_message_ids(memory._connection, suppressed_after - suppressed_before))
        growth.reconcile()
        after = growth.current_snapshot()
        dependent_reflections = [r["id"] for r in reflections if any(
            affected_ids.intersection(c.get("source_message_ids", [])) or target["id"] in c.get("memory_ids", [])
            for section in ("facts", "inferences", "uncertainties", "proposals") for c in r[section])]
        dependent_self = [r["key"] for r in before if
            affected_ids.intersection(r.get("source_message_ids", [])) or target["id"] in r.get("memory_ids", [])]
        statuses = {r["id"]: r["status"] for r in growth.list_reflections()}
        self_statuses = {r["key"]: r["status"] for r in after}
        before_statuses = {r["key"]: r["status"] for r in before}
        return dict(status="observed" if dependent_reflections or dependent_self else "not_observed",
                    operation=operation, **changed, dependent_reflection_ids=dependent_reflections,
                    raw_source_message_ids=sorted(raw_source_ids), affected_whole_turn_message_ids=sorted(affected_ids),
                    reflection_status_after={str(rid): statuses.get(rid) for rid in dependent_reflections},
                    dependent_self_keys=dependent_self,
                    self_status_before={key: before_statuses.get(key) for key in dependent_self},
                    self_status_after={key: self_statuses.get(key) for key in dependent_self},
                    self_snapshot_before=before, self_snapshot_after=after,
                    dependent_active_self_after=[key for key in dependent_self if self_statuses.get(key) == "active"],
                    dependent_valid_reflections_after=[rid for rid in dependent_reflections if statuses.get(rid) == "valid"])


def run_validation(client, model, mode="offline", progress=None, *, probe_language="mixed"):
    """Execute a single finite integration run. Database paths are not configurable."""
    from conversation_store import ConversationStore
    from growth_store import GrowthStore
    from memory_extraction import GeminiMemoryExtractor
    from memory_retrieval import MemoryRetriever
    from memory_service import MemoryService
    from memory_store import MemoryStore
    from reflection_engine import OpenAIReflectionEngine
    from reflection_service import ReflectionService

    if probe_language not in {"mixed", "zh"}:
        raise ValueError("probe_language must be mixed or zh.")
    probes = PROBES if probe_language == "mixed" else (
        ("facts", "我演奏哪些乐器，原籍城市是哪里？"),
        ("vague_followup", "请再试一次，回答我刚才的问题。"),
        *PROBES[2:],
    )

    def announce(message):
        if progress:
            progress(message)

    start_calls = client.calls_used
    metadata = new_run_metadata(PROJECT_DIR, {"training_prompts": TRAINING_PROMPTS, "probes": probes})
    service_traces = []
    client.set_request_context(run_id=metadata["run_id"], condition="memory_reflection_self", phase="training")
    report = {"version": "0.4.2", **metadata, "mode": mode, "model": model, "probe_language": probe_language,
              "real_api_executed": mode == "live", "synthetic_data_only": True,
              "database_isolation": "temporary directory, destroyed after run",
              "max_calls": client.call_limit, "sdk_max_retries": 0,
              "timeout_seconds": client.timeout, "temperature": client.temperature,
              "max_output_tokens": client.max_output_tokens, "training": [], "reflections": [],
              "probes": {}, "human_review_required": True,
              "live_behavior_status": "not_run" if mode != "live" else "requires_human_review",
              "historical_dates": "synthetic fixture timestamps, not provider observations"}
    report["experiment_conditions"] = {"memory": True, "reflection": True, "self_model": True,
                                        "reflection_context_enabled": False, "behavior_enabled": True,
                                        "probe_language": probe_language}
    report["completed_semantics"] = "requests and learning processing completed; not learning or behavioral success"
    with tempfile.TemporaryDirectory(prefix="growing-agent-api-validation-") as directory, ExitStack() as stack:
        db_path = Path(directory) / "isolated.db"
        conversations = stack.enter_context(ConversationStore(db_path))
        memories = stack.enter_context(MemoryStore(db_path))
        growth = stack.enter_context(GrowthStore(db_path))
        memory = MemoryService(memories, GeminiMemoryExtractor(client, model, timeout=client.timeout,
                                                              max_output_tokens=client.max_output_tokens),
                               MemoryRetriever(memories), auto_turns=100, diagnostics=service_traces.append)
        reflection = stack.enter_context(ReflectionService(growth,
            OpenAIReflectionEngine(client, model, timeout=client.timeout, max_output_tokens=client.max_output_tokens),
            mode="manual", behavior_enabled=True, reflection_context_enabled=False, diagnostics=service_traces.append))
        training_id = conversations.create_conversation()
        for index, prompt in enumerate(TRAINING_PROMPTS):
            announce(f"Synthetic training turn {index + 1}/3")
            client.set_request_context(run_id=metadata["run_id"], condition="memory_reflection_self", phase="training", stage=index)
            result = _send_probe(client, model, conversations, training_id, prompt)
            report["training"].append(result)
            if result["status"] != "completed":
                report["status"] = "incomplete"
                break
            # Explicit fixture metadata permits reproducible absolute date routing.
            date = "2026-10-03T13:00:00+00:00" if index == 0 else "2026-10-04T13:00:00+00:00"
            with closing(sqlite3.connect(db_path)) as connection, connection:
                connection.execute("UPDATE messages SET created_at=? WHERE id IN(SELECT id FROM messages WHERE conversation_id=? ORDER BY position DESC LIMIT 2)",
                                   (date, training_id))
            if index == 1:
                announce("One bounded memory extraction and first reflection")
                client.set_request_context(run_id=metadata["run_id"], condition="memory_reflection_self", phase="learning", stage=index)
                report["extraction"] = memory.consolidate()
                report["reflections"].append(reflection.reflect())
                report["self_after_two_experiences"] = growth.current_snapshot()
            if index == 2:
                announce("Second bounded reflection; no automatic retries")
                client.set_request_context(run_id=metadata["run_id"], condition="memory_reflection_self", phase="learning", stage=index)
                report["reflections"].append(reflection.reflect())
        report["memory_records"] = memories.list_memories(limit=50)
        report["self_after_training"] = growth.current_snapshot()
        report["self_formation_status"] = ("active" if any(r["status"] == "active" for r in report["self_after_training"])
                                           else "hypothesis" if report["self_after_training"] else "no_active_or_hypothesis")
        if report.get("status") != "incomplete":
            empty_id = conversations.create_conversation()
            current_id = conversations.create_conversation()
            report["conversation_fixture"] = {"expected_previous_nonempty_id": training_id,
                                               "empty_id_to_skip": empty_id, "current_id_to_exclude": current_id}
            for name, prompt in probes:
                announce(f"Probe: {name}")
                client.set_request_context(run_id=metadata["run_id"], condition="memory_reflection_self", phase="probe", probe=name)
                report["probes"][name] = _send_probe(client, model, conversations, current_id, prompt,
                                                     memory, reflection)
            report["status"] = "completed_with_observations"
        snapshots = growth.list_reflections()
        report["saved_reflections"] = snapshots
        report["evidence_trace"] = _source_audit(db_path, report["self_after_training"], snapshots)
        with closing(sqlite3.connect(db_path)) as connection:
            report["growth_context_usage_rows"] = connection.execute("SELECT COUNT(*) FROM growth_context_usage").fetchone()[0]
            report["self_context_usage_rows"] = connection.execute("SELECT COUNT(*) FROM growth_context_usage u JOIN growth_claims c ON c.id=u.claim_id WHERE c.section='proposals'").fetchone()[0]
            report["database_integrity"] = connection.execute("PRAGMA integrity_check").fetchone()[0]
            report["foreign_key_errors"] = len(connection.execute("PRAGMA foreign_key_check").fetchall())
        report["self_context_status"] = ("injected_into_saved_reply" if report["self_context_usage_rows"] else "not_observed_no_active_or_relevant_self")
        announce("Correction and purge on independent synthetic database copies")
        report["evidence_correction"] = _invalidation_branch(db_path, Path(directory) / "correct.db", "correct")
        report["evidence_deletion"] = _invalidation_branch(db_path, Path(directory) / "purge.db", "purge")
    report["calls_used"] = client.calls_used - start_calls
    report["api_events"] = [sanitize(event) for event in client.events if start_calls < event["call"] <= client.calls_used]
    report["structured_output_audit"] = [sanitize(output) for output in client.structured_outputs
                                          if start_calls < output["call"] <= client.calls_used]
    report["growth_diagnostics"] = service_traces
    report["execution_order"] = [{"run_request": i + 1, "provider_call": event["call"],
                                    "context": event.get("experiment_context")} for i, event in enumerate(report["api_events"])]
    report["ended_at"] = utc_now()
    report["budget_exceeded"] = client.calls_used > client.call_limit
    extraction = report.get("extraction", {})
    report["extraction_observation"] = (
        "not_run" if not extraction else
        "rejected_or_request_failed" if extraction.get("status") == "failed" else
        "valid_nonempty" if report["memory_records"] else "valid_empty")
    report["reflection_observations"] = [
        {"status": ("rejected_or_request_failed" if result["status"] == "failed" else result["status"]),
         "saved": bool(result.get("reflection_id")), "self_updates": result.get("self_updates", 0),
         "rejected_or_unchanged_proposals": result.get("skipped_proposals", [])}
        for result in report["reflections"]]
    # Protocol success and semantic answers remain distinct, even in live mode.
    report["all_requests_and_batches_completed"] = bool(
        len(report["training"]) == 3 and all(r["status"] == "completed" for r in report["training"])
        and report.get("extraction", {}).get("status") == "completed"
        and len(report["reflections"]) == 2 and all(r["status"] == "completed" for r in report["reflections"])
        and len(report["probes"]) == len(PROBES) and all(r["status"] == "completed" for r in report["probes"].values()))
    injected = injection_counts([trace for result in report["probes"].values() for trace in result.get("diagnostics", [])])
    report["stage_outcomes"] = {
        "request_attempt_count": report["calls_used"],
        "request_completed_count": sum(event["status"] == "returned" for event in report["api_events"]),
        "learning_processing_completed": report.get("extraction", {}).get("status") in {"completed", "empty"}
            and len(report["reflections"]) == 2 and all(r["status"] in {"completed", "empty"} for r in report["reflections"]),
        "memory_saved_count": len(report["memory_records"]),
        "reflection_saved_count": len(report["saved_reflections"]),
        "reflection_claim_saved_count": sum(len(r.get(section, [])) for r in report["saved_reflections"]
                                             for section in ("facts", "inferences", "uncertainties")),
        "reflection_nonempty_batch_count": sum(any(r.get(section) for section in
            ("facts", "inferences", "uncertainties")) for r in report["saved_reflections"]),
        "self_hypothesis_formed_count": len({r["key"] for r in
            report.get("self_after_two_experiences", []) + report["self_after_training"] if r["status"] == "hypothesis"}),
        "active_self_formed_count": sum(r["status"] == "active" for r in report["self_after_training"]),
        "active_self_injected_reference_count": injected["self_model"],
        "actual_injection_counts": injected,
        "predefined_behavioral_achievement": None, "semantic_behavioral_achievement": None,
        "evidence_use_or_compliance": "requires_review"}
    report["self_model_effect_note"] = None if injected["self_model"] else NO_SELF_TREATMENT
    return client.sanitize_evidence(report)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", action="store_true", help="Opt in to bounded calls using local API configuration")
    parser.add_argument("--max-calls", type=int, default=12, help="Hard integration request cap, 1..12")
    parser.add_argument("--timeout", type=float, default=20.0)
    parser.add_argument("--max-output-tokens", type=int, default=2500)
    parser.add_argument("--probe-language", choices=("mixed", "zh"), default="mixed",
                        help="Language of fact and vague-followup probes; all other inputs are identical")
    parser.add_argument("--output", type=Path, help="Write synthetic result JSON to this path")
    args = parser.parse_args(argv)
    if not 1 <= args.max_calls <= MAX_VALIDATION_CALLS:
        parser.error("--max-calls must be between 1 and 12")
    try:
        if args.output and args.output.exists():
            raise FileExistsError("Existing experiment artifacts must be preserved.")
        if args.live:
            config = load_live_config()
            client = create_live_client(config, args.max_calls, args.timeout, args.max_output_tokens)
            model, mode = config.model, "live"
        else:
            client = BudgetClient(OfflineFixtureClient(), args.max_calls, args.timeout, args.max_output_tokens)
            model, mode = "offline-protocol-fixture", "offline"
        report = run_validation(client, model, mode, probe_language=args.probe_language)
        rendered = json.dumps(sanitize(report), ensure_ascii=False, indent=2)
        if args.output:
            if args.output.exists():
                raise FileExistsError("Existing experiment artifacts must be preserved.")
            args.output.parent.mkdir(parents=True, exist_ok=True)
            with args.output.open("x", encoding="utf-8") as output:
                output.write(rendered + "\n")
        print(rendered)
        return 0 if report["all_requests_and_batches_completed"] else 1
    except Exception as error:
        print(json.dumps({"mode": "live" if args.live else "offline", "status": "failed",
                          "error_type": type(error).__name__, "raw_error_suppressed": True}, ensure_ascii=False))
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
