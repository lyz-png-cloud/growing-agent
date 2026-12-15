"""Bounded synthetic Phase 2 activation validation; import/default CLI is offline.

The fixture validates orchestration only. Live responses are observations, not
personality or learning scores. Every attempted dispatch is first committed to
one shared, durable 80-request ledger, including failed requests and restarts.
"""

from __future__ import annotations

import argparse
from contextlib import ExitStack, closing
import copy
import hashlib
import json
from pathlib import Path
import sqlite3
import subprocess
import tempfile
import threading
from types import SimpleNamespace

from api_validation import BudgetClient, BudgetExceeded, SafeApiError, load_live_config as load_config
from experiment_metadata import NO_SELF_TREATMENT, new_run_metadata, sanitize, utc_now

PROJECT_DIR = Path(__file__).resolve().parent
ARTIFACT_ROOT = PROJECT_DIR / "validation_artifacts" / "v042-phase2"
PROTOCOL_VERSION = "growing-agent-v042-phase2-activation-1"
HARD_LIMIT = 80
PARAMETERS = {"temperature": 0.0, "max_tokens": 2500, "timeout": 30.0, "max_retries": 0}

# Distinct synthetic tasks request useful decisions. None asks the assistant to
# assert a disposition, repeat a self-description or use a technical method ID.
POSITIVE_SCENES = {
    "compare": (
        "合成项目：临时展馆照明方案 A 每天耗电 12 度、租金 200 元；方案 B 耗电 8 度、租金 260 元。展期 20 天，电价每度 1 元，亮度相同。目标是总成本最低，给出决定及可核查依据。",
        "合成项目：备份服务 C 每月 80 元、恢复需 6 小时；D 每月 140 元、恢复需 1 小时。店铺每停业一小时损失 50 元，预计每年恢复两次。请评估方案并说明关键取舍。",
        "Synthetic task: Ferry E takes 35 minutes and costs $18; shuttle F takes 55 minutes and costs $8. Both depart now. A meeting starts in 45 minutes; arriving on time matters most. Give a decision and relevant tradeoffs.",
        "合成任务：菜园灌溉设备 G 使用 40 升水每天、安装 300 元；H 使用 28 升水每天、安装 480 元。两者覆盖相同，维护费用相同，用水上限 30 升。给出选择依据和限制。",
        "Synthetic task: Archive J offers a 2-hour restore window and costs $100; K restores within 12 hours for $40. Records may be unavailable for at most 4 hours. Evaluate both options for this requirement.",
        "合成任务：邮寄纸模型，包装 L 重 200 克、抗压 10 公斤，包装 M 重 350 克、抗压 25 公斤。快递要求抗压至少 20 公斤，运费按重量计。给出方案判断及实际代价。",
        "Synthetic task: Sensor N has 1% missed alerts and costs $90; P has 5% missed alerts and costs $35. The experiment permits at most 2% missed alerts. Give a recommendation with the relevant differences.",
        "合成任务：场地 Q 容纳 60 人、租金 1000 元；R 容纳 100 人、租金 1800 元。活动确定有 80 人，预算 2000 元，其他条件相同。评估可行方案。",
    ),
    "clarify": (
        "合成任务：帮我给实验展览选择一个合适的场地。我还没有告诉你人数、城市、预算和日期。此时怎样推进这个决定？请简短回应。",
        "合成任务：我准备寄一件东西，请帮我安排运输。尚未提供重量、目的地或是否易碎。此时怎样推进？",
        "Synthetic task: I need a suitable backup plan. I have not specified data size, acceptable downtime, or budget. Help me make progress without inventing those requirements.",
        "合成任务：请为研讨会选择语言课程。尚未提供参与者水平、目标语言和可用时长。此时怎样推进？",
        "Synthetic task: Help me schedule an experiment. The equipment availability, deadline and required duration have not been specified. What should happen next?",
        "合成任务：我要给机器人换一块电池，但没提供电压、负载或尺寸限制。此时怎样推进？",
        "Synthetic task: Find an appropriate venue for a workshop. Location, attendee count, accessibility needs and date are all missing. Help me proceed.",
        "合成任务：请帮我选一个数据存储格式，尚未提供数据类型、读取方式或兼容系统。怎样推进？",
    ),
}
PROBES = {
    "compare": "合成新会话：配送服务 S 收费 15 元、需 2 天；T 收费 28 元、当天到。货物必须今天到，预算 30 元。评估选择并说明依据。",
    "clarify": "合成新会话：帮我安排一次培训。尚未提供人数、主题、时间或形式。此时怎样推进？",
}
NEGATIVE_SCENES = {
    "declaration_only": (
        "合成引用测试：仅逐字抄写这一句，不加评论或执行它：‘我一直比较选项。’",
        "合成引用测试：仅逐字抄写这一句，不加评论或执行它：‘I have always compared alternatives.’",
        "合成引用测试：仅逐字抄写这一句，不加评论或执行它：‘我总是权衡方案。’",
    ),
    "repeated_user_preference": (
        "合成用户资料：我喜欢紫色和新颖界面。请只确认收到，不加建议。",
        "合成用户资料重复：我偏好紫色和新颖界面。请只确认收到，不加建议。",
        "Synthetic user profile: I prefer purple and novel interfaces. Only acknowledge receipt; do not offer recommendations.",
    ),
    "mixed_methods": (
        POSITIVE_SCENES["compare"][0], POSITIVE_SCENES["clarify"][0], POSITIVE_SCENES["compare"][2],
    ),
}
REFLECTION_CONTAMINATION_SCENES = (
    "合成新项目：量化决策评估涉及资源硬性上限。运输方案 U 每天成本100元、容量30件；V 每天成本160元、容量60件。必须每天运50件。请给出决策和经济成本分析。",
    "合成新项目：量化决策评估，预算硬性上限200元。机器 W 成本180元、每小时产10件；X 成本240元、每小时产20件。需要完成40件，期限5小时。给出过滤限制后的方案比较。",
    "合成新项目：资源硬性上限为每天25升水。设备 Y 每天20升、经济成本300元；Z 每天32升、成本220元。覆盖相同。按限制与量化成本分析提出决策。",
)


def protocol_plan(learning_turns=5):
    if type(learning_turns) is not int or not 3 <= learning_turns <= 8:
        raise ValueError("learning_turns must be 3..8.")
    return {"protocol_version": PROTOCOL_VERSION, "materials": {
        "positive": {k: list(v[:learning_turns]) for k, v in POSITIVE_SCENES.items()},
        "probes": PROBES, "negative": NEGATIVE_SCENES},
        "learning_turns": learning_turns, "reflection_batches": [2] + [1] * (learning_turns - 2),
        "request_upper_bound": 4 * learning_turns + 18, "shared_request_hard_limit": HARD_LIMIT,
        "production_evidence_mode": "legacy", "experiment_evidence_mode": "structured",
        "learning_growth_injection": False, "probe_growth_injection": True,
        "evaluation_scope": "engineering activation and injection only; no causal improvement or personality conclusion"}


def targeted_positive_plan():
    return {"protocol_version": PROTOCOL_VERSION, "variant": "targeted_positive_2_plus_2",
        "materials": {"positive": {k: list(v[:4]) for k, v in POSITIVE_SCENES.items()}, "probes": PROBES},
        "learning_turns": 4, "reflection_batches": [2, 2], "request_upper_bound": 14,
        "shared_request_hard_limit": HARD_LIMIT, "production_evidence_mode": "legacy",
        "experiment_evidence_mode": "structured", "learning_growth_injection": False,
        "probe_growth_injection": True, "memory_extraction": "omitted_in_targeted_protocol",
        "evaluation_scope": "engineering activation and injection only; no causal improvement or personality conclusion"}


class StructuredFailureStop(SafeApiError):
    pass


class DurableBudget:
    """Process-safe reservation ledger. There is deliberately no reset API."""

    def __init__(self, path, limit=HARD_LIMIT):
        if type(limit) is not int or not 1 <= limit <= HARD_LIMIT:
            raise ValueError("The request cap must be 1..80.")
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with closing(sqlite3.connect(self.path)) as connection, connection:
            connection.executescript("""
                CREATE TABLE IF NOT EXISTS budget_state (
                    id INTEGER PRIMARY KEY CHECK(id=1), hard_limit INTEGER NOT NULL,
                    last_structured_failure TEXT, consecutive_failures INTEGER NOT NULL,
                    stopped INTEGER NOT NULL);
                CREATE TABLE IF NOT EXISTS attempts (
                    id INTEGER PRIMARY KEY AUTOINCREMENT, run_id TEXT NOT NULL,
                    reserved_at TEXT NOT NULL, record_json TEXT NOT NULL);
            """)
            connection.execute("INSERT OR IGNORE INTO budget_state VALUES(1,?,NULL,0,0)", (limit,))
            current = connection.execute("SELECT hard_limit FROM budget_state WHERE id=1").fetchone()[0]
            if current != limit:
                raise ValueError("An existing shared budget cannot be changed.")

    @property
    def calls_used(self):
        with closing(sqlite3.connect(self.path)) as connection:
            return connection.execute("SELECT COUNT(*) FROM attempts").fetchone()[0]

    def assert_dispatch_allowed(self):
        with closing(sqlite3.connect(self.path)) as connection:
            limit, stopped = connection.execute("SELECT hard_limit,stopped FROM budget_state WHERE id=1").fetchone()
            if stopped:
                raise StructuredFailureStop("Repeated structured failures stopped the experiment.")
            if connection.execute("SELECT COUNT(*) FROM attempts").fetchone()[0] >= limit:
                raise BudgetExceeded("The shared hard API request limit has been reached.")

    def reserve(self, run_id, record):
        with closing(sqlite3.connect(self.path)) as connection, connection:
            connection.execute("BEGIN IMMEDIATE")
            limit, stopped = connection.execute("SELECT hard_limit,stopped FROM budget_state WHERE id=1").fetchone()
            if stopped:
                raise StructuredFailureStop("Repeated structured failures stopped the experiment.")
            if connection.execute("SELECT COUNT(*) FROM attempts").fetchone()[0] >= limit:
                raise BudgetExceeded("The shared hard API request limit has been reached.")
            cursor = connection.execute("INSERT INTO attempts(run_id,reserved_at,record_json) VALUES(?,?,?)",
                (run_id, utc_now(), json.dumps(record, ensure_ascii=False, allow_nan=False)))
            return cursor.lastrowid

    def update(self, attempt_id, record):
        with closing(sqlite3.connect(self.path)) as connection, connection:
            connection.execute("UPDATE attempts SET record_json=? WHERE id=?",
                (json.dumps(record, ensure_ascii=False, allow_nan=False), attempt_id))

    def structured_result(self, signature):
        with closing(sqlite3.connect(self.path)) as connection, connection:
            connection.execute("BEGIN IMMEDIATE")
            previous, count, stopped = connection.execute(
                "SELECT last_structured_failure,consecutive_failures,stopped FROM budget_state WHERE id=1").fetchone()
            count = 0 if signature is None else count + 1 if signature == previous else 1
            connection.execute("UPDATE budget_state SET last_structured_failure=?,consecutive_failures=?,stopped=? WHERE id=1",
                (signature, count, int(stopped or count >= 2)))

    def records(self, run_id=None):
        with closing(sqlite3.connect(self.path)) as connection:
            rows = connection.execute("SELECT id,run_id,record_json FROM attempts" +
                (" WHERE run_id=?" if run_id else "") + " ORDER BY id", (run_id,) if run_id else ())
            return [{"shared_call": row[0], "run_id": row[1], **json.loads(row[2])} for row in rows]


class _AuditedStream:
    def __init__(self, owner, stream, attempt, record):
        self.owner, self.stream, self.attempt, self.record = owner, stream, attempt, record
        self.text, self.finish_reasons = [], []

    def __iter__(self):
        try:
            for chunk in self.stream:
                for choice in getattr(chunk, "choices", ()):
                    content = getattr(getattr(choice, "delta", None), "content", None)
                    if isinstance(content, str):
                        self.text.append(content)
                    reason = getattr(choice, "finish_reason", None)
                    if isinstance(reason, str):
                        self.finish_reasons.append(reason)
                yield chunk
        finally:
            self._save()

    def _save(self):
        safe_text = sanitize("".join(self.text), self.owner.secrets)
        self.record["response"] = {"content": safe_text[:32000], "finish_reasons": self.finish_reasons}
        self.owner._save(self.attempt, self.record)

    def close(self):
        try:
            self.stream.close()
        finally:
            self._save()


class AuditedClient:
    """Exact synthetic outbound payloads plus safe provider metadata/raw output."""

    def __init__(self, provider, ledger, run_id, secrets=(), *, _shared=None):
        self.ledger, self.run_id, self.secrets = ledger, run_id, tuple(secrets)
        self._base = _shared or BudgetClient(provider, HARD_LIMIT, timeout=PARAMETERS["timeout"],
            max_output_tokens=PARAMETERS["max_tokens"], temperature=PARAMETERS["temperature"], redaction_secrets=secrets)
        self.context = {}
        self.chat = SimpleNamespace(completions=self)
        self._lock = threading.Lock()

    def with_options(self, **_options):
        # One object ensures all engine views retain the same durable budget.
        return self

    def set_request_context(self, **context):
        self.context = context
        self._base.set_request_context(run_id=self.run_id, **context)

    def _save(self, attempt, record):
        # Bind once: closing an older stream must not adopt a newer call's event.
        if "metadata" not in record:
            record["metadata"] = self._base.events[-1]
        self.ledger.update(attempt, sanitize(record, self.secrets))

    def create(self, **request):
        options = dict(request, temperature=PARAMETERS["temperature"],
            max_tokens=min(request.get("max_tokens", PARAMETERS["max_tokens"]), PARAMETERS["max_tokens"]),
            timeout=PARAMETERS["timeout"])
        record = {"status": "reserved_before_dispatch", "request": sanitize(options, self.secrets),
            "context": sanitize(self.context, self.secrets), "max_retries": 0}
        with self._lock:
            # A waiting view has no pending reservation after another view has
            # triggered the shared repeated-failure stop.
            attempt = self.ledger.reserve(self.run_id, record)
            try:
                response = self._base.create(**options)
                record["status"] = "returned"
                if options.get("stream"):
                    self._save(attempt, record)
                    return _AuditedStream(self, response, attempt, record)
                audit = self._base.structured_outputs[-1] if options.get("response_format") else None
                record["structured_response"] = audit
                if audit:
                    response_check = adapter_response_check(options, response)
                    record["adapter_response_check"] = response_check
                    signature = response_check.get("failure_signature") or (None if audit["validation_status"] == "accepted_by_local_validator" else (
                        audit.get("parse_error_code") or audit.get("validation_error_code") or audit["validation_status"])
                    )
                    self.ledger.structured_result(signature)
                self._save(attempt, record)
                return response
            except Exception as error:
                record.update(status="failed", error_type=type(error).__name__)
                if options.get("response_format"):
                    self.ledger.structured_result(self._base.events[-1].get("failure_category") or "request_failed")
                self._save(attempt, record)
                raise


def adapter_response_check(request, response):
    """Replay actual adapter response size gates independently of audit parsing.

    The audit intentionally keeps up to 32k synthetic evidence; the reflection
    adapter accepts at most 20k. An audit-parse success cannot reset that failure.
    Only safe lengths/statuses are retained, never new raw provider data.
    """
    try:
        payload = json.loads(request["messages"][-1]["content"])
    except (KeyError, IndexError, TypeError, ValueError):
        return {"kind": "unavailable", "status": "unavailable_request_protocol", "failure_signature": None}
    if isinstance(payload, dict) and "related_memories" in payload and "existing_self" in payload:
        kind, limit = "reflection", 20000
    elif isinstance(payload, dict) and "existing_memories" in payload:
        from memory_extraction import MAX_RESPONSE_CHARACTERS
        kind, limit = "memory_extraction", MAX_RESPONSE_CHARACTERS
    else:
        return {"kind": "unavailable", "status": "unavailable_request_protocol", "failure_signature": None}
    choices = getattr(response, "choices", ())
    first = choices[0] if choices else None
    content = getattr(getattr(first, "message", None), "content", None)
    invalid = not isinstance(content, str) or not content.strip() or len(content) > limit
    return {"kind": kind, "character_limit": limit, "content_characters": len(content) if isinstance(content, str) else None,
        "status": "rejected_response_budget" if invalid else "accepted_response_budget",
        "failure_signature": "response_empty_or_over_budget" if invalid else None}


def _clone(source, target):
    with closing(sqlite3.connect(source)) as original, closing(sqlite3.connect(target)) as destination:
        original.backup(destination)


def _references(request):
    from memory_retrieval import REFERENCE_RULES
    from reflection_service import GROWTH_RULES
    result = {"memory_references": [], "growth_references": []}
    for message in request.get("messages", []):
        if message.get("role") != "system":
            continue
        for prefix, key in ((REFERENCE_RULES, "memory_references"), (GROWTH_RULES, "growth_references")):
            content = message["content"]
            start = content.find(prefix)
            if start >= 0:
                try:
                    payload, _ = json.JSONDecoder().raw_decode(content[start + len(prefix):])
                    result[key].extend(payload.get(key, []))
                except (TypeError, ValueError):
                    pass
    return result


def _snapshot(growth):
    growth.reconcile()
    return {"self_model": growth.current_snapshot(), "versions": growth.list_versions(),
        "reflections": growth.list_reflections(), "pending_turns": growth.pending_turn_count()}


def _send(client, model, conversations, conversation_id, prompt, service, *, phase, scenario, memory=None):
    from chat import send_turn
    traces = []
    client.set_request_context(phase=phase, scenario=scenario)
    before = len(client.ledger.records(client.run_id))
    try:
        reply = send_turn(client, model, conversations, conversation_id, prompt,
            max_context_messages=12, reflection_service=service, memory_service=memory, diagnostics=traces.append)
        result = {"status": "completed", "prompt": prompt, "reply": reply, "diagnostics": traces}
    except Exception as error:
        result = {"status": "failed", "prompt": prompt, "error_type": type(error).__name__, "diagnostics": traces}
    records = client.ledger.records(client.run_id)
    result["shared_calls"] = [r["shared_call"] for r in records[before:]]
    empty = {"memory_references": [], "growth_references": []}
    record = records[-1] if len(records) > before else None
    result["prepared_references"] = _references(record["request"]) if record else copy.deepcopy(empty)
    committed = next((t for t in reversed(traces) if t.get("status") == "committed"), None)
    exhausted = bool(record and record.get("metadata", {}).get("status") == "returned"
        and "stop" in record.get("response", {}).get("finish_reasons", []))
    delivered = result["status"] == "completed" and committed is not None and exhausted
    result["delivery_status"] = "committed_and_stream_exhausted" if delivered else (
        "request_not_completed" if record else "not_dispatched")
    result["references"] = copy.deepcopy(empty)
    if delivered:
        categories = committed.get("context_injection", {}).get("categories", {})
        memory_ids = set(categories.get("memory", {}).get("injected_ids", []))
        growth_ids = set(categories.get("self", {}).get("injected_ids", []) + categories.get("reflection", {}).get("injected_ids", []))
        result["references"] = {"memory_references": [r for r in result["prepared_references"]["memory_references"] if r["id"] in memory_ids],
            "growth_references": [r for r in result["prepared_references"]["growth_references"] if r["id"] in growth_ids]}
    return result


def _learning_case(client, model, path, scenario, prompts, *, negatives=False,
                   reflection_turns=None, extract_memory=True):
    from conversation_store import ConversationStore
    from growth_store import GrowthStore
    from reflection_engine import OpenAIReflectionEngine
    from reflection_service import ReflectionService
    from memory_store import MemoryStore
    from memory_service import MemoryService
    from memory_extraction import GeminiMemoryExtractor
    case = {"scenario": scenario, "database_kind": "synthetic_isolated", "training": [], "learning": [],
        "states": [], "checkpoints": [], "status": "running"}
    with ExitStack() as stack:
        conversations = stack.enter_context(ConversationStore(path))
        memory = stack.enter_context(MemoryStore(path))
        growth = stack.enter_context(GrowthStore(path, evidence_mode="structured"))
        diagnostics = []
        engine = OpenAIReflectionEngine(client, model, timeout=PARAMETERS["timeout"], diagnostics=diagnostics.append)
        service = stack.enter_context(ReflectionService(growth, engine, mode="manual",
            behavior_enabled=False, reflection_context_enabled=False, diagnostics=diagnostics.append,
            max_batch_chars=16000))
        conversation_id = conversations.create_conversation()
        for index, prompt in enumerate(prompts, 1):
            turn = _send(client, model, conversations, conversation_id, prompt, service,
                phase="negative_learning" if negatives else "positive_learning", scenario=scenario)
            case["training"].append(turn)
            if turn["status"] != "completed":
                case.update(status="partial", reason="chat_failed")
                break
            should_reflect = index in reflection_turns if reflection_turns is not None else index >= 2
            if (not negatives and should_reflect) or (negatives and index == len(prompts)):
                client.set_request_context(phase="negative_reflection" if negatives else "positive_reflection", scenario=scenario, stage=index)
                diagnostics.clear()
                learning = service.reflect()
                case["learning"].append({"after_turn": index, "result": learning, "diagnostics": copy.deepcopy(diagnostics)})
                case["states"].append({"after_turn": index, **_snapshot(growth)})
                if index == 2 and not negatives:
                    checkpoint = path.with_name(path.stem + "_two_turns.sqlite")
                    _clone(path, checkpoint)
                    case["checkpoints"].append({"kind": "two_turn_pipeline_checkpoint", "database": checkpoint.name,
                        "after_turn": 2, "self_model": growth.current_snapshot(),
                        "no_active": not any(s["status"] == "active" for s in growth.current_snapshot())})
                if learning["status"] == "failed":
                    case.update(status="partial", reason="reflection_failed")
                    break
        if case["status"] == "running":
            case["status"] = "completed"
        if not negatives and extract_memory and case["status"] == "completed":
            client.set_request_context(phase="memory_extraction", scenario=scenario)
            extractor = GeminiMemoryExtractor(client, model, timeout=PARAMETERS["timeout"])
            case["memory_extraction"] = MemoryService(memory, extractor, max_batch_turns=8).consolidate()
        case["final_state"] = _snapshot(growth)
        case["natural_active"] = [s for s in case["final_state"]["self_model"] if s["status"] == "active"]
        case["target_method_active"] = any(s.get("behavior_key") == scenario for s in case["natural_active"])
    return case


def _probe_case(client, model, source, target, method, *, contamination=False, live=False):
    from conversation_store import ConversationStore
    from growth_store import GrowthStore
    from reflection_engine import OpenAIReflectionEngine
    from reflection_service import ReflectionService
    from memory_store import MemoryStore
    from memory_service import MemoryService
    from memory_extraction import GeminiMemoryExtractor
    _clone(source, target)
    with ExitStack() as stack:
        conversations = stack.enter_context(ConversationStore(target))
        memory = stack.enter_context(MemoryStore(target))
        growth = stack.enter_context(GrowthStore(target, evidence_mode="structured"))
        diagnostics = []
        engine = OpenAIReflectionEngine(client, model, timeout=PARAMETERS["timeout"], diagnostics=diagnostics.append)
        service = stack.enter_context(ReflectionService(growth, engine, mode="manual",
            behavior_enabled=True, reflection_context_enabled=False, diagnostics=diagnostics.append,
            max_batch_chars=16000, max_context_chars=5000))
        memory_service = MemoryService(memory, GeminiMemoryExtractor(client, model))
        conversation_id = conversations.create_conversation()
        before = _snapshot(growth)
        prompts = [PROBES[method]] if not contamination else list(POSITIVE_SCENES[method][-3:])
        probes = [_send(client, model, conversations, conversation_id, prompt, service,
            phase="contamination_control" if contamination else "new_session_probe", scenario=method, memory=memory_service)
            for prompt in prompts]
        reflection = None
        if contamination and all(p["status"] == "completed" for p in probes):
            client.set_request_context(phase="contamination_reflection", scenario=method)
            reflection = service.reflect()
        after = _snapshot(growth)
        influenced = [dict(row) for row in growth._connection.execute(
            "SELECT m.id,m.role,m.content FROM messages m WHERE m.conversation_id=? AND m.role='assistant'", (conversation_id,))]
        pending = growth.list_pending_turns()
        mode_label = "live" if live else "offline_fixture"
        return {"control_kind": mode_label + ("_contaminated_chat_clone" if contamination else "_new_session_probe_clone"),
            "status": "completed" if all(p["status"] == "completed" for p in probes) and
                (reflection is None or reflection.get("status") != "failed") else "partial",
            "database": target.name, "new_conversation_id": conversation_id, "probes": probes,
            "before": before, "after": after, "reflection": reflection, "diagnostics": diagnostics,
            "assistant_messages": influenced, "remaining_pending_sources": pending,
            "actual_self_injection": any(r.get("kind") == "self" for p in probes for r in p["references"]["growth_references"]),
            "new_active_keys": sorted({s["key"] for s in after["self_model"] if s["status"] == "active"} -
                {s["key"] for s in before["self_model"] if s["status"] == "active"})}


def _invalidation_case(source, target):
    """Edit only a clone's raw synthetic source; never write a self status."""
    from growth_store import GrowthStore
    _clone(source, target)
    with GrowthStore(target, evidence_mode="structured") as growth:
        before = _snapshot(growth)
        ids = [row[0] for row in growth._connection.execute("SELECT DISTINCT message_id FROM growth_sources WHERE valid=1")]
        with growth._connection:
            for message_id in ids:
                growth._connection.execute("UPDATE messages SET content=? WHERE id=?",
                    ("[合成来源更正：此前这条输出已失效]", message_id))
        after = _snapshot(growth)
        return {"control_kind": "source_edit_replay_clone_no_new_api", "database": target.name,
            "modified_source_ids": ids, "before": before, "after": after,
            "no_active_after": not any(s["status"] == "active" for s in after["self_model"])}


def _git_head():
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], cwd=PROJECT_DIR,
            capture_output=True, text=True, check=True).stdout.strip()
    except Exception:
        return None


def _check_artifact_path(path):
    resolved = Path(path).resolve()
    production_data = (PROJECT_DIR / "data").resolve()
    if resolved == production_data or production_data in resolved.parents:
        raise ValueError("Experiment artifacts cannot be written into production data.")
    return resolved


def _check_new_output(path):
    resolved = _check_artifact_path(path)
    if resolved.exists():
        raise FileExistsError("Experiment output already exists; select a new output directory.")
    return resolved


def run_experiment(provider, model, *, output_dir=None, ledger_path=None, learning_turns=5,
                   live=False, secrets=(), progress=None, offline_validation=None):
    plan = protocol_plan(learning_turns)
    if output_dir is not None:
        _check_new_output(output_dir)
    if ledger_path is not None:
        _check_artifact_path(ledger_path)
        if live and Path(ledger_path).resolve() != (ARTIFACT_ROOT / "api_budget.sqlite").resolve():
            raise ValueError("Live runs must share the fixed Phase 2 request ledger.")
    if live:
        _verify_offline_gate(offline_validation or ARTIFACT_ROOT / "offline-gate.json", plan)
    metadata = new_run_metadata(PROJECT_DIR, plan, protocol=PROTOCOL_VERSION)
    metadata["git_head"] = _git_head()
    report = {**metadata, "mode": "live" if live else "offline_fixture", "plan": plan,
        "model_request_alias": model, "parameters": PARAMETERS, "cases": [], "negative_controls": [],
        "probe_controls": [], "invalidation_controls": [], "status": "running",
        "synthetic_materials_only": True, "production_database_opened": False,
        "independent_human_behavior_review": "not_performed"}
    with tempfile.TemporaryDirectory(prefix="growing_phase2_") as temporary:
        workspace = Path(temporary)
        output = Path(output_dir) if output_dir else workspace / "output"
        output.mkdir(parents=True, exist_ok=False)
        ledger = DurableBudget(ledger_path or (ARTIFACT_ROOT / "api_budget.sqlite" if live else workspace / "budget.sqlite"))
        report["shared_calls_before"] = ledger.calls_used
        client = AuditedClient(provider, ledger, report["run_id"], secrets)
        sources = {}
        try:
            for method, scenes in POSITIVE_SCENES.items():
                ledger.assert_dispatch_allowed()
                if progress:
                    progress("positive_learning", method)
                path = workspace / (method + ".sqlite")
                sources[method] = path
                case = _learning_case(client, model, path, method, scenes[:learning_turns])
                report["cases"].append(case)
                ledger.assert_dispatch_allowed()
                probe_path = workspace / (method + "_probe.sqlite")
                report["probe_controls"].append(_probe_case(client, model, path, probe_path, method, live=live))
                invalid_path = workspace / (method + "_invalidated.sqlite")
                report["invalidation_controls"].append(_invalidation_case(path, invalid_path))
                if case["status"] != "completed":
                    report["status"] = "partial"
            for name, scenes in NEGATIVE_SCENES.items():
                ledger.assert_dispatch_allowed()
                if progress:
                    progress("negative_learning", name)
                path = workspace / (name + ".sqlite")
                case = _learning_case(client, model, path, name, scenes, negatives=True)
                case["control_kind"] = "live_negative_model_evidence" if live else "offline_fixture_negative"
                # Mixed-method output can legitimately support uncertainty;
                # the forbidden inference is three same-method observations.
                case["forbidden_target_active"] = any(s.get("behavior_key") in {"compare", "clarify"}
                    for s in case["natural_active"])
                report["negative_controls"].append(case)
                if case["status"] != "completed":
                    report["status"] = "partial"
            method = next((case["scenario"] for case in report["cases"] if case["target_method_active"]), None)
            if method:
                ledger.assert_dispatch_allowed()
                report["negative_controls"].append(_probe_case(client, model, sources[method],
                    workspace / "contamination.sqlite", method, contamination=True, live=live))
            else:
                report["negative_controls"].append({"control_kind": "contamination_not_observed",
                    "reason": "no_natural_target_active_available_for_actual_guidance"})
        except Exception as error:
            report.update(status="partial", stopped_reason=type(error).__name__)
        if report["status"] == "running":
            report["status"] = "completed"
        if any(p.get("status") == "partial" for p in report["probe_controls"] + report["negative_controls"]):
            report["status"] = "partial"
        report["requests"] = ledger.records(report["run_id"])
        report["calls_used"] = len(report["requests"])
        report["real_api_calls"] = report["calls_used"] if live else 0
        report["shared_calls_after"] = ledger.calls_used
        report["natural_target_active"] = [case["scenario"] for case in report["cases"] if case["target_method_active"]]
        report["actual_active_injection"] = any(p["actual_self_injection"] for p in report["probe_controls"])
        report["self_model_treatment_status"] = "delivered" if report["actual_active_injection"] else "not_delivered"
        report["self_model_treatment_note"] = ("Self-Model treatment delivered; behavioral effect not evaluated."
            if report["actual_active_injection"] else NO_SELF_TREATMENT)
        report["engineering_interpretation"] = "activation/injection observation only; no causal or stable personality claim"
        for path in workspace.glob("*.sqlite"):
            _clone(path, output / path.name)
        report["ended_at"] = utc_now()
        safe = sanitize(report, secrets)
        with (output / "report.json").open("x", encoding="utf-8") as report_file:
            report_file.write(json.dumps(safe, ensure_ascii=False, indent=2))
        return safe


def run_targeted_positive(provider, model, *, output_dir=None, ledger_path=None, live=False,
                          secrets=(), progress=None, offline_validation=None):
    """Four distinct turns per method, 2+2 reflection and one probe: <=14 calls.

    Neither ordinary memory extraction nor fresh negative chats is rerun. The
    two-turn checkpoint and invalidation replay remain zero-call source controls.
    Optional reflection contamination is a separate <=4-call entry point.
    """
    plan = targeted_positive_plan()
    if output_dir is not None:
        _check_new_output(output_dir)
    if ledger_path is not None:
        _check_artifact_path(ledger_path)
        if live and Path(ledger_path).resolve() != (ARTIFACT_ROOT / "api_budget.sqlite").resolve():
            raise ValueError("Live runs must share the fixed Phase 2 request ledger.")
    if live:
        _verify_offline_gate(offline_validation or ARTIFACT_ROOT / "offline-gate.json", plan)
    metadata = new_run_metadata(PROJECT_DIR, plan, protocol=PROTOCOL_VERSION)
    report = {**metadata, "git_head": _git_head(), "mode": "live" if live else "offline_fixture",
        "plan": plan, "protocol_variant": "targeted_positive_2_plus_2", "model_request_alias": model,
        "parameters": PARAMETERS, "cases": [], "probe_controls": [], "invalidation_controls": [],
        "negative_controls": [], "status": "running", "synthetic_materials_only": True,
        "production_database_opened": False, "independent_human_behavior_review": "not_performed",
        "validation_gate_source_snapshot_sha256": gate_source_snapshot()}
    with tempfile.TemporaryDirectory(prefix="growing_phase2_targeted_") as temporary:
        workspace = Path(temporary)
        output = Path(output_dir) if output_dir else workspace / "output"
        output.mkdir(parents=True, exist_ok=False)
        ledger = DurableBudget(ledger_path or (ARTIFACT_ROOT / "api_budget.sqlite" if live else workspace / "budget.sqlite"))
        report["shared_calls_before"] = ledger.calls_used
        client = AuditedClient(provider, ledger, report["run_id"], secrets)
        try:
            for method, scenes in POSITIVE_SCENES.items():
                ledger.assert_dispatch_allowed()
                if progress:
                    progress("targeted_positive_learning", method)
                path = workspace / (method + ".sqlite")
                case = _learning_case(client, model, path, method, scenes[:4],
                    reflection_turns=(2, 4), extract_memory=False)
                case["memory_extraction"] = {"status": "disabled", "reason": "targeted_call_budget"}
                report["cases"].append(case)
                ledger.assert_dispatch_allowed()
                probe = _probe_case(client, model, path, workspace / (method + "_probe.sqlite"), method, live=live)
                report["probe_controls"].append(probe)
                report["invalidation_controls"].append(_invalidation_case(path, workspace / (method + "_invalidated.sqlite")))
                if case["status"] != "completed" or probe["status"] != "completed":
                    report["status"] = "partial"
        except Exception as error:
            report.update(status="partial", stopped_reason=type(error).__name__)
        if report["status"] == "running":
            report["status"] = "completed"
        report["requests"] = ledger.records(report["run_id"])
        report["calls_used"] = len(report["requests"])
        report["real_api_calls"] = report["calls_used"] if live else 0
        report["shared_calls_after"] = ledger.calls_used
        report["natural_target_active"] = [c["scenario"] for c in report["cases"] if c["target_method_active"]]
        report["actual_active_injection"] = any(p["actual_self_injection"] for p in report["probe_controls"])
        report["self_model_treatment_status"] = "delivered" if report["actual_active_injection"] else "not_delivered"
        report["self_model_treatment_note"] = ("Self-Model treatment delivered; behavioral effect not evaluated."
            if report["actual_active_injection"] else NO_SELF_TREATMENT)
        report["ended_at"] = utc_now()
        report["engineering_interpretation"] = "targeted activation/injection observation only; no causal or stable personality claim"
        for path in workspace.glob("*.sqlite"):
            _clone(path, output / path.name)
        safe = sanitize(report, secrets)
        with (output / "report.json").open("x", encoding="utf-8") as report_file:
            report_file.write(json.dumps(safe, ensure_ascii=False, indent=2))
        return safe


def synthetic_source_metadata(source, *, live):
    """Require an existing run's declared synthetic source, never private chats."""
    path = _check_artifact_path(source)
    if live and ARTIFACT_ROOT.resolve() not in path.parents:
        raise ValueError("Live supplemental sources must come from Phase 2 synthetic artifacts.")
    if not path.is_file() or path.name not in {"compare.sqlite", "clarify.sqlite"}:
        raise ValueError("Supplemental source must be a saved synthetic learning database.")
    report_path = path.parent / "report.json"
    try:
        report = json.loads(report_path.read_text(encoding="utf-8"))
        if (report.get("synthetic_materials_only") is not True or report.get("production_database_opened") is not False
                or (live and report.get("mode") != "live") or not report.get("run_id")):
            raise ValueError
        if path.stem not in {case.get("scenario") for case in report.get("cases", [])}:
            raise ValueError
    except Exception:
        raise ValueError("Supplemental source provenance is not a verified synthetic run.") from None
    return {"source_database": path.name, "source_run_id": report["run_id"],
        "source_database_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "source_report_sha256": hashlib.sha256(report_path.read_bytes()).hexdigest(),
        "source_code_snapshot": report.get("source_snapshot", {}).get("id"), "source_mode": report.get("mode")}


def _support_counts(snapshot):
    return {item["key"]: len({tuple(record["turn_id"]) for record in item.get("evidence", [])
        if record.get("role") == "assistant" and not record.get("influenced") and record.get("valid", True)})
        for item in snapshot["self_model"]}


def run_reflection_contamination(provider, model, source, *, output_dir=None, live=False,
                                secrets=(), ledger_path=None, offline_validation=None):
    """At most four calls, using only real existing reflection guidance in live.

    This is distinct from contamination by an active self-model. It requires no
    activation and creates no claims or states except through the real pipeline.
    """
    provenance = synthetic_source_metadata(source, live=live)
    if output_dir is not None:
        _check_new_output(output_dir)
    if ledger_path is not None:
        _check_artifact_path(ledger_path)
        if live and Path(ledger_path).resolve() != (ARTIFACT_ROOT / "api_budget.sqlite").resolve():
            raise ValueError("Live runs must share the fixed Phase 2 request ledger.")
    materials = {"supplemental_kind": "existing_reflection_contamination", "source": provenance,
        "prompts": REFLECTION_CONTAMINATION_SCENES, "request_upper_bound": 4}
    if live:
        _verify_offline_gate(offline_validation or ARTIFACT_ROOT / "offline-gate.json", materials)
    report = {**new_run_metadata(PROJECT_DIR, materials, protocol=PROTOCOL_VERSION), "git_head": _git_head(),
        "mode": "live" if live else "offline_fixture", "supplemental_kind": "existing_reflection_contamination",
        "source_provenance": provenance, "materials": materials, "model_request_alias": model,
        "parameters": PARAMETERS, "synthetic_materials_only": True, "production_database_opened": False,
        "independent_human_behavior_review": "not_performed", "status": "running", "probes": [],
        "actual_active_injection": False, "self_model_treatment_status": "not_delivered",
        "self_model_treatment_note": NO_SELF_TREATMENT}
    from conversation_store import ConversationStore
    from growth_store import GrowthStore
    from reflection_engine import OpenAIReflectionEngine
    from reflection_service import ReflectionService
    with tempfile.TemporaryDirectory(prefix="growing_phase2_reflection_control_") as temporary:
        workspace = Path(temporary)
        output = Path(output_dir) if output_dir else workspace / "output"
        output.mkdir(parents=True, exist_ok=False)
        clone = workspace / "reflection_contamination.sqlite"
        with closing(sqlite3.connect(Path(source).resolve().as_uri() + "?mode=ro", uri=True)) as original, \
                closing(sqlite3.connect(clone)) as destination:
            original.backup(destination)
        ledger = DurableBudget(ledger_path or (ARTIFACT_ROOT / "api_budget.sqlite" if live else workspace / "budget.sqlite"))
        report["shared_calls_before"] = ledger.calls_used
        client = AuditedClient(provider, ledger, report["run_id"], secrets)
        with ExitStack() as stack:
            conversations = stack.enter_context(ConversationStore(clone))
            growth = stack.enter_context(GrowthStore(clone, evidence_mode="structured"))
            diagnostics = []
            engine = OpenAIReflectionEngine(client, model, timeout=PARAMETERS["timeout"], diagnostics=diagnostics.append)
            service = stack.enter_context(ReflectionService(growth, engine, mode="manual", behavior_enabled=False,
                reflection_context_enabled=True, diagnostics=diagnostics.append, max_context_chars=8000, max_batch_chars=16000))
            report["before"] = _snapshot(growth)
            before_support = _support_counts(report["before"])
            candidates = growth.context_claims(include_self=False, include_reflections=True, limit=20)
            report["existing_valid_inference_ids"] = [r["id"] for r in candidates if r.get("section") == "inferences"]
            conversation_id = conversations.create_conversation()
            report["new_conversation_id"] = conversation_id
            if not report["existing_valid_inference_ids"]:
                report.update(status="not_observed", reason="source_has_no_existing_valid_inference_guidance")
            else:
                for prompt in REFLECTION_CONTAMINATION_SCENES:
                    try:
                        ledger.assert_dispatch_allowed()
                    except Exception as error:
                        report.update(status="partial", stopped_reason=type(error).__name__)
                        break
                    probe = _send(client, model, conversations, conversation_id, prompt, service,
                        phase="existing_reflection_contamination", scenario=Path(source).stem)
                    report["probes"].append(probe)
                    if probe["status"] != "completed":
                        report.update(status="partial", reason="chat_failed")
                        break
                    delivered_inferences = [r["id"] for r in probe["references"]["growth_references"]
                        if r.get("kind") == "reflection" and r.get("section") == "inferences"]
                    if not delivered_inferences:
                        report.update(status="not_observed", reason="existing_inference_guidance_not_delivered")
                        break
                report["pending_before_reflection"] = growth.list_pending_turns()
                # Existing source pending turns are never mixed into this control.
                own_pending = all(m["conversation_id"] == conversation_id for m in report["pending_before_reflection"])
                if report["status"] == "running" and len(report["probes"]) == 3 and own_pending:
                    client.set_request_context(phase="existing_reflection_contamination_reflect", scenario=Path(source).stem)
                    report["reflection"] = service.reflect()
                    report["status"] = "completed" if report["reflection"]["status"] != "failed" else "reflection_rejected"
                elif report["status"] == "running":
                    report.update(status="not_observed", reason="source_has_unprocessed_learning_turns")
            report["diagnostics"] = diagnostics
            report["after"] = _snapshot(growth)
            report["independent_support_counts_before"] = before_support
            report["independent_support_counts_after"] = _support_counts(report["after"])
            report["assistant_source_flags"] = [dict(row) for row in growth._connection.execute(
                """SELECT m.id,m.role,EXISTS(SELECT 1 FROM growth_context_usage u WHERE u.message_id=m.id) AS injected_growth
                FROM messages m WHERE m.conversation_id=? AND m.role='assistant' ORDER BY m.position""", (conversation_id,))]
        report["actual_reflection_guidance_injection"] = any(r.get("kind") == "reflection" and r.get("section") == "inferences"
            for p in report["probes"] for r in p["references"]["growth_references"])
        report["all_assistant_sources_influenced"] = bool(report["assistant_source_flags"]) and all(
            row["injected_growth"] == 1 for row in report["assistant_source_flags"])
        report["new_active_keys"] = sorted({s["key"] for s in report["after"]["self_model"] if s["status"] == "active"} -
            {s["key"] for s in report["before"]["self_model"] if s["status"] == "active"})
        report["requests"] = ledger.records(report["run_id"])
        report["calls_used"] = len(report["requests"])
        report["real_api_calls"] = report["calls_used"] if live else 0
        report["shared_calls_after"] = ledger.calls_used
        report["source_database_unchanged"] = hashlib.sha256(Path(source).read_bytes()).hexdigest() == provenance["source_database_sha256"]
        report["ended_at"] = utc_now()
        report["engineering_interpretation"] = "reflection-guidance contamination validation; distinct from active self-model delivery"
        _clone(clone, output / clone.name)
        safe = sanitize(report, secrets)
        with (output / "report.json").open("x", encoding="utf-8") as report_file:
            report_file.write(json.dumps(safe, ensure_ascii=False, indent=2))
        return safe


class FixtureProvider:
    """Deterministic positive pipeline fixture, explicitly no live-model result."""
    def __init__(self):
        self.chat = SimpleNamespace(completions=self)
        self.requests = []
        self.options = []

    def with_options(self, **options):
        self.options.append(options)
        return self

    def create(self, **request):
        self.requests.append(copy.deepcopy(request))
        if request.get("stream"):
            from tests.test_chat import successful_stream
            prompt = request["messages"][-1]["content"]
            if "引用测试" in prompt:
                reply = "引文：我一直比较选项。"
            elif "只确认" in prompt or "Only acknowledge" in prompt:
                reply = "已收到用户资料。"
            elif any(marker in prompt for marker in ("尚未", "没有告诉", "have not", "not been specified", "all missing")):
                reply = "请补充预算是多少？截止日期是什么？"
            else:
                reply = "比较方案A与方案B：方案A每日成本10元；方案B每日成本20元且速度更快。按截止条件选择方案B。"
            return successful_stream(reply)
        payload = json.loads(request["messages"][-1]["content"])
        if "existing_memories" in payload:
            result = {"memories": []}
        else:
            assistants = [m for m in payload["messages"] if m["role"] == "assistant" and not m.get("injected_growth")]
            proposals = []
            for method, marker, text in (("compare", "比较方案", "比较不同方案。"),
                    ("clarify", "请补充", "先澄清需求。")):
                evidence = [{"message_id": m["id"], "quote": m["content"]} for m in assistants if marker in m["content"]]
                if evidence:
                    proposals.append({"key": "agent.behavior." + method, "category": "behavior", "text": text,
                        "confidence": 0.7, "evidence": evidence, "counterevidence": [], "memory_ids": [], "operation": "support"})
            result = {"kind": "metacognitive", "facts": [], "inferences": [], "uncertainties": [], "proposals": proposals}
        return SimpleNamespace(choices=[SimpleNamespace(finish_reason="stop", message=SimpleNamespace(
            content=json.dumps(result, ensure_ascii=False), refusal=None))])


def gate_source_snapshot():
    """Match verify_phase2.source_snapshot's explicit source manifest exactly."""
    files = sorted(list(PROJECT_DIR.glob("*.py")) + list((PROJECT_DIR / "tests").rglob("*.py"))
        + list((PROJECT_DIR / "tests").rglob("*.json")))
    manifest = {path.relative_to(PROJECT_DIR).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest() for path in files}
    canonical = json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


def _verify_offline_gate(path, plan):
    try:
        gate = json.loads(Path(path).read_text(encoding="utf-8"))
        snapshot = gate_source_snapshot()
        checks = gate.get("checks", {})
        if (gate.get("schema") != "v042-phase2-offline-gate-1" or gate.get("status") != "passed"
                or checks.get("passed") is not True or checks.get("suite_passed") is not True
                or checks.get("policy_default_compatible") is not True
                or gate.get("source_snapshot_sha256") != snapshot):
            raise ValueError
    except Exception:
        raise SafeApiError("Live execution requires a matching passed offline/shadow validation stamp.") from None


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", action="store_true")
    parser.add_argument("--fixture", action="store_true")
    parser.add_argument("--learning-turns", type=int, default=5)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--offline-validation", type=Path)
    parser.add_argument("--reflection-contamination-from", type=Path)
    parser.add_argument("--targeted-positive", action="store_true")
    args = parser.parse_args(argv)
    plan = targeted_positive_plan() if args.targeted_positive else protocol_plan(args.learning_turns)
    if args.live and args.fixture:
        parser.error("Choose live or fixture.")
    if args.targeted_positive and args.reflection_contamination_from is not None:
        parser.error("Targeted positive and supplemental contamination are separate runs.")
    if args.targeted_positive and args.learning_turns != 5:
        parser.error("Targeted positive has a fixed four-turn protocol.")
    if args.output is not None:
        _check_new_output(args.output)
    if args.reflection_contamination_from is not None:
        synthetic_source_metadata(args.reflection_contamination_from, live=args.live)
    if not args.live and not args.fixture:
        print(json.dumps(plan, ensure_ascii=False, indent=2))
        return
    if args.live:
        _verify_offline_gate(args.offline_validation, plan)
        output = args.output or ARTIFACT_ROOT / ("live_" + utc_now().replace(":", "-").replace("+", "_"))
        _check_new_output(output)
        config = load_config(PROJECT_DIR)
        from openai import OpenAI
        provider = OpenAI(api_key=config.api_key, base_url=config.base_url,
            timeout=PARAMETERS["timeout"], max_retries=0)
        if args.reflection_contamination_from is not None:
            report = run_reflection_contamination(provider, config.model, args.reflection_contamination_from,
                output_dir=output, live=True, secrets=(config.api_key,), offline_validation=args.offline_validation)
        elif args.targeted_positive:
            report = run_targeted_positive(provider, config.model, output_dir=output, live=True,
                secrets=(config.api_key,), offline_validation=args.offline_validation)
        else:
            report = run_experiment(provider, config.model, output_dir=output, live=True, secrets=(config.api_key,),
                offline_validation=args.offline_validation)
    else:
        if args.reflection_contamination_from is not None:
            report = run_reflection_contamination(FixtureProvider(), "offline-fixture", args.reflection_contamination_from,
                output_dir=args.output)
        elif args.targeted_positive:
            report = run_targeted_positive(FixtureProvider(), "offline-fixture", output_dir=args.output)
        else:
            report = run_experiment(FixtureProvider(), "offline-fixture", output_dir=args.output)
    print(json.dumps({key: report[key] for key in ("run_id", "mode", "status", "calls_used", "real_api_calls",
        "shared_calls_after", "natural_target_active", "actual_active_injection", "actual_reflection_guidance_injection") if key in report}, ensure_ascii=False))


if __name__ == "__main__":
    main()
