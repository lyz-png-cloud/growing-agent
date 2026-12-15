"""Harness safety and persistence tests; no credential reads or network calls."""

import contextlib
import io
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

import api_validation as validation


class RecordingClient:
    def __init__(self, response=None, error=None):
        self.chat = SimpleNamespace(completions=self)
        self.options, self.requests = [], []
        self.response, self.error = response, error

    def with_options(self, **kwargs):
        self.options.append(kwargs)
        return self

    def create(self, **kwargs):
        self.requests.append(kwargs)
        if self.error:
            raise self.error
        return self.response


class BudgetClientTests(unittest.TestCase):
    def test_views_share_hard_limit_and_failed_requests_consume_budget(self):
        raw = RecordingClient(error=RuntimeError("private-provider-detail-secret"))
        client = validation.BudgetClient(raw, max_calls=2)
        view = client.with_options(timeout=5, max_retries=999)
        for target in (client, view):
            with self.assertRaises(validation.SafeApiError) as caught:
                target.chat.completions.create(messages=[], model="fake")
            self.assertNotIn("secret", str(caught.exception))
        with self.assertRaises(validation.BudgetExceeded):
            view.chat.completions.create(messages=[], model="fake")
        self.assertEqual(client.calls_used, 2)
        self.assertEqual(view.calls_used, 2)
        self.assertEqual(len(raw.requests), 2)
        self.assertNotIn("secret", json.dumps(client.events))
        self.assertTrue(all(options["max_retries"] == 0 for options in raw.options))

    def test_generation_options_are_bounded_for_chat_and_structured_calls(self):
        raw = RecordingClient(response=object())
        client = validation.BudgetClient(raw, timeout=7, max_output_tokens=512, temperature=0)
        client.with_options(timeout=60, max_retries=10).create(
            model="fake", messages=[], temperature=2, max_tokens=8000)
        self.assertEqual(raw.requests[0]["max_tokens"], 512)
        self.assertEqual(raw.requests[0]["temperature"], 0)
        self.assertEqual(raw.requests[0]["timeout"], 7)
        self.assertEqual(raw.options[0], {"timeout": 7, "max_retries": 0})

    def test_metadata_does_not_record_input_or_endpoint(self):
        raw = RecordingClient(response=object())
        client = validation.BudgetClient(raw)
        client.create(messages=[dict(role="user", content="private-input-marker")], model="fake")
        self.assertNotIn("private-input-marker", json.dumps(client.events))
        self.assertNotIn("messages", client.events[0])

    def test_stream_errors_are_sanitized_and_close_is_forwarded(self):
        class BrokenStream:
            closed = False

            def __iter__(self):
                raise RuntimeError("private-stream-detail-secret")
                yield

            def close(self):
                self.closed = True

        stream = BrokenStream()
        client = validation.BudgetClient(RecordingClient(response=stream))
        response = client.create(model="fake", messages=[], stream=True)
        with self.assertRaises(validation.SafeApiError) as caught:
            list(response)
        response.close()
        self.assertTrue(stream.closed)
        self.assertNotIn("secret", str(caught.exception))
        self.assertEqual(client.events[0]["status"], "stream_failed")

    def test_stream_character_limit_stops_unbounded_output(self):
        class LongStream:
            def __iter__(self):
                yield SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content="x" * 32001))])

            def close(self):
                pass

        client = validation.BudgetClient(RecordingClient(response=LongStream()))
        with self.assertRaises(validation.SafeApiError):
            list(client.create(model="fake", messages=[], stream=True))
        self.assertEqual(client.events[0]["status"], "output_limit")

    def test_live_config_repr_hides_credentials_and_endpoint(self):
        config = validation.LiveConfig("private-api-key", "https://private-endpoint", "gemini-fixture")
        self.assertNotIn("private-api-key", repr(config))
        self.assertNotIn("private-endpoint", repr(config))

    def test_stream_total_deadline_bounds_slow_successive_chunks(self):
        client = validation.BudgetClient(RecordingClient(response=validation._FixtureStream()), timeout=2)
        with mock.patch.object(validation.time, "monotonic", return_value=0):
            response = client.create(model="fake", messages=[], stream=True)
        with mock.patch.object(validation.time, "monotonic", return_value=3):
            with self.assertRaises(validation.SafeApiError):
                list(response)
            response.close()
        self.assertEqual(client.events[0]["status"], "stream_timeout")
        self.assertEqual(client.events[0]["total_elapsed_seconds"], 3)


class IntegrationHarnessTests(unittest.TestCase):
    def test_invalidation_follows_user_source_to_assistant_self_evidence_and_recall_descendants(self):
        from conversation_store import ConversationStore
        from growth_store import GrowthStore
        from memory_models import MemoryCandidate
        from memory_store import MemoryStore
        from reflection_service import ReflectionService
        from tests.test_reflection_system import proposal, reflection_result

        with tempfile.TemporaryDirectory() as directory, contextlib.ExitStack() as stack:
            path = Path(directory) / "synthetic-source.db"
            conversations = stack.enter_context(ConversationStore(path))
            memory = stack.enter_context(MemoryStore(path))
            growth = stack.enter_context(GrowthStore(path))
            training_id = conversations.create_conversation()
            for index in range(3):
                conversations.save_turn(training_id, f"合成报告 {index} 的证据足够吗？", "证据不足，结论仍不确定。")
            messages = memory.pending_messages()
            source = messages[0]
            candidate = MemoryCandidate(content="用户询问合成报告证据是否足够。", memory_type="semantic",
                subject="user", claim_key="user.synthetic.report", evidence_kind="statement", confidence=0.8,
                importance=0.7, source_message_ids=(source["id"],), source_quotes=(source["content"],))
            memory.apply_extraction(messages, [candidate], "invalidation-fixture-memory")
            pending = growth.list_pending_turns()
            growth.apply_reflection(pending, reflection_result(proposals=[proposal(pending[1::2])]),
                                    "offline-fixture", "invalidation-fixture-reflection")
            service = ReflectionService(growth, None, behavior_enabled=True)
            fresh_id = conversations.create_conversation()
            client = validation.BudgetClient(validation.OfflineFixtureClient())
            followup = validation._send_probe(client, "offline-fixture", conversations, fresh_id,
                                               "这个新报告的证据是否足够？", reflection_service=service)
            self.assertEqual(followup["status"], "completed")
            for operation in ("correct", "purge"):
                result = validation._invalidation_branch(path, Path(directory) / f"{operation}.db", operation)
                key = "agent.judgment.uncertainty"
                self.assertEqual(result["raw_source_message_ids"], [1])
                self.assertTrue({1, 2, 7, 8}.issubset(result["affected_whole_turn_message_ids"]))
                self.assertEqual(result["dependent_self_keys"], [key])
                self.assertEqual(result["self_status_before"][key], "active")
                self.assertNotEqual(result["self_status_after"][key], "active")
                self.assertEqual(result["dependent_active_self_after"], [])
                self.assertEqual(result["self_snapshot_before"][0]["key"], key)
                self.assertTrue(result["self_snapshot_after"])

    def test_zh_probe_changes_only_fact_and_vague_inputs_without_changing_budget(self):
        report = validation.run_validation(validation.BudgetClient(validation.OfflineFixtureClient()),
                                           "fixture", probe_language="zh")
        self.assertEqual(report["probe_language"], "zh")
        self.assertEqual(report["calls_used"], 12)
        self.assertEqual(report["probes"]["facts"]["prompt"], "我演奏哪些乐器，原籍城市是哪里？")
        self.assertEqual(report["probes"]["vague_followup"]["prompt"], "请再试一次，回答我刚才的问题。")
        for name, prompt in validation.PROBES[2:]:
            self.assertEqual(report["probes"][name]["prompt"], prompt)

    def test_offline_full_run_never_loads_configuration_and_keeps_semantics_unscored(self):
        with mock.patch.object(validation, "load_live_config", side_effect=AssertionError("No credentials")), \
             tempfile.TemporaryDirectory() as directory, contextlib.redirect_stdout(io.StringIO()):
            output = Path(directory) / "result.json"
            self.assertEqual(validation.main(["--output", str(output)]), 0)
            report = json.loads(output.read_text(encoding="utf-8"))
        self.assertFalse(report["real_api_executed"])
        self.assertEqual(report["live_behavior_status"], "not_run")
        self.assertEqual(report["calls_used"], 12)
        self.assertFalse(report["budget_exceeded"])
        self.assertEqual(report["self_formation_status"], "no_active_or_hypothesis")
        self.assertEqual(report["database_integrity"], "ok")
        self.assertEqual(report["foreign_key_errors"], 0)
        self.assertEqual(report["evidence_trace"]["status"], "verified")
        self.assertEqual(report["evidence_correction"]["dependent_valid_reflections_after"], [])
        self.assertEqual(report["evidence_deletion"]["dependent_valid_reflections_after"], [])
        self.assertIn("redacted", report["evidence_deletion"]["reflection_status_after"].values())
        self.assertTrue(report["probes"]["previous_conversation"]["diagnostics_available"])
        fixture = report["conversation_fixture"]
        diagnostic = report["probes"]["previous_conversation"]["diagnostics"][-1]
        self.assertEqual(diagnostic["session_ids"], [fixture["expected_previous_nonempty_id"]])
        self.assertNotIn(fixture["current_id_to_exclude"], diagnostic["session_ids"])
        self.assertNotIn(fixture["empty_id_to_skip"], diagnostic["session_ids"])

    def test_small_budget_stops_without_retrying_or_raising_raw_provider_errors(self):
        client = validation.BudgetClient(validation.OfflineFixtureClient(), max_calls=1)
        report = validation.run_validation(client, "fixture")
        self.assertEqual(report["calls_used"], 1)
        self.assertFalse(report["all_requests_and_batches_completed"])
        self.assertEqual(report["status"], "incomplete")
        self.assertEqual(report["training"][-1]["error_type"], "BudgetExceeded")


if __name__ == "__main__":
    unittest.main()
