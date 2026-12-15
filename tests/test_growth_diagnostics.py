"""Growth diagnostics preserve policy, source safety and request counts offline."""

from contextlib import closing
import json
import sqlite3
from unittest import mock

from growth_store import GrowthStore
from memory_extraction import GeminiMemoryExtractor
from memory_service import MemoryService
from reflection_engine import OpenAIReflectionEngine
from reflection_service import ReflectionService
from self_model import evaluate_proposal
from tests.test_memory_extraction import FakeClient, response, record
from tests.test_reflection_adapter import StructuredClient, response as reflection_response
from tests.test_reflection_system import (
    ReflectionFixture, FakeReflectionEngine, claim, proposal, reflection_result,
)


class GrowthDiagnosticTests(ReflectionFixture):
    def reflect_with_events(self, payload):
        events = []
        service = ReflectionService(self.growth, FakeReflectionEngine(payload), diagnostics=events.append)
        return service.reflect(), events

    def supports(self, count, **changes):
        for index in range(count):
            self.turn(user=f"合成报告 {index} 的证据足够吗？")
        messages = self.growth.list_pending_turns()
        return reflection_result(proposals=[proposal(messages[1::2], **changes)])

    @staticmethod
    def proposal_event(events):
        return next(event for event in events if event.get("event") == "proposal_decision")

    def test_empty_and_disabled_do_not_call_adapters(self):
        events = []
        client = FakeClient(RuntimeError("must not request"))
        memory = MemoryService(self.memory_store, GeminiMemoryExtractor(client, "fake"), diagnostics=events.append)
        engine = FakeReflectionEngine()
        reflection = ReflectionService(self.growth, engine, diagnostics=events.append)
        self.assertEqual(memory.consolidate(), {"status": "empty"})
        self.assertEqual(reflection.reflect(), {"status": "empty"})
        self.assertEqual(ReflectionService(self.growth, engine, mode="off", diagnostics=events.append).reflect(),
                         {"status": "disabled"})
        self.assertEqual([event["status"] for event in events], ["empty", "empty", "disabled"])
        self.assertTrue(all(event["model_request_count"] == 0 for event in events))
        self.assertEqual(client.requests, [])
        self.assertEqual(engine.requests, [])

    def test_two_turn_hypothesis_records_activation_gap(self):
        result, events = self.reflect_with_events(self.supports(2))
        self.assertEqual(result["status"], "completed")
        event = self.proposal_event(events)
        self.assertEqual(event["valid_support_turn_count"], 2)
        self.assertEqual(event["current_status"], "hypothesis")
        self.assertEqual(event["behavior_key"], "uncertainty")
        self.assertEqual(event["not_active_reason"], "insufficient_activation_turns")
        self.assertEqual(events[-2]["effective_active_count"], 0)
        self.assertEqual(events[-1]["effective_turn_count"], 2)
        self.assertEqual(events[-1]["source_evidence_status"], "storage_verified")
        self.assertNotIn("证据不足", json.dumps(events, ensure_ascii=False))

    def test_three_turns_active_and_context_preparation_are_distinct(self):
        _, events = self.reflect_with_events(self.supports(3))
        event = self.proposal_event(events)
        self.assertEqual(event["valid_support_turn_count"], 3)
        self.assertEqual(event["current_status"], "active")
        self.assertIsNone(event["not_active_reason"])
        self.assertEqual(events[-2]["effective_active_count"], 1)
        trace = {}
        context = ReflectionService(self.growth, FakeReflectionEngine(), behavior_enabled=True).context_for(
            "处理这个任务。", trace=trace)
        self.assertIsNotNone(context)
        self.assertEqual(trace["retrieved_by_kind"]["self"], trace["formatted_ids"])
        self.assertEqual(trace["selected_ids"], trace["formatted_ids"])
        self.assertEqual(trace["effective_active_count"], 1)
        self.assertNotIn("injected_ids", trace)
        self.assertEqual(trace["evidence_use"], "not_established_by_injection")

    def test_same_key_different_text_is_not_silently_merged(self):
        self.reflect_with_events(self.supports(2))
        self.turn("第三份报告呢？", "证据不足，结论仍不确定。")
        messages = self.growth.list_pending_turns()
        _, events = self.reflect_with_events(reflection_result(proposals=[proposal(
            messages[1::2], text="面对证据缺口时明确标注不确定。")]))
        event = self.proposal_event(events)
        self.assertEqual(event["valid_support_turn_count"], 1)
        self.assertEqual(len(event["merged_same_text_claim_ids"]), 1)
        self.assertEqual(len(event["same_key_different_text_claim_ids"]), 1)
        self.assertEqual(event["transition_reason"], "insufficient_independent_observations")
        self.assertEqual(self.growth.current_snapshot()[0]["status"], "hypothesis")

    def test_normalized_exact_text_merges_existing_independent_support(self):
        self.reflect_with_events(self.supports(2))
        self.turn()
        messages = self.growth.list_pending_turns()
        _, events = self.reflect_with_events(reflection_result(proposals=[proposal(
            messages[1::2], text="在证据不足时标注不确定")]))
        event = self.proposal_event(events)
        self.assertEqual(event["merge_rule"], "normalized_exact_text")
        self.assertEqual(event["valid_support_turn_count"], 3)
        self.assertEqual(len(event["merged_same_text_claim_ids"]), 2)
        self.assertEqual(event["same_key_different_text_claim_ids"], [])
        self.assertEqual(event["current_status"], "active")

    def test_method_mismatch_has_three_supports_but_stays_hypothesis(self):
        self.turn()
        self.turn()
        self.turn(assistant="可以给出一个直接结论。")
        messages = self.growth.list_pending_turns()
        _, events = self.reflect_with_events(reflection_result(proposals=[proposal(messages[1::2])]))
        event = self.proposal_event(events)
        self.assertEqual(event["valid_support_turn_count"], 3)
        self.assertEqual(event["behavior_identification_status"], "not_matched")
        self.assertIsNone(event["behavior_key"])
        self.assertEqual(event["not_active_reason"], "behavior_method_not_matched")
        self.assertEqual(event["current_status"], "hypothesis")

    def test_wrong_quote_rejects_whole_batch_with_safe_reason(self):
        messages = self.turn()
        invalid = claim(messages[1], "合成推断。")
        invalid["source_quotes"] = ["never occurred private-marker"]
        result, events = self.reflect_with_events(reflection_result(inferences=[invalid]))
        self.assertEqual(result["status"], "failed")
        event = events[-1]
        self.assertEqual(event["failed_stage"], "validation")
        self.assertEqual(event["reason_code"], "invalid_source_quote")
        self.assertEqual(event["candidate_count"], 1)
        self.assertEqual(event["validated_candidate_count"], 0)
        self.assertEqual(event["rejected_candidate_count"], 1)
        self.assertEqual(event["saved_count"], 0)
        self.assertEqual(self.growth.pending_turn_count(), 1)
        self.assertNotIn("private-marker", json.dumps(events))

    def test_changed_snapshot_reports_invalid_evidence_and_saves_nothing(self):
        self.turn()

        def changed(messages, *_):
            with self.growth._connection:
                self.growth._connection.execute("UPDATE messages SET content=? WHERE id=?", ("合成来源变化", messages[0]["id"]))
            return reflection_result()

        result, events = self.reflect_with_events(changed)
        self.assertEqual(result["status"], "failed")
        self.assertEqual(events[-1]["failed_stage"], "save")
        self.assertEqual(events[-1]["reason_code"], "source_snapshot_changed")
        self.assertEqual(events[-1]["source_evidence_status"], "invalidated")
        self.assertEqual(self.growth.list_reflections(), [])

    def test_retrieval_exception_trace_contains_no_exception_body(self):
        trace = {}
        service = ReflectionService(self.growth, FakeReflectionEngine(), behavior_enabled=True)
        with mock.patch.object(self.growth, "context_claims", side_effect=RuntimeError("Authorization secret-private-body")):
            with self.assertRaises(RuntimeError):
                service.context_for("合成问题", trace=trace)
        self.assertEqual(trace["status"], "retrieval_failed")
        self.assertEqual(trace["exception_category"], "retrieval_error")
        self.assertEqual(trace["error_type"], "RuntimeError")
        self.assertNotIn("secret-private-body", json.dumps(trace))

    def test_selected_candidate_excluded_by_budget_is_not_formatted(self):
        messages = self.turn()
        self.reflect_with_events(reflection_result(inferences=[claim(messages[1], "合成候选" * 180)]))
        trace = {}
        service = ReflectionService(self.growth, FakeReflectionEngine(), reflection_context_enabled=True,
                                    max_context_chars=500)
        self.assertIsNone(service.context_for("合成候选", trace=trace))
        self.assertEqual(len(trace["retrieved_ids"]), 1)
        self.assertEqual(trace["selected_ids"], trace["budget_excluded_ids"])
        self.assertEqual(trace["formatted_ids"], [])
        self.assertEqual(trace["reason_code"], "budget_exhausted")
        self.assertIn("growth_character_budget", [item["reason"] for item in trace["exclusions"]])

    def test_callback_exception_and_disabled_diagnostics_preserve_behavior(self):
        payload = self.supports(3)
        copy_path = self.db_path.parent / "isolated-copy.db"
        with closing(sqlite3.connect(copy_path)) as connection:
            self.growth._connection.backup(connection)
        default_engine, observed_engine = FakeReflectionEngine(payload), FakeReflectionEngine(payload)

        def bad_observer(event):
            event.clear()
            raise RuntimeError("observer failure")

        with GrowthStore(copy_path) as copied:
            observed = ReflectionService(copied, observed_engine, diagnostics=bad_observer, behavior_enabled=True)
            default = ReflectionService(self.growth, default_engine, behavior_enabled=True)
            self.assertEqual(default.reflect(), observed.reflect())
            self.assertEqual(default_engine.requests, observed_engine.requests)
            self.assertEqual(default.context_for("合成问题"), observed.context_for("合成问题"))
            self.assertEqual(self.growth.current_snapshot()[0]["status"], "active")
            self.assertEqual(copied.current_snapshot()[0]["status"], "active")

    def test_rolled_back_state_does_not_emit_committed_proposal_events(self):
        payload = self.supports(3)
        with mock.patch.object(self.growth, "_make_version", side_effect=ValueError("synthetic storage failure")):
            result, events = self.reflect_with_events(payload)
        self.assertEqual(result["status"], "failed")
        self.assertFalse(any(event["stage"] == "self_model" for event in events))
        self.assertEqual(self.growth.current_snapshot(), [])
        self.assertEqual(self.growth.list_reflections(), [])

    def test_memory_saved_count_and_dedup_are_separate(self):
        self.turn("我住在香港。", "了解。")
        events = []
        client = FakeClient(response(json.dumps({"memories": [record()]})))
        service = MemoryService(self.memory_store, GeminiMemoryExtractor(client, "fake"), diagnostics=events.append)
        self.assertEqual(service.consolidate()["status"], "completed")
        self.assertEqual(events[-1]["saved_count"], 1)
        self.assertEqual(events[-1]["model_request_count"], 1)
        self.assertEqual(events[-1]["candidate_count"], 1)
        self.turn("我住在香港。", "了解。")
        pending = self.memory_store.pending_messages()
        client.result = response(json.dumps({"memories": [record(source_message_ids=[pending[0]["id"]])]}))
        self.assertEqual(service.consolidate()["status"], "completed")
        self.assertEqual(events[-1]["saved_count"], 0)
        self.assertEqual(events[-1]["deduplicated_count"], 1)
        self.assertEqual(len(events[-1]["memory_ids"]), 1)
        self.assertEqual(len(client.requests), 2)

    def test_adapter_parse_validation_response_and_request_failures_are_distinct(self):
        messages = self.turn()
        examples = [
            (reflection_response("private-not-json"), "parse", "invalid_json_response"),
            (reflection_response("{}"), "validation", "invalid_top_level"),
            (reflection_response("{}", finish="length"), "response", "response_incomplete"),
            (TimeoutError("Authorization: secret-value"), "request", "request_failed"),
        ]
        for raw, stage, reason in examples:
            with self.subTest(stage=stage):
                events = []
                client = StructuredClient(raw)
                engine = OpenAIReflectionEngine(client, "synthetic-alias")
                result = ReflectionService(self.growth, engine, diagnostics=events.append).reflect()
                self.assertEqual(result["status"], "failed")
                self.assertEqual(events[-1]["failed_stage"], stage)
                self.assertEqual(events[-1]["reason_code"], reason)
                self.assertEqual(events[-1]["model_request_count"], 1)
                self.assertEqual(len(client.requests), 1)
                self.assertNotIn("secret-value", json.dumps(events))
                self.assertNotIn("private-not-json", json.dumps(events))
        self.assertEqual(self.growth.pending_turn_count(), 1)

    def test_pure_trace_uses_existing_independent_support_filters(self):
        item = proposal([], text="在证据不足时标注不确定。")
        records = [
            dict(role="assistant", quote="证据不足，结论不确定。", turn_id=(1, 0), influenced=False),
            dict(role="assistant", quote="证据不足，结论不确定。", turn_id=(1, 0), influenced=False),
            dict(role="assistant", quote="证据不足，结论不确定。", turn_id=(1, 2), influenced=True),
            dict(role="assistant", quote="我喜欢标注不确定。", turn_id=(1, 4), influenced=False),
            dict(role="assistant", quote="你喜欢证据不足时提问。", turn_id=(1, 6), influenced=False),
            dict(role="user", quote="证据不足。", turn_id=(1, 8), influenced=False),
        ]
        trace = {}
        decision = evaluate_proposal(item, records, [], trace=trace)
        self.assertEqual(decision, evaluate_proposal(item, records, []))
        self.assertEqual(trace["valid_support_turn_count"], 1)
        self.assertEqual(trace["excluded_support_count"], 4)
        self.assertEqual(trace["not_active_reason"], "insufficient_independent_observations")
