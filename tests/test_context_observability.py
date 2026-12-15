"""Observe real request assembly without changing admission or model behavior."""

from contextlib import ExitStack
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import chat
from conversation_store import ConversationStore
from growth_store import GrowthStore
from memory_retrieval import MemoryRetriever
from memory_service import MemoryService
from memory_store import MemoryStore
from reflection_service import ReflectionService
from tests.test_chat import FakeClient, successful_stream
from tests.test_chat import FakeStream, chunk
from tests.test_memory_system import FakeExtractor
from tests.test_reflection_system import FakeReflectionEngine, proposal, reflection_result


class ContextObservabilityTests(unittest.TestCase):
    def setUp(self):
        self.stack = ExitStack()
        self.addCleanup(self.stack.close)
        directory = self.stack.enter_context(tempfile.TemporaryDirectory())
        self.path = Path(directory) / "synthetic.db"
        self.conversations = self.stack.enter_context(ConversationStore(self.path))
        self.memory = self.stack.enter_context(MemoryStore(self.path))
        self.growth = self.stack.enter_context(GrowthStore(self.path))
        self.current = self.conversations.create_conversation()
        self.memory_service = MemoryService(self.memory, FakeExtractor())
        self.reflection_service = self.stack.enter_context(ReflectionService(
            self.growth, FakeReflectionEngine(), behavior_enabled=True))

    def establish(self, count=3):
        for i in range(count):
            self.conversations.save_turn(self.current, f"Synthetic report {i}?", "证据不足，结论不确定。")
        pending = self.growth.list_pending_turns()
        self.growth.apply_reflection(pending, reflection_result(proposals=[proposal(pending[1::2])]),
                                     "fake", f"{count}-independent-turns")
        self.current = self.conversations.create_conversation()

    def send(self, diagnostics=True, **kwargs):
        client = FakeClient(successful_stream("Synthetic observation."))
        traces = []
        chat.send_turn(client, "fake", self.conversations, self.current, "Synthetic report evidence?",
                       memory_service=self.memory_service, reflection_service=self.reflection_service,
                       diagnostics=traces.append if diagnostics else None, **kwargs)
        return client.requests[0], traces

    def test_active_delivery_is_separate_from_model_understanding(self):
        self.establish()
        request, traces = self.send()
        detail = traces[-1]["context_injection"]
        self.assertEqual(detail["categories"]["self"]["injected_count"], 1)
        self.assertEqual(detail["categories"]["self"]["status"], "actual_injection_success")
        self.assertEqual(detail["semantic_effect"], "requires_review")
        self.assertIn("growth_references", json.dumps(request))
        self.assertEqual(traces[0]["status"], "prepared")
        self.assertEqual(traces[0]["context_injection"]["categories"]["self"]["status"], "context_prepared")
        self.assertEqual(traces[0]["context_injection"]["categories"]["self"]["injected_count"], 0)
        self.assertEqual(traces[0]["context_injection"]["categories"]["self"]["prepared_count"], 1)

    def test_budget_exclusion_retains_selection_ids(self):
        self.memory.add_manual("Synthetic report evidence telescope.")
        self.memory_service.retriever = MemoryRetriever(self.memory, max_chars=1)
        _, traces = self.send()
        memory = traces[-1]["context_injection"]["categories"]["memory"]
        self.assertEqual(memory["selected_count"], 1)
        self.assertEqual(memory["injected_count"], 0)
        self.assertEqual(memory["status"], "selected_but_budget_insufficient")
        self.assertIn("context_budget", [e["reason"] for e in memory["exclusions"]])

    def test_retrieval_exception_is_safe_and_not_empty_candidates(self):
        with mock.patch.object(self.memory, "search_candidates", side_effect=RuntimeError("private-body")), \
             mock.patch.object(self.growth, "context_claims", side_effect=RuntimeError("private-body")):
            _, traces = self.send()
        trace = traces[-1]
        self.assertEqual(trace["context_injection"]["categories"]["memory"]["status"], "retrieval_exception")
        self.assertEqual(trace["context_injection"]["categories"]["self"]["status"], "retrieval_exception")
        self.assertNotIn("private-body", json.dumps(trace))

    def test_diagnostics_on_off_assemble_identical_requests(self):
        self.establish()
        self.memory.add_manual("Synthetic report evidence telescope.")
        before = self.current
        first, _ = self.send(diagnostics=False)
        self.current = self.conversations.create_conversation()
        second, traces = self.send()
        self.assertEqual(first, second)
        self.assertEqual(traces[-1]["status"], "committed")
        self.assertEqual(len(self.conversations.load_messages(before)), 2)

    def test_request_failure_does_not_claim_actual_injection_success(self):
        self.establish()
        client = FakeClient(RuntimeError("secret-provider-error"))
        traces = []
        with self.assertRaises(RuntimeError):
            chat.send_turn(client, "fake", self.conversations, self.current, "Synthetic report evidence?",
                           reflection_service=self.reflection_service, diagnostics=traces.append)
        self.assertEqual(traces[-1]["status"], "request_failed")
        self.assertNotEqual(traces[-1]["context_injection"]["categories"]["self"]["status"],
                            "actual_injection_success")
        self.assertIsNone(traces[-1]["context_injection"]["categories"]["self"]["injected_count"])
        self.assertEqual(self.conversations.load_messages(self.current), [])
        self.assertNotIn("secret-provider-error", json.dumps(traces))

    def test_stream_failure_keeps_delivery_but_records_failure_without_saving(self):
        self.establish()
        traces = []
        stream = FakeStream([chunk("partial")], iteration_error=RuntimeError("secret-stream-body"))
        with self.assertRaises(RuntimeError):
            chat.send_turn(FakeClient(stream), "fake", self.conversations, self.current, "Evidence?",
                           reflection_service=self.reflection_service, diagnostics=traces.append)
        self.assertEqual(traces[-1]["status"], "stream_failed")
        self.assertEqual(traces[-1]["context_injection"]["categories"]["self"]["injected_count"], 1)
        self.assertEqual(self.conversations.load_messages(self.current), [])
        self.assertNotIn("secret-stream-body", json.dumps(traces))

    def test_message_limit_skip_is_not_no_candidates(self):
        self.establish()
        request, traces = self.send(max_context_messages=1)
        self.assertEqual(len(request["messages"]), 1)
        self.assertEqual(traces[-1]["context_injection"]["categories"]["self"]["status"], "message_limit")
        self.assertEqual(traces[-1]["context_injection"]["categories"]["self"]["injected_count"], 0)

    def test_diagnostic_only_database_read_failure_does_not_suppress_delivery(self):
        self.establish()
        real = self.growth._connection

        class ObserverReadFault:
            def execute(self, sql, *args):
                if sql.startswith("SELECT status,COUNT(*) FROM self_model_state GROUP BY status"):
                    raise RuntimeError("private-observer-fault")
                return real.execute(sql, *args)

            def __getattr__(self, name):
                return getattr(real, name)

            def __enter__(self):
                real.__enter__()
                return self

            def __exit__(self, *args):
                return real.__exit__(*args)

        with mock.patch.object(self.growth, "_connection", ObserverReadFault()):
            first, _ = self.send(diagnostics=False)
            self.current = self.conversations.create_conversation()
            second, traces = self.send()
        self.assertEqual(first, second)
        self.assertEqual(traces[-1]["context_injection"]["categories"]["self"]["injected_count"], 1)
        self.assertEqual(traces[-1]["growth_retrieval"]["diagnostic_status"], "unavailable")
        self.assertNotIn("private-observer-fault", json.dumps(traces))

    def test_proposal_diagnostic_read_failure_does_not_roll_back_admission(self):
        for index in range(3):
            self.conversations.save_turn(self.current, str(index), "证据不足，结论不确定。")
        messages = self.growth.list_pending_turns()
        self.reflection_service.engine = FakeReflectionEngine(
            reflection_result(proposals=[proposal(messages[1::2])]))
        events = []
        self.reflection_service.diagnostics = events.append
        real = self.growth._connection

        class ProposalReadFault:
            def execute(self, sql, *args):
                if sql.startswith("SELECT status,behavior_key,claim_id FROM self_model_state"):
                    raise RuntimeError("private-proposal-observer-fault")
                return real.execute(sql, *args)

            def __getattr__(self, name):
                return getattr(real, name)

            def __enter__(self):
                real.__enter__()
                return self

            def __exit__(self, *args):
                return real.__exit__(*args)

        with mock.patch.object(self.growth, "_connection", ProposalReadFault()):
            result = self.reflection_service.reflect()
        self.assertEqual(result["status"], "completed")
        self.assertEqual(self.growth.current_snapshot()[0]["status"], "active")
        failed_observation = next(event for event in events if event.get("event") == "proposal_decision")
        self.assertEqual(failed_observation["status"], "unavailable")
        self.assertEqual(failed_observation["failed_stage"], "diagnostic_read")
        self.assertNotIn("private-proposal-observer-fault", json.dumps(events))

    def test_unusable_growth_candidate_is_distinct_from_empty_retrieval(self):
        for reason, status in (("candidate_evidence_invalid", "candidate_invalid"),
                               ("behavior_method_not_matched", "method_mismatch")):
            with self.subTest(reason=reason):
                def no_valid_candidates(*args, trace=None, **kwargs):
                    trace.update(raw_state_counts={}, effective_active_count=0,
                                 exclusions=[{"id": 17, "kind": "self", "reason": reason}])
                    return []
                with mock.patch.object(self.growth, "context_claims", side_effect=no_valid_candidates):
                    _, traces = self.send()
                self.assertEqual(traces[-1]["context_injection"]["categories"]["self"]["status"], status)

    def test_two_turn_hypothesis_is_visible_as_no_active_candidates(self):
        self.establish(count=2)
        _, traces = self.send()
        detail = traces[-1]["context_injection"]["categories"]["self"]
        self.assertEqual(detail["status"], "no_active_candidates")
        self.assertEqual(detail["raw_state_counts"]["hypothesis"], 1)
        self.assertEqual(detail["effective_active_count"], 0)
        self.assertEqual(detail["injected_count"], 0)

    def test_active_but_disabled_behavior_is_not_empty_growth(self):
        self.establish()
        self.reflection_service.behavior_enabled = False
        self.reflection_service.reflection_context_enabled = True
        _, traces = self.send()
        detail = traces[-1]["context_injection"]["categories"]["self"]
        self.assertEqual(detail["status"], "active_not_selected")
        self.assertEqual(detail["effective_active_count"], 1)
        self.assertEqual(detail["injected_count"], 0)
        self.assertEqual(detail["exclusions"][-1]["reason"], "self_behavior_disabled")


if __name__ == "__main__":
    unittest.main()
