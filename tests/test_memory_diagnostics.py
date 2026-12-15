"""Temporal routes and observable diagnostics, with isolated synthetic databases."""

import json
import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path
from unittest import mock

import chat
from conversation_store import ConversationStore
from conversation_recall import ConversationRecall, RECALL_RULES, route_query
from memory_retrieval import MemoryRetriever
from memory_service import MemoryService
from memory_store import MemoryStore
from tests.test_chat import FakeClient, successful_stream
from tests.test_memory_system import candidate, FakeExtractor


class TemporalDiagnosticsTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.path = Path(self.directory.name) / "isolated.db"
        self.conversations = ConversationStore(self.path)
        self.memories = MemoryStore(self.path)
        self.service = MemoryService(self.memories, FakeExtractor())
        self.old = self.conversations.create_conversation()
        self.conversations.save_turn(self.old, "Synthetic cyan telescope project.", "We compared lens options.")
        self.empty = self.conversations.create_conversation()
        self.current = self.conversations.create_conversation()

    def tearDown(self):
        self.memories.close()
        self.conversations.close()
        self.directory.cleanup()

    def send(self, prompt, reply="A grounded synthetic reply.", **kwargs):
        client = FakeClient(successful_stream(reply))
        traces = []
        chat.send_turn(client, "fake", self.conversations, self.current, prompt,
                       memory_service=self.service, diagnostics=traces.append, **kwargs)
        return client.requests[0], traces[-1]

    def test_previous_session_excludes_current_and_empty_sessions(self):
        self.conversations.save_turn(self.current, "Current content.", "Current reply.")
        request, trace = self.send("What information about our last conversation can you recall?")
        self.assertEqual(trace["session_ids"], [self.old])
        self.assertEqual(trace["injected_message_ids"], [1, 2])
        self.assertEqual(trace["strategy"], "previous_session")
        self.assertIn("Synthetic cyan", request["messages"][0]["content"])
        self.assertNotIn("Current content", request["messages"][0]["content"])

    def test_fuzzy_retry_preserves_previous_session_route(self):
        self.send("上次我们聊了什么？", "没有跨会话记忆。")
        request, trace = self.send("Let's try again.")
        self.assertEqual(trace["strategy"], "previous_session")
        self.assertEqual(trace["session_ids"], [self.old])
        self.assertIn("Synthetic cyan", request["messages"][0]["content"])

    def test_fact_diagnostics_distinguish_retrieved_and_injected_ids(self):
        a = self.memories.add_manual("Synthetic instrument oboe.")
        b = self.memories.add_manual("Synthetic instrument cello.")
        self.service.retriever = MemoryRetriever(self.memories, max_chars=530)
        _, trace = self.send("Synthetic instrument")
        self.assertEqual(set(trace["retrieved_ids"]), {a["id"], b["id"]})
        self.assertLess(len(trace["injected_ids"]), len(trace["retrieved_ids"]))
        self.assertTrue(trace["retrieval_triggered"])
        self.assertNotIn("oboe", json.dumps(trace))

    def test_message_limit_reports_evidence_omission(self):
        request, trace = self.send("上次我们聊了什么？", max_context_messages=1)
        self.assertEqual(len(request["messages"]), 1)
        self.assertEqual(trace["injected_message_ids"], [])
        self.assertEqual(trace["context_omitted"], "message_limit")

    def test_detects_denial_after_supplied_evidence_without_claiming_semantic_judgment(self):
        _, trace = self.send("上次我们聊了什么？", "我没有跨会话记忆。")
        self.assertEqual(trace["evidence_use"], "denial_despite_evidence")
        _, trace = self.send("上次我们聊了什么？", "聊了 telescope 项目。")
        self.assertEqual(trace["evidence_use"], "requires_review")

    def test_no_previous_nonempty_session_returns_explicit_empty_evidence(self):
        self.current = self.old
        request, trace = self.send("上次我们聊了什么？")
        self.assertEqual(trace["session_ids"], [])
        self.assertIn('"messages":[]', request["messages"][0]["content"])
        self.assertIn("未找到", request["messages"][0]["content"])

    def test_date_uses_hong_kong_boundary_and_excludes_other_days(self):
        with self.conversations._connection as conn:
            conn.execute("UPDATE messages SET created_at='2026-10-02T16:00:00+00:00' WHERE conversation_id=?", (self.old,))
        request, trace = self.send("2026-10-03 我们聊了什么？")
        self.assertEqual(trace["strategy"], "date")
        self.assertEqual(trace["injected_message_ids"], [1, 2])
        self.assertIn("telescope", request["messages"][0]["content"])
        _, trace = self.send("2026-10-02 我们聊了什么？")
        self.assertEqual(trace["injected_message_ids"], [])

    def test_relative_date_and_invalid_date_are_local_and_explicit(self):
        now = datetime(2026, 10, 10, 17, tzinfo=timezone.utc)
        route, interval = route_query("昨天我们聊了什么？", now=now)
        self.assertEqual(route, "date")
        self.assertEqual(interval[0].isoformat(), "2026-10-09T16:00:00+00:00")
        self.assertEqual(route_query("2026-02-30 我们聊了什么？")[0], "invalid_date")
        self.assertEqual(route_query("2026-10-03 是星期几？")[0], "lexical")

    def test_event_time_retrieval_does_not_require_date_word_overlap(self):
        record = self.memories.add_manual("Synthetic comet observation.")
        with self.memories._connection as conn:
            conn.execute("UPDATE memories SET event_time='2026-10-03' WHERE id=?", (record["id"],))
        _, trace = self.send("2026-10-03 发生什么经历？")
        self.assertEqual(trace["injected_ids"], [record["id"]])
        self.assertEqual(trace["search_backend"], "event_time")

    def test_recall_content_changed_during_request_rolls_back_reply(self):
        client = FakeClient(successful_stream())
        original = client.create
        def create(**kwargs):
            with self.memories._connection as conn:
                conn.execute("UPDATE messages SET content='changed' WHERE id=1")
            return original(**kwargs)
        client.create = create
        client.chat.completions.create = create
        with self.assertRaises(ValueError):
            chat.send_turn(client, "fake", self.conversations, self.current,
                           "上次我们聊了什么？", memory_service=self.service)
        self.assertEqual(self.conversations.load_messages(self.current), [])

    def test_forgetting_later_extracted_evidence_blocks_recalled_descendants(self):
        self.send("上次我们聊了什么？", "We discussed the cyan telescope.")
        self.send("Explain that again.", "Cyan telescope again.")
        messages = self.memories.pending_messages(max_turns=1)
        self.memories.apply_extraction(messages, [candidate(messages[0], "Synthetic cyan telescope project.")], "late")
        source = self.memories.list_memories()[0]
        self.memories.forget_memory(source["id"])
        self.assertEqual(self.conversations.load_context_messages(self.current, 30), [])
        request, trace = self.send("上次我们聊了什么？")
        self.assertEqual(trace["session_ids"], [self.old])
        self.assertEqual(trace["injected_message_ids"], [])
        self.assertNotIn("cyan telescope", json.dumps(request["messages"]))

    def test_purge_removes_recalled_descendant_text(self):
        self.send("上次我们聊了什么？", "We discussed the cyan telescope.")
        messages = self.memories.pending_messages(max_turns=1)
        self.memories.apply_extraction(messages, [candidate(messages[0], "Synthetic cyan telescope project.")], "late")
        self.memories.forget_memory(self.memories.list_memories()[0]["id"], purge=True)
        raw = self.conversations.load_messages(self.current)
        self.assertNotIn("cyan telescope", json.dumps(raw))

    def test_recall_whole_turn_budget_does_not_truncate_content(self):
        with self.conversations._connection as conn:
            conn.execute("UPDATE messages SET content=? WHERE id=1", ("long" * 800 + " not a real event",))
        context, records, trace = ConversationRecall(self.conversations._connection, 500).retrieve(
            "previous_session", self.current)
        self.assertEqual(records, [])
        self.assertTrue(trace["partial"])
        self.assertLessEqual(len(context), 500)

    def test_diagnostic_callback_failure_does_not_break_chat(self):
        client = FakeClient(successful_stream("saved"))
        chat.send_turn(client, "fake", self.conversations, self.current,
                       "上次我们聊了什么？", memory_service=self.service,
                       diagnostics=mock.Mock(side_effect=RuntimeError("secret")))
        self.assertEqual(len(self.conversations.load_messages(self.current)), 2)

    def test_disabled_condition_has_no_retrieval_or_runtime_personality_prompt(self):
        client = FakeClient(successful_stream())
        traces = []
        chat.send_turn(client, "fake", self.conversations, self.current, "recall?", diagnostics=traces.append)
        self.assertFalse(traces[-1]["retrieval_triggered"])
        self.assertEqual(client.requests[0]["messages"], [{"role": "user", "content": "recall?"}])

    def test_no_reference_does_not_report_message_limit_at_default_budget(self):
        _, trace = self.send("Unknown unrelated topic")
        self.assertNotIn("context_omitted", trace)

    def test_combined_memory_and_capability_text_obeys_character_budget(self):
        self.memories.add_manual("Synthetic instrument oboe.")
        self.service.retriever = MemoryRetriever(self.memories, max_chars=600)
        request, _ = self.send("instrument oboe")
        self.assertLessEqual(len(request["messages"][0]["content"]), 600)

    def test_self_experience_question_receives_program_capability_with_empty_evidence(self):
        request, trace = self.send("你已经从哪些具体经历形成了个人爱好、情绪或性格？")
        self.assertIn(chat.RUNTIME_CAPABILITIES, request["messages"][0]["content"])
        self.assertEqual(trace["injected_ids"], [])


if __name__ == "__main__":
    unittest.main()
