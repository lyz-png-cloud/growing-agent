"""Conversation recall uses synthetic data and preserves evidence privacy atomically."""

from pathlib import Path
import json
import sqlite3
import tempfile
import unittest

import chat
from conversation_recall import ConversationRecall, route_query
from conversation_store import ConversationStore
from growth_store import GrowthStore
from memory_models import MemoryCandidate
from memory_service import MemoryService
from memory_store import MemoryStore, DELETED_MESSAGE
from reflection_service import ReflectionService
from tests.test_chat import FakeClient, FakeStream, chunk, successful_stream
from tests.test_reflection_system import FakeReflectionEngine, proposal, reflection_result


class RecallPrivacyTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        path = Path(self.directory.name) / "synthetic.db"
        self.conversations = ConversationStore(path)
        self.addCleanup(self.conversations.close)
        self.memory = MemoryStore(path)
        self.addCleanup(self.memory.close)
        self.growth = GrowthStore(path)
        self.addCleanup(self.growth.close)
        self.service = MemoryService(self.memory, None)

    def seed(self, extract=True):
        previous = self.conversations.create_conversation()
        self.conversations.save_turn(previous, "我的合成代号是 SYNTHETIC_RECALL_821。", "已收到合成陈述。")
        messages = self.memory.pending_messages()
        if not extract:
            return previous, messages, None
        candidate = MemoryCandidate(
            content="用户的合成代号是 SYNTHETIC_RECALL_821。", memory_type="semantic",
            subject="user", claim_key="user.synthetic.recall_code", evidence_kind="statement",
            confidence=0.9, importance=0.8, source_message_ids=(messages[0]["id"],),
            source_quotes=(messages[0]["content"],))
        self.memory.apply_extraction(messages, [candidate], "seed-memory")
        return previous, messages, self.memory.list_memories()[0]

    def recall(self, current, reply="上次的合成代号是 SYNTHETIC_RECALL_821。", **options):
        client = FakeClient(successful_stream(reply))
        chat.send_turn(client, "synthetic", self.conversations, current,
                       "上次我们聊了什么？", memory_service=self.service, **options)
        return client

    def test_forget_covers_recalled_and_indirect_history_turns(self):
        _, _, memory = self.seed()
        recalled = self.conversations.create_conversation()
        self.recall(recalled)
        chat.send_turn(FakeClient(successful_stream("再次转述 SYNTHETIC_RECALL_821。")), "synthetic",
                       self.conversations, recalled, "请继续。", memory_service=self.service)
        messages = self.memory.pending_messages()
        source = next(message for message in messages
                      if message["conversation_id"] == recalled and message["role"] == "assistant")
        derivative = MemoryCandidate(
            content="合成档案转述代号 SYNTHETIC_RECALL_821。", memory_type="semantic",
            subject="other", claim_key="other.synthetic.recall_copy", evidence_kind="inference",
            confidence=0.5, importance=0.8, source_message_ids=(source["id"],),
            source_quotes=(source["content"],))
        self.memory.apply_extraction(messages, [derivative], "derived-memory")
        unrelated = self.conversations.create_conversation()
        self.conversations.save_turn(unrelated, "独立问题。", "独立答复。")
        before = self.conversations.load_messages(unrelated)
        self.memory.forget_memory(memory["id"])
        self.assertEqual(self.memory.load_safe_chat_messages(recalled), [])
        copied = next(item for item in self.memory.list_memories(include_inactive=True)
                      if item["claim_key"] == derivative.claim_key)
        self.assertNotEqual(copied["status"], "active")
        self.assertEqual(self.conversations.load_messages(unrelated), before)

    def test_later_extracted_source_memory_purge_covers_prior_raw_recall(self):
        _, original, _ = self.seed(extract=False)
        recalled = self.conversations.create_conversation()
        self.recall(recalled)
        pending = self.memory.pending_messages()
        candidate = MemoryCandidate(
            content="用户合成代号是 SYNTHETIC_RECALL_821。", memory_type="semantic",
            subject="user", claim_key="user.synthetic.late_code", evidence_kind="statement",
            confidence=0.9, importance=0.8, source_message_ids=(original[0]["id"],),
            source_quotes=(original[0]["content"],))
        self.memory.apply_extraction(pending, [candidate], "late-memory")
        self.memory.forget_memory(self.memory.list_memories()[0]["id"], purge=True)
        raw = self.conversations.load_messages(recalled)
        self.assertEqual(len(raw), 2)
        self.assertTrue(all(message["content"] == DELETED_MESSAGE for message in raw))
        self.assertNotIn("SYNTHETIC_RECALL_821", json.dumps(raw))

    def test_forget_during_stream_rolls_back_complete_recall_turn(self):
        _, _, memory = self.seed()
        current = self.conversations.create_conversation()
        stream = successful_stream("旧证据不应保存。")
        with self.assertRaises(ValueError):
            chat.send_turn(FakeClient(stream), "synthetic", self.conversations, current,
                           "上次我们聊了什么？", memory_service=self.service,
                           on_text=lambda _: self.memory.forget_memory(memory["id"]))
        self.assertEqual(stream.close_calls, 1)
        self.assertEqual(self.conversations.load_messages(current), [])
        count = self.memory._connection.execute(
            "SELECT COUNT(*) FROM conversation_context_usage").fetchone()[0]
        self.assertEqual(count, 0)

    def test_source_metadata_change_during_stream_rejects_snapshot(self):
        _, source, _ = self.seed(extract=False)
        current = self.conversations.create_conversation()

        def change_timestamp(_):
            with self.conversations._connection:
                self.conversations._connection.execute("UPDATE messages SET created_at=? WHERE id=?",
                    ("2000-01-01T00:00:00.000000+00:00", source[0]["id"]))

        with self.assertRaises(ValueError):
            chat.send_turn(FakeClient(successful_stream("旧时间证据不应保存。")), "synthetic",
                           self.conversations, current, "上次我们聊了什么？",
                           memory_service=self.service, on_text=change_timestamp)
        self.assertEqual(self.conversations.load_messages(current), [])

    def test_recall_link_write_failure_rolls_back_reply_and_provenance(self):
        previous, _, _ = self.seed()
        current = self.conversations.create_conversation()
        before = self.conversations.load_messages(previous)
        with self.memory._connection:
            self.memory._connection.execute("""CREATE TRIGGER fail_recall_usage
                BEFORE INSERT ON conversation_context_usage
                BEGIN SELECT RAISE(ABORT, 'synthetic recall write failure'); END""")
        with self.assertRaises(sqlite3.IntegrityError):
            self.recall(current)
        self.assertEqual(self.conversations.load_messages(current), [])
        self.assertEqual(self.conversations.load_messages(previous), before)
        counts = self.memory._connection.execute(
            "SELECT COUNT(*) FROM memory_context_usage").fetchone()[0]
        self.assertEqual(counts, 0)

    def test_incomplete_stream_does_not_write_recall_links(self):
        self.seed()
        current = self.conversations.create_conversation()
        stream = FakeStream([chunk("未完整结束。"), chunk(finish_reason="length")])
        with self.assertRaises(chat.IncompleteReplyError):
            chat.send_turn(FakeClient(stream), "synthetic", self.conversations, current,
                           "上次我们聊了什么？", memory_service=self.service)
        self.assertEqual(self.conversations.load_messages(current), [])
        self.assertEqual(self.memory._connection.execute(
            "SELECT COUNT(*) FROM conversation_context_usage").fetchone()[0], 0)

    def test_date_recall_filters_forgotten_source_even_with_memory_disabled(self):
        previous, _, memory = self.seed()
        with self.conversations._connection:
            self.conversations._connection.execute(
                "UPDATE messages SET created_at=? WHERE conversation_id=?",
                ("2026-10-10T16:30:00.000000+00:00", previous))
        current = self.conversations.create_conversation()
        route, interval = route_query("2026-10-11 聊了什么？")
        before = ConversationRecall(self.conversations._connection).retrieve(route, current, interval)
        self.assertEqual(len(before[1]), 2)
        self.memory.forget_memory(memory["id"])
        context, selected, trace = ConversationRecall(self.conversations._connection).retrieve(
            route, current, interval)
        self.assertEqual(selected, [])
        self.assertNotIn("SYNTHETIC_RECALL_821", context)
        self.assertEqual(trace["injected_message_ids"], [])

    def test_date_partial_counts_requested_day_instead_of_entire_session(self):
        session = self.conversations.create_conversation()
        self.conversations.save_turn(session, "第一天的合成问题。", "第一天的答复。")
        self.conversations.save_turn(session, "第二天的合成问题。", "第二天的答复。")
        with self.conversations._connection:
            self.conversations._connection.execute(
                "UPDATE messages SET created_at=? WHERE conversation_id=? AND position<=2",
                ("2026-10-09T16:30:00.000000+00:00", session))
            self.conversations._connection.execute(
                "UPDATE messages SET created_at=? WHERE conversation_id=? AND position>2",
                ("2026-10-10T16:30:00.000000+00:00", session))
        current = self.conversations.create_conversation()
        route, interval = route_query("2026-10-11 聊了什么？")
        context, selected, trace = ConversationRecall(self.conversations._connection).retrieve(
            route, current, interval)
        self.assertEqual(len(selected), 2)
        self.assertNotIn("第一天的合成问题", context)
        self.assertIn("第二天的合成问题", context)
        self.assertFalse(trace["partial"])

    def test_small_character_budget_omits_whole_turn_without_truncation(self):
        previous = self.conversations.create_conversation()
        self.conversations.save_turn(previous, "SYNTHETIC_LONG_NEGATION " + "x" * 1000,
                                     "不成立，必须保留此否定。" + "y" * 1000)
        current = self.conversations.create_conversation()
        context, selected, trace = ConversationRecall(
            self.conversations._connection, max_chars=600).retrieve("previous_session", current)
        self.assertEqual(selected, [])
        self.assertNotIn("SYNTHETIC_LONG_NEGATION", context)
        self.assertLessEqual(len(context), 600)
        self.assertTrue(trace["partial"])

    def test_self_disabled_recall_does_not_reintroduce_growth_conditioned_reply(self):
        observed = self.conversations.create_conversation()
        for number in range(3):
            self.conversations.save_turn(observed, f"判断合成报告 {number}。", "证据不足，仍不确定。")
        pending = self.growth.list_pending_turns()
        self.growth.apply_reflection(pending, reflection_result(proposals=[proposal(pending[1::2])]),
                                    "synthetic", "establish-self")
        guided = ReflectionService(self.growth, FakeReflectionEngine(), behavior_enabled=True)
        previous = self.conversations.create_conversation()
        chat.send_turn(FakeClient(successful_stream("SYNTHETIC_GUIDED_REPLY，证据不足。")), "synthetic",
                       self.conversations, previous, "继续判断报告。", reflection_service=guided)
        current = self.conversations.create_conversation()
        client = self.recall(current, reply="未找到可用的上次会话证据。")
        sent = json.dumps(client.requests[0]["messages"], ensure_ascii=False)
        self.assertNotIn("SYNTHETIC_GUIDED_REPLY", sent)
        self.assertIn('"messages":[]', client.requests[0]["messages"][0]["content"])


if __name__ == "__main__":
    unittest.main()
