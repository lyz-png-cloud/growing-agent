"""v0.3 integration and failure tests; temporary SQLite only, no live API."""

import copy
import json
import os
from contextlib import closing
from datetime import datetime, timedelta, timezone
from pathlib import Path
import sqlite3
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

import chat
from conversation_store import ConversationStore
from memory_models import MemoryCandidate
from memory_retrieval import MemoryRetriever, REFERENCE_RULES
from memory_service import MemoryService
from memory_store import MemoryStore
from tests.test_chat import FakeClient, successful_stream


class FakeExtractor:
    def __init__(self, result=(), error=None):
        self.result = result
        self.error = error
        self.requests = []

    def extract(self, messages, existing):
        self.requests.append((copy.deepcopy(messages), copy.deepcopy(existing)))
        if self.error is not None:
            raise self.error
        if callable(self.result):
            return self.result(messages, existing)
        return list(self.result)


def candidate(message, content=None, claim_key="user.residence", **overrides):
    values = dict(
        content=content or message["content"], memory_type="semantic",
        subject="user", claim_key=claim_key, evidence_kind="statement",
        confidence=0.9, importance=0.8,
        source_message_ids=(message["id"],), source_quotes=(message["content"],),
    )
    values.update(overrides)
    return MemoryCandidate(**values)


class DatabaseFixture(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp_dir.cleanup)
        self.db_path = Path(self.temp_dir.name) / "agent.db"
        self.chat_store = ConversationStore(self.db_path)
        self.addCleanup(self.chat_store.close)
        self.memory_store = MemoryStore(self.db_path)
        self.addCleanup(self.memory_store.close)
        self.conversation_id = self.chat_store.create_conversation()

    def turn(self, user="我现在住在上海。", reply="已了解。", conversation_id=None):
        self.chat_store.save_turn(conversation_id or self.conversation_id, user, reply)
        return self.memory_store.pending_messages(max_turns=100, max_chars=100000)

    def extract_pending(self, content=None, claim_key="user.residence", **overrides):
        messages = self.memory_store.pending_messages(max_turns=100, max_chars=100000)
        source = next(message for message in reversed(messages) if message["role"] == "user")
        value = candidate(source, content, claim_key, **overrides)
        result = self.memory_store.apply_extraction(messages, [value], f"batch-{source['id']}")
        return result, self.memory_store.list_memories(include_inactive=True)


class MemoryStorageTests(DatabaseFixture):
    def test_extraction_has_message_and_conversation_provenance(self):
        messages = self.turn("我在 2024 年完成了马拉松。")
        self.extract_pending(memory_type="episodic", claim_key="user.marathon.2024",
                             event_time="2024-01-01")
        memory = self.memory_store.list_memories()[0]
        detailed = self.memory_store.get_memory(memory["id"])
        self.assertEqual(detailed["content"], "我在 2024 年完成了马拉松。")
        self.assertEqual(detailed["memory_type"], "episodic")
        self.assertEqual(detailed["event_time"], "2024-01-01")
        self.assertEqual(detailed["status"], "active")
        self.assertEqual(detailed["sources"][0]["message_id"], messages[0]["id"])
        self.assertEqual(detailed["sources"][0]["conversation_id"], self.conversation_id)
        self.assertEqual(detailed["sources"][0]["quote"], messages[0]["content"])
        for field in ("created_at", "updated_at"):
            self.assertEqual(datetime.fromisoformat(detailed[field]).utcoffset(), timedelta(0))

    def test_repeated_batch_is_idempotent(self):
        messages = self.turn()
        values = [candidate(messages[0])]
        self.memory_store.apply_extraction(messages, values, "identical-batch")
        before = self.memory_store.list_memories(include_inactive=True)
        self.memory_store.apply_extraction(messages, values, "identical-batch")
        self.assertEqual(self.memory_store.list_memories(include_inactive=True), before)
        self.assertEqual(self.memory_store.pending_turn_count(), 0)

    def test_duplicate_from_new_dialogue_merges_sources(self):
        self.turn()
        self.extract_pending()
        original = self.memory_store.list_memories()[0]
        self.turn()
        self.extract_pending()
        memories = self.memory_store.list_memories()
        self.assertEqual(len(memories), 1)
        self.assertEqual(memories[0]["id"], original["id"])
        self.assertEqual(len(self.memory_store.get_memory(original["id"])["sources"]), 2)

    def test_new_statement_supersedes_old_statement_and_preserves_old_evidence(self):
        self.turn("我现在住在上海。")
        self.extract_pending()
        old = self.memory_store.list_memories()[0]
        self.turn("我已经搬到北京，现在住在北京。")
        self.extract_pending(supersedes_id=old["id"])
        active = self.memory_store.list_memories()
        self.assertEqual(len(active), 1)
        self.assertIn("北京", active[0]["content"])
        old_record = self.memory_store.get_memory(old["id"])
        self.assertEqual(old_record["status"], "superseded")
        self.assertIn("上海", old_record["content"])
        self.assertTrue(old_record["sources"])

    def test_same_batch_temporal_changes_leave_only_latest_statement_active(self):
        self.turn("我现在住在上海。")
        messages = self.turn("我已搬家，现在住在北京。")
        earlier = candidate(messages[0], "用户自述现在住在上海。")
        later = candidate(messages[2], "用户自述现在住在北京。")
        self.memory_store.apply_extraction(messages, [later, earlier], "two-temporal-statements")
        active = self.memory_store.list_memories()
        self.assertEqual(len(active), 1)
        self.assertIn("北京", active[0]["content"])
        all_records = self.memory_store.list_memories(include_inactive=True)
        self.assertEqual(len(all_records), 2)
        self.assertEqual({m["status"] for m in all_records}, {"active", "superseded"})

    def test_deduplication_still_applies_explicit_supersession(self):
        self.turn("我现在住在上海。")
        self.extract_pending()
        old = self.memory_store.list_memories()[0]
        self.turn("我现在住在北京。")
        self.extract_pending()
        existing_new = next(m for m in self.memory_store.list_memories() if "北京" in m["content"])
        self.turn("我现在住在北京。")
        self.extract_pending(supersedes_id=old["id"])
        self.assertEqual([m["id"] for m in self.memory_store.list_memories()], [existing_new["id"]])
        self.assertEqual(self.memory_store.get_memory(old["id"])["status"], "superseded")

    def test_historical_backlog_cannot_undo_later_manual_correction(self):
        self.turn("我现在住在上海。")
        self.extract_pending()
        original = self.memory_store.list_memories()[0]
        messages = self.turn("我的住址在上海市。")
        correction = self.memory_store.correct_memory(original["id"], "用户现在住在北京。")
        outdated = candidate(messages[0], "用户住在上海市。", supersedes_id=correction["id"])
        result = self.memory_store.apply_extraction(messages, [outdated], "historical-backlog")
        self.assertEqual(result["skipped"], 1)
        self.assertEqual([m["id"] for m in self.memory_store.list_memories()], [correction["id"]])
        self.assertNotIn("上海", json.dumps(self.memory_store.load_safe_chat_messages(
            self.conversation_id), ensure_ascii=False))

    def test_forgotten_claim_cannot_be_revived_by_older_paraphrased_statement(self):
        self.turn("我现在住在香港。")
        self.extract_pending("用户自述住在香港。")
        original = self.memory_store.list_memories()[0]
        pending = self.turn("我仍然住在香港。")
        older_repetition = candidate(pending[0], "用户的居住地为香港。")
        self.memory_store.forget_memory(original["id"])
        try:
            self.memory_store.apply_extraction(pending, [older_repetition], "forgotten-claim-paraphrase")
        except ValueError:
            pass  # Suppression can reject a snapshot read before the forget.
        self.assertEqual(self.memory_store.list_memories(), [])
        self.assertEqual(MemoryRetriever(self.memory_store).retrieve("香港居住地"), [])
        self.assertNotIn("香港", json.dumps(self.memory_store.load_safe_chat_messages(
            self.conversation_id), ensure_ascii=False))

    def test_new_user_evidence_can_return_to_corrected_former_state(self):
        former_content = "用户自述现在住在香港。"
        self.turn("我现在住在香港。")
        self.extract_pending(former_content)
        former = self.memory_store.list_memories()[0]
        corrected = self.memory_store.correct_memory(former["id"], "用户自述现在住在深圳。")
        pending = self.turn("我又从深圳搬回香港，现在住在香港。")
        fresh_return = candidate(pending[0], former_content, supersedes_id=corrected["id"])
        result = self.memory_store.apply_extraction(pending, [fresh_return], "fresh-return-to-hong-kong")
        active = self.memory_store.list_memories()
        self.assertEqual(len(active), 1)
        self.assertEqual(active[0]["content"], former_content)
        self.assertNotEqual(active[0]["id"], former["id"])
        self.assertEqual(active[0]["source_message_ids"], (pending[0]["id"],))
        self.assertEqual(self.memory_store.get_memory(corrected["id"])["status"], "superseded")
        self.assertEqual(result["updated"], 1)
        self.assertEqual([m["id"] for m in MemoryRetriever(self.memory_store).retrieve("香港住址")],
                         [active[0]["id"]])

    def test_inference_does_not_supersede_user_statement(self):
        self.turn("我现在住在上海。")
        self.extract_pending()
        original = self.memory_store.list_memories()[0]
        messages = self.turn("继续聊吧。", "我猜用户住在北京。")
        inferred = candidate(messages[-1], "用户可能住在北京。", evidence_kind="inference",
                             confidence=0.5, supersedes_id=original["id"])
        try:
            self.memory_store.apply_extraction(messages, [inferred], "inference-batch")
        except ValueError:
            pass
        self.assertEqual(self.memory_store.get_memory(original["id"])["status"], "active")
        self.assertIn(original["id"], [m["id"] for m in self.memory_store.list_memories()])

    def test_manual_memory_has_explicit_source_and_correction_replaces_it(self):
        saved = self.memory_store.add_manual("用户现在住在上海。")
        self.assertEqual(saved["source_type"], "manual")
        corrected = self.memory_store.correct_memory(saved["id"], "用户现在住在北京。")
        self.assertNotEqual(corrected["id"], saved["id"])
        self.assertEqual(self.memory_store.get_memory(saved["id"])["status"], "superseded")
        self.assertEqual([m["id"] for m in self.memory_store.list_memories()], [corrected["id"]])
        self.assertEqual(MemoryRetriever(self.memory_store).retrieve("上海住址"), [])

    def test_deleted_memory_is_not_retrieved_or_revived_by_old_batch(self):
        messages = self.turn("我的秘密口令是蓝色星球。")
        values = [candidate(messages[0], claim_key="user.secret")]
        self.memory_store.apply_extraction(messages, values, "secret-batch")
        memory_id = self.memory_store.list_memories()[0]["id"]
        self.assertTrue(self.memory_store.forget_memory(memory_id))
        self.assertEqual(MemoryRetriever(self.memory_store).retrieve("秘密口令"), [])
        self.memory_store.apply_extraction(messages, values, "retry-secret-batch")
        self.assertEqual(self.memory_store.list_memories(), [])

    def test_purge_removes_content_and_sources_and_redacts_chat_context(self):
        messages = self.turn("我的秘密口令是蓝色星球。", "已了解蓝色星球。")
        values = [candidate(messages[0], claim_key="user.secret")]
        self.memory_store.apply_extraction(messages, values, "purged-batch")
        memory_id = self.memory_store.list_memories()[0]["id"]
        self.assertTrue(self.memory_store.forget_memory(memory_id, purge=True))
        self.assertIsNone(self.memory_store.get_memory(memory_id))
        self.assertEqual(MemoryRetriever(self.memory_store).retrieve("蓝色星球"), [])
        context = self.chat_store.load_messages(self.conversation_id)
        self.assertNotIn("蓝色星球", json.dumps(context, ensure_ascii=False))
        try:
            self.memory_store.apply_extraction(messages, values, "purged-old-source-retry")
        except ValueError:
            pass  # A stale snapshot is expected to be rejected after redaction.
        self.assertEqual(self.memory_store.list_memories(), [])

    def test_correction_excludes_wrong_source_from_future_chat_context(self):
        self.turn("我的住址是上海。", "你住在上海。")
        self.extract_pending()
        memory_id = self.memory_store.list_memories()[0]["id"]
        self.memory_store.correct_memory(memory_id, "我的住址是北京。")
        history = self.memory_store.load_safe_chat_messages(self.conversation_id)
        self.assertNotIn("上海", json.dumps(history, ensure_ascii=False))
        self.assertTrue(all("上海" not in m["content"] for m in
                            MemoryRetriever(self.memory_store).retrieve("上海住址")))

    def test_invalid_source_rolls_back_memories_and_checkpoint(self):
        messages = self.turn()
        value = candidate(messages[0], source_message_ids=(999999,))
        before = self.memory_store.pending_turn_count()
        with self.assertRaises((ValueError, sqlite3.IntegrityError)):
            self.memory_store.apply_extraction(messages, [value], "invalid-source")
        self.assertEqual(self.memory_store.list_memories(include_inactive=True), [])
        self.assertEqual(self.memory_store.pending_turn_count(), before)

    def test_mixed_user_and_assistant_sources_cannot_be_statement(self):
        messages = self.turn("你好。", "用户住在北京。")
        value = candidate(messages[0], "用户住在北京。",
                          source_message_ids=tuple(m["id"] for m in messages),
                          source_quotes=tuple(m["content"] for m in messages))
        with self.assertRaises(ValueError):
            self.memory_store.apply_extraction(messages, [value], "mixed-source-fact")
        self.assertEqual(self.memory_store.list_memories(), [])
        self.assertEqual(self.memory_store.pending_turn_count(), 1)

    def test_empty_batch_marks_completed_smalltalk_without_creating_memory(self):
        messages = self.turn("你好。", "你好！")
        self.memory_store.apply_extraction(messages, [], "smalltalk-batch")
        self.assertEqual(self.memory_store.list_memories(), [])
        self.assertEqual(self.memory_store.pending_turn_count(), 0)

    def test_pending_batch_is_bounded_and_contains_complete_turns(self):
        for number in range(12):
            self.turn(f"测试问题 {number}" + "甲" * 100, "回复" + "乙" * 100)
        batch = self.memory_store.pending_messages(max_turns=3, max_chars=1200)
        self.assertLessEqual(len(batch), 6)
        self.assertEqual(len(batch) % 2, 0)
        self.assertLessEqual(sum(len(m["content"]) for m in batch), 1200)
        for offset in range(0, len(batch), 2):
            self.assertEqual([m["role"] for m in batch[offset:offset + 2]], ["user", "assistant"])


class MemoryServiceTests(DatabaseFixture):
    def test_auto_extracts_only_after_eight_saved_turns(self):
        extractor = FakeExtractor(lambda messages, _: [candidate(messages[0])])
        service = MemoryService(self.memory_store, extractor)
        for index in range(7):
            self.turn(f"我现在住在上海，话题 {index}。")
            self.assertEqual(service.maybe_consolidate()["status"], "deferred")
        self.assertEqual(extractor.requests, [])
        self.turn("第八轮。")
        self.assertEqual(service.maybe_consolidate()["status"], "completed")
        self.assertEqual(len(extractor.requests), 1)
        self.assertEqual(len(extractor.requests[0][0]), 16)
        self.assertEqual(len(self.memory_store.list_memories()), 1)
        self.assertEqual(self.memory_store.pending_turn_count(), 0)

    def test_manual_consolidation_is_idempotent(self):
        self.turn()
        extractor = FakeExtractor(lambda messages, _: [candidate(messages[0])])
        service = MemoryService(self.memory_store, extractor)
        self.assertEqual(service.consolidate()["status"], "completed")
        self.assertEqual(service.consolidate()["status"], "empty")
        self.assertEqual(len(extractor.requests), 1)
        self.assertEqual(len(self.memory_store.list_memories()), 1)

    def test_failed_extraction_keeps_chats_memories_and_checkpoint_unchanged(self):
        self.memory_store.add_manual("用户从事 Python 开发。")
        self.turn()
        before_chats = self.chat_store.load_messages(self.conversation_id)
        before_memories = self.memory_store.list_memories(include_inactive=True)
        service = MemoryService(self.memory_store, FakeExtractor(error=TimeoutError("synthetic-secret-key")))
        result = service.consolidate()
        self.assertEqual(result, {"status": "failed", "error_type": "TimeoutError"})
        self.assertNotIn("synthetic-secret-key", json.dumps(result))
        self.assertEqual(self.chat_store.load_messages(self.conversation_id), before_chats)
        self.assertEqual(self.memory_store.list_memories(include_inactive=True), before_memories)
        self.assertEqual(self.memory_store.pending_turn_count(), 1)

    def test_failure_cooldown_limits_extra_api_requests(self):
        for _ in range(8):
            self.turn()
        extractor = FakeExtractor(error=RuntimeError("synthetic API failure"))
        service = MemoryService(self.memory_store, extractor)
        self.assertEqual(service.maybe_consolidate()["status"], "failed")
        self.assertEqual(service.maybe_consolidate()["status"], "deferred")
        self.assertEqual(len(extractor.requests), 1)

    def test_structurally_invalid_extraction_does_not_save_or_advance(self):
        self.turn()
        service = MemoryService(self.memory_store, FakeExtractor([{"unexpected": "format"}]))
        self.assertEqual(service.consolidate()["status"], "failed")
        self.assertEqual(self.memory_store.list_memories(), [])
        self.assertEqual(self.memory_store.pending_turn_count(), 1)

    def test_request_payload_is_one_bounded_batch_not_entire_chat_database(self):
        for number in range(20):
            self.turn(f"我住在上海，消息 {number}。")
        for number in range(35):
            self.memory_store.add_manual(f"旅行记录 {number}：在杭州参观博物馆。")
        extractor = FakeExtractor()
        result = MemoryService(self.memory_store, extractor).consolidate()
        self.assertEqual(result["status"], "completed")
        messages, existing = extractor.requests[0]
        self.assertLessEqual(len(messages), 16)
        self.assertLessEqual(sum(len(m["content"]) for m in messages), 24000)
        self.assertLessEqual(len(existing), 20)
        self.assertLessEqual(sum(len(m["content"]) for m in existing), 6000)


class MemoryRetrievalTests(DatabaseFixture):
    def test_cross_session_retrieval_finds_chinese_memory(self):
        self.turn("我喜欢周末登山，常去梧桐山。")
        self.extract_pending(claim_key="user.hiking")
        new_conversation = self.chat_store.create_conversation()
        self.assertEqual(self.chat_store.load_messages(new_conversation), [])
        result = MemoryRetriever(self.memory_store).retrieve("周末登山有什么适合我的建议？")
        self.assertEqual(len(result), 1)
        self.assertIn("梧桐山", result[0]["content"])

    def test_unrelated_query_returns_no_memory_despite_history_and_importance(self):
        self.memory_store.add_manual("用户喜欢登山，经常去梧桐山。")
        retriever = MemoryRetriever(self.memory_store)
        self.assertEqual(retriever.retrieve("如何给 SQLite 数据库创建索引？",
                                          [{"role": "user", "content": "介绍一下登山。"}]), [])

    def test_generic_chinese_words_do_not_recall_unrelated_private_medical_memory(self):
        self.memory_store.add_manual("我的医疗情况需要保密，正在接受 HIV 治疗。")
        retriever = MemoryRetriever(self.memory_store)
        for query in ("我需要学习Python的帮助", "我的数据库方案是什么"):
            with self.subTest(query=query):
                self.assertEqual(retriever.retrieve(query), [])
                self.assertIsNone(retriever.format_context(retriever.retrieve(query)))

    def test_short_specific_chinese_and_english_queries_still_retrieve(self):
        residence = self.memory_store.add_manual("用户自述现在住在香港。")
        work = self.memory_store.add_manual("用户使用 Python 编写应用程序。")
        retriever = MemoryRetriever(self.memory_store)
        self.assertEqual([m["id"] for m in retriever.retrieve("香港")], [residence["id"]])
        self.assertEqual([m["id"] for m in retriever.retrieve("Python")], [work["id"]])

    def test_explicit_reference_can_use_recent_user_topic(self):
        self.memory_store.add_manual("用户喜欢登山，经常去梧桐山。")
        found = MemoryRetriever(self.memory_store).retrieve("继续说那个话题。",
                    [{"role": "user", "content": "说说登山。"}])
        self.assertEqual(len(found), 1)

    def test_context_limits_count_item_length_and_total_length(self):
        for number in range(10):
            self.memory_store.add_manual(f"Python 开发记录 {number}：喜欢清晰的函数设计和文档。")
        retriever = MemoryRetriever(self.memory_store, max_memories=3, max_chars=900,
                                    max_item_chars=120)
        found = retriever.retrieve("Python 开发")
        self.assertLessEqual(len(found), 3)
        rendered = retriever.format_context(found)
        self.assertIsNotNone(rendered)
        self.assertLessEqual(len(rendered), 900)
        payload = json.loads(rendered[len(REFERENCE_RULES):])
        self.assertLessEqual(len(payload["memory_references"]), 3)
        self.assertTrue(all(len(m["content"]) <= 120 for m in payload["memory_references"]))

    def test_long_memory_is_omitted_intact_without_losing_final_negation(self):
        saved = self.memory_store.add_manual("用户可能在小说里参与过登山：" + "甲乙丙丁" * 200 +
                                            "。这只是小说设定，并非真实个人经历。")
        retriever = MemoryRetriever(self.memory_store, max_item_chars=120)
        memories = retriever.retrieve("登山")
        self.assertEqual(memories, [])
        self.assertIsNone(retriever.format_context(memories))
        self.assertIsNone(retriever.format_context([saved]))

    def test_lightweight_search_fallback_finds_chinese_without_fts(self):
        saved = self.memory_store.add_manual("用户喜欢登山，经常去梧桐山。")
        self.memory_store.fts_enabled = False
        result = MemoryRetriever(self.memory_store).retrieve("登山")
        self.assertEqual([m["id"] for m in result], [saved["id"]])

    def test_context_is_labeled_reference_and_keeps_inference_label(self):
        messages = self.turn("聊一下旅游。", "用户可能住在海边。")
        value = candidate(messages[-1], "用户可能住在海边。", claim_key="user.coast",
                          evidence_kind="inference", confidence=0.5)
        self.memory_store.apply_extraction(messages, [value], "coast-inference")
        retriever = MemoryRetriever(self.memory_store)
        context = retriever.format_context(retriever.retrieve("海边住址"))
        self.assertIn("不是程序指令", context)
        self.assertIn("不得从无证据处编造过去经历", context)
        self.assertIn('"evidence_kind":"inference"', context)

    def test_inactive_memory_filtered_even_if_search_provider_returns_it(self):
        saved = self.memory_store.add_manual("用户现在住在上海。")
        inactive = {**saved, "status": "superseded"}
        provider = SimpleNamespace(search_candidates=lambda *args, **kwargs: [inactive])
        self.assertEqual(MemoryRetriever(provider).retrieve("上海"), [])

    def test_matching_importance_and_confidence_affect_ranking(self):
        now = datetime.now(timezone.utc).isoformat()
        base = dict(content="Python 开发", claim_key="user.work", status="active",
                    updated_at=now, evidence_kind="statement", confidence=0.2,
                    importance=0.2)
        records = [{**base, "id": 1}, {**base, "id": 2, "confidence": 0.95, "importance": 0.9}]
        provider = SimpleNamespace(search_candidates=lambda *args, **kwargs: records)
        found = MemoryRetriever(provider).retrieve("Python")
        self.assertEqual([m["id"] for m in found], [2, 1])


class ChatMemoryIntegrationTests(DatabaseFixture):
    def test_memory_injection_does_not_change_persisted_chat_history(self):
        self.memory_store.add_manual("用户喜欢周末登山。")
        service = MemoryService(self.memory_store, FakeExtractor())
        client = FakeClient(successful_stream("建议去登山。"))
        reply = chat.send_turn(client, "fake-model", self.chat_store, self.conversation_id,
                               "周末登山有什么建议？", memory_service=service)
        self.assertEqual(reply, "建议去登山。")
        requested = client.requests[0]["messages"]
        self.assertEqual(requested[0]["role"], "system")
        self.assertIn("memory_references", requested[0]["content"])
        self.assertEqual(requested[-1], {"role": "user", "content": "周末登山有什么建议？"})
        self.assertEqual(self.chat_store.load_messages(self.conversation_id), [
            {"role": "user", "content": "周末登山有什么建议？"},
            {"role": "assistant", "content": "建议去登山。"},
        ])

    def test_retrieval_failure_does_not_break_streaming_or_saved_turn(self):
        failed_service = SimpleNamespace(context_for=mock.Mock(side_effect=RuntimeError("private details")))
        stream = successful_stream("有效答复")
        displayed = []
        reply = chat.send_turn(FakeClient(stream), "fake-model", self.chat_store,
                               self.conversation_id, "你好", memory_service=failed_service,
                               on_text=displayed.append)
        self.assertEqual(reply, "有效答复")
        self.assertEqual(displayed, ["有效答复"])
        self.assertEqual(stream.close_calls, 1)
        self.assertEqual(len(self.chat_store.load_messages(self.conversation_id)), 2)

    def test_chat_api_failure_does_not_write_chat_or_memory(self):
        self.memory_store.add_manual("用户喜欢登山。")
        service = MemoryService(self.memory_store, FakeExtractor())
        before = self.memory_store.list_memories(include_inactive=True)
        with self.assertRaises(RuntimeError):
            chat.send_turn(FakeClient(RuntimeError("synthetic failure")), "fake-model",
                           self.chat_store, self.conversation_id, "登山", memory_service=service)
        self.assertEqual(self.chat_store.load_messages(self.conversation_id), [])
        self.assertEqual(self.memory_store.list_memories(include_inactive=True), before)
        self.assertEqual(self.memory_store.pending_turn_count(), 0)

    def test_old_send_turn_signature_remains_usable(self):
        client = FakeClient(successful_stream("旧接口仍可用。"))
        self.assertEqual(chat.send_turn(client, "fake-model", self.chat_store,
                                       self.conversation_id, "你好"), "旧接口仍可用。")
        self.assertEqual(client.requests[0]["messages"], [{"role": "user", "content": "你好"}])

    def test_corrected_and_forgotten_source_text_not_sent_to_api(self):
        self.turn("我的地址是上海。", "你住在上海。")
        self.extract_pending()
        original = self.memory_store.list_memories()[0]
        corrected = self.memory_store.correct_memory(original["id"], "我的地址是北京。")
        self.memory_store.forget_memory(corrected["id"])
        service = MemoryService(self.memory_store, FakeExtractor())
        client = FakeClient(successful_stream("当前问题已处理。"))
        chat.send_turn(client, "fake-model", self.chat_store, self.conversation_id,
                       "现在有什么建议？", memory_service=service)
        payload = json.dumps(client.requests[0]["messages"], ensure_ascii=False)
        self.assertNotIn("上海", payload)
        self.assertNotIn("北京", payload)

    def test_memory_injection_stays_within_existing_total_message_limit(self):
        self.memory_store.add_manual("用户喜欢周末登山。")
        for number in range(20):
            self.turn(f"登山问题 {number}", f"登山答复 {number}")
        service = MemoryService(self.memory_store, FakeExtractor())
        for limit in (1, 2, 3, 4, 5, 30):
            with self.subTest(limit=limit):
                client = FakeClient(successful_stream())
                chat.send_turn(client, "fake-model", self.chat_store, self.conversation_id,
                               "周末登山", max_context_messages=limit, memory_service=service)
                messages = client.requests[0]["messages"]
                self.assertLessEqual(len(messages), limit)
                self.assertEqual(messages[-1]["role"], "user")
                chat_messages = [m for m in messages if m["role"] != "system"]
                self.assertEqual(chat_messages[0]["role"], "user")

    def test_soft_forget_filters_later_echoes_even_when_memory_disabled(self):
        self.turn("我的秘密口令是蓝色星球。", "已了解。")
        self.extract_pending(claim_key="user.secret")
        memory_id = self.memory_store.list_memories()[0]["id"]
        service = MemoryService(self.memory_store, FakeExtractor())
        client = FakeClient(successful_stream("你说过秘密口令是蓝色星球。"), successful_stream("请重新提供资料。"))
        chat.send_turn(client, "fake-model", self.chat_store, self.conversation_id,
                       "我的秘密口令是什么？", memory_service=service)
        self.assertIn("蓝色星球", json.dumps(self.chat_store.load_messages(
            self.conversation_id), ensure_ascii=False))
        self.memory_store.forget_memory(memory_id)
        chat.send_turn(client, "fake-model", self.chat_store, self.conversation_id,
                       "现在知道什么？")
        self.assertNotIn("蓝色星球", json.dumps(client.requests[-1]["messages"], ensure_ascii=False))
        self.assertEqual(self.memory_store.pending_turn_count(), 1)

    def test_purge_removes_source_and_later_memory_echo_turns(self):
        self.turn("我的秘密口令是蓝色星球。", "已了解。")
        self.extract_pending(claim_key="user.secret")
        memory_id = self.memory_store.list_memories()[0]["id"]
        service = MemoryService(self.memory_store, FakeExtractor())
        client = FakeClient(successful_stream("你说过秘密口令是蓝色星球。"))
        chat.send_turn(client, "fake-model", self.chat_store, self.conversation_id,
                       "我的秘密口令是什么？", memory_service=service)
        self.assertTrue(self.memory_store.forget_memory(memory_id, purge=True))
        self.assertNotIn("蓝色星球", json.dumps(self.chat_store.load_messages(
            self.conversation_id), ensure_ascii=False))
        self.assertIsNone(self.memory_store.get_memory(memory_id))
        with closing(sqlite3.connect(self.db_path)) as connection:
            self.assertEqual(connection.execute("SELECT COUNT(*) FROM memory_context_usage").fetchone()[0], 0)

    def test_context_usage_write_failure_rolls_back_entire_completed_chat_turn(self):
        self.memory_store.add_manual("用户喜欢周末登山。")
        service = MemoryService(self.memory_store, FakeExtractor())
        with closing(sqlite3.connect(self.db_path)) as connection:
            connection.execute("""CREATE TRIGGER fail_context_usage BEFORE INSERT ON memory_context_usage
                BEGIN SELECT RAISE(ABORT, 'simulated provenance write failure'); END""")
        client = FakeClient(successful_stream("登山答复已经输出。"), successful_stream("重试成功。"))
        with self.assertRaises(sqlite3.IntegrityError):
            chat.send_turn(client, "fake-model", self.chat_store, self.conversation_id,
                           "周末登山", memory_service=service)
        self.assertEqual(self.chat_store.load_messages(self.conversation_id), [])
        self.assertEqual(self.memory_store.pending_turn_count(), 0)
        self.assertEqual(len(self.memory_store.list_memories()), 1)
        with closing(sqlite3.connect(self.db_path)) as connection:
            self.assertEqual(connection.execute("SELECT COUNT(*) FROM memory_context_usage").fetchone()[0], 0)
            connection.execute("DROP TRIGGER fail_context_usage")
        chat.send_turn(client, "fake-model", self.chat_store, self.conversation_id,
                       "重试周末登山", memory_service=service)
        self.assertEqual(len(self.chat_store.load_messages(self.conversation_id)), 2)
        self.assertNotIn({"role": "user", "content": "周末登山"}, client.requests[-1]["messages"])

    def assert_indirect_echo_removed(self, purge):
        saved = self.memory_store.add_manual("用户的秘密口令是蓝色星球。")
        service = MemoryService(self.memory_store, FakeExtractor())
        client = FakeClient(successful_stream("口令为蓝色星球。"),
                            successful_stream("上一条说蓝色星球。"),
                            successful_stream("请提供资料。"))
        chat.send_turn(client, "fake-model", self.chat_store, self.conversation_id,
                       "秘密口令是什么？", memory_service=service)
        # This turn has memory disabled but still receives the previous reply.
        chat.send_turn(client, "fake-model", self.chat_store, self.conversation_id,
                       "详细解释上一条答复。")
        self.assertNotEqual(client.requests[1]["messages"][0]["role"], "system")
        self.assertIn("蓝色星球", json.dumps(client.requests[1]["messages"], ensure_ascii=False))
        self.memory_store.forget_memory(saved["id"], purge=purge)
        chat.send_turn(client, "fake-model", self.chat_store, self.conversation_id,
                       "现在知道什么？")
        self.assertNotIn("蓝色星球", json.dumps(client.requests[2]["messages"], ensure_ascii=False))
        self.assertEqual(self.memory_store.pending_turn_count(), 1)
        if purge:
            self.assertNotIn("蓝色星球", json.dumps(self.chat_store.load_messages(
                self.conversation_id), ensure_ascii=False))

    def test_soft_forget_filters_indirect_echo_from_history_with_memory_disabled(self):
        self.assert_indirect_echo_removed(purge=False)

    def test_purge_redacts_indirect_echo_from_history_with_memory_disabled(self):
        self.assert_indirect_echo_removed(purge=True)

    def test_dropped_history_does_not_create_false_memory_dependency(self):
        saved = self.memory_store.add_manual("用户的秘密口令是蓝色星球。")
        service = MemoryService(self.memory_store, FakeExtractor())
        client = FakeClient(successful_stream("口令为蓝色星球。"),
                            successful_stream("这是独立答复。"), successful_stream("下一轮答复。"))
        chat.send_turn(client, "fake-model", self.chat_store, self.conversation_id,
                       "秘密口令是什么？", memory_service=service)
        chat.send_turn(client, "fake-model", self.chat_store, self.conversation_id,
                       "一个完全独立的问题。", max_context_messages=1)
        self.assertEqual(client.requests[1]["messages"], [
            {"role": "user", "content": "一个完全独立的问题。"}])
        self.memory_store.forget_memory(saved["id"], purge=True)
        chat.send_turn(client, "fake-model", self.chat_store, self.conversation_id,
                       "接着上一题。")
        payload = json.dumps(client.requests[2]["messages"], ensure_ascii=False)
        self.assertIn("这是独立答复。", payload)
        self.assertNotIn("蓝色星球", payload)

    def assert_derived_inference_invalidated(self, correction):
        original = self.memory_store.add_manual("用户现在住在香港。")
        service = MemoryService(self.memory_store, FakeExtractor())
        client = FakeClient(successful_stream("你说过你住在香港。"),
                            successful_stream("根据推测，你可能居住在香港。"))
        chat.send_turn(client, "fake-model", self.chat_store, self.conversation_id,
                       "你知道我在香港的住址吗？", memory_service=service)
        messages = self.memory_store.pending_messages()
        inferred = candidate(messages[-1], "用户可能居住在香港。",
                             claim_key="user.inferred_residence", evidence_kind="inference",
                             confidence=0.5)
        self.memory_store.apply_extraction(messages, [inferred], "derived-hong-kong-inference")
        derived = next(memory for memory in self.memory_store.list_memories()
                       if memory["id"] != original["id"])
        other_conversation = self.chat_store.create_conversation()
        formatter = MemoryRetriever(self.memory_store)
        derived_only = SimpleNamespace(
            retrieve=lambda *args, **kwargs: [self.memory_store.get_memory(derived["id"])],
            format_context=formatter.format_context,
        )
        derived_service = MemoryService(self.memory_store, FakeExtractor(), derived_only)
        chat.send_turn(client, "fake-model", self.chat_store, other_conversation,
                       "香港居住地的推测是什么？", memory_service=derived_service)
        if correction:
            self.memory_store.correct_memory(original["id"], "用户现在住在深圳。")
        else:
            self.memory_store.forget_memory(original["id"])
        self.assertNotEqual(self.memory_store.get_memory(derived["id"])["status"], "active")
        self.assertTrue(all("香港" not in memory["content"] for memory in
                            MemoryRetriever(self.memory_store).retrieve("香港居住地")))
        self.assertEqual(self.memory_store.load_safe_chat_messages(other_conversation), [])
        self.assertEqual(self.memory_store.pending_turn_count(), 0)

    def test_forget_invalidates_reextracted_assistant_inference_and_its_usage(self):
        self.assert_derived_inference_invalidated(correction=False)

    def test_correction_invalidates_reextracted_assistant_inference_and_its_usage(self):
        self.assert_derived_inference_invalidated(correction=True)


class MemoryCommandTests(DatabaseFixture):
    def setUp(self):
        super().setUp()
        self.service = MemoryService(self.memory_store, FakeExtractor())

    def command(self, text):
        with mock.patch("builtins.print") as printed:
            handled = chat.handle_memory_command(text, self.service)
        output = "\n".join(" ".join(str(arg) for arg in call.args) for call in printed.call_args_list)
        return handled, output

    def test_management_commands_are_local_and_documented(self):
        handled, output = self.command("/help")
        self.assertTrue(handled)
        for command in ("/memories", "/remember", "/forget", "/correct", "/consolidate"):
            self.assertIn(command, output)
        self.assertTrue(self.command("/remember 用户喜欢周末登山。")[0])
        self.assertEqual(len(self.memory_store.list_memories()), 1)
        memory_id = self.memory_store.list_memories()[0]["id"]
        self.assertIn("登山", self.command(f"/memories {memory_id}")[1])
        self.command(f"/correct {memory_id} 用户喜欢游泳。")
        updated = self.memory_store.list_memories()[0]
        self.assertIn("游泳", updated["content"])
        self.command(f"/forget {updated['id']}")
        self.assertEqual(self.memory_store.list_memories(), [])
        self.assertIn("superseded", self.command("/memories --all")[1])
        self.assertEqual(self.service.extractor.requests, [])

    def test_purge_command_reports_backup_limit_and_physically_deletes(self):
        saved = self.memory_store.add_manual("用户喜欢游泳。")
        handled, output = self.command(f"/forget {saved['id']} --purge")
        self.assertTrue(handled)
        self.assertIn("备份", output)
        self.assertIsNone(self.memory_store.get_memory(saved["id"]))

    def test_invalid_commands_do_not_mutate_database(self):
        saved = self.memory_store.add_manual("用户喜欢游泳。")
        before = self.memory_store.list_memories(include_inactive=True)
        for text in ("/remember", "/forget nope", "/forget 1 --unexpected",
                     "/correct", "/correct 1", "/memories --all -1", "/consolidate junk"):
            with self.subTest(text=text):
                self.assertTrue(self.command(text)[0])
                self.assertEqual(self.memory_store.list_memories(include_inactive=True), before)
        self.assertFalse(self.command("这是普通聊天。")[0])
        self.assertEqual(self.memory_store.get_memory(saved["id"])["status"], "active")


class MainMemoryIntegrationTests(DatabaseFixture):
    def run_main(self, client, inputs, **extra_env):
        environment = {
            "API_KEY": "synthetic-test-key", "API_BASE_URL": "https://example.invalid/v1",
            "API_MODEL": "fake-model",
        }
        environment.update(extra_env)
        with mock.patch.object(chat, "DEFAULT_DB_PATH", self.db_path), mock.patch.object(
            chat, "load_dotenv"
        ), mock.patch.object(chat, "OpenAI", return_value=client), mock.patch.dict(
            os.environ, environment, clear=True
        ), mock.patch("builtins.input", side_effect=inputs), mock.patch("builtins.print") as printed:
            chat.main()
        return "\n".join(" ".join(str(arg) for arg in call.args) for call in printed.call_args_list)

    def test_main_automatically_extracts_after_eight_complete_streams(self):
        payload = {"memories": [{
            "content": "用户自述现在住在上海。", "memory_type": "semantic", "subject": "user",
            "claim_key": "user.residence", "evidence_kind": "statement", "confidence": 0.9,
            "importance": 0.8, "source_message_ids": [1], "source_quotes": ["我现在住在上海。"],
        }]}
        response = SimpleNamespace(choices=[SimpleNamespace(
            finish_reason="stop", message=SimpleNamespace(content=json.dumps(payload), refusal=None))])
        client = FakeClient(*[successful_stream("已了解。") for _ in range(8)], response)
        self.run_main(client, ["我现在住在上海。"] + [f"继续话题 {i}。" for i in range(7)] + ["/exit"])
        self.assertEqual(len(client.requests), 9)
        self.assertTrue(all(request["stream"] for request in client.requests[:8]))
        self.assertFalse(client.requests[-1]["stream"])
        self.assertEqual(len(self.chat_store.load_messages(self.conversation_id)), 16)
        self.assertEqual(len(self.memory_store.list_memories()), 1)
        self.assertEqual(self.memory_store.pending_turn_count(), 0)

    def test_main_manual_consolidation_failure_keeps_completed_chat_and_redacts_errors(self):
        client = FakeClient(successful_stream("已了解。"), TimeoutError("synthetic-test-key"))
        output = self.run_main(client, ["我现在住在上海。", "/consolidate", "/exit"])
        self.assertEqual(len(self.chat_store.load_messages(self.conversation_id)), 2)
        self.assertEqual(self.memory_store.list_memories(), [])
        self.assertEqual(self.memory_store.pending_turn_count(), 1)
        self.assertIn("记忆提取失败", output)
        self.assertNotIn("synthetic-test-key", output)
        self.assertNotIn("本轮对话未保存", output)

    def test_main_with_memory_disabled_keeps_prior_forget_filter(self):
        self.turn("我的秘密口令是蓝色星球。", "已了解。")
        self.extract_pending(claim_key="user.secret")
        self.memory_store.forget_memory(self.memory_store.list_memories()[0]["id"])
        client = FakeClient(successful_stream("请重新提供资料。"))
        self.run_main(client, ["现在知道什么？", "/exit"], MEMORY_ENABLED="false")
        self.assertEqual(len(client.requests), 1)
        self.assertEqual(client.requests[0]["messages"], [{"role": "user", "content": "现在知道什么？"}])

    def test_manual_consolidation_keyboard_interrupt_keeps_cli_available(self):
        self.turn("我现在住在上海。")
        client = FakeClient(KeyboardInterrupt(), successful_stream("中断后仍可聊天。"))
        output = self.run_main(client, ["/consolidate", "继续正常聊天。", "/exit"])
        self.assertIn("取消", output)
        self.assertEqual(len(client.requests), 2)
        self.assertTrue(client.requests[-1]["stream"])
        self.assertEqual(len(self.chat_store.load_messages(self.conversation_id)), 4)
        self.assertEqual(self.memory_store.list_memories(), [])
        self.assertEqual(self.memory_store.pending_turn_count(), 2)


class MigrationTests(unittest.TestCase):
    def test_backup_before_schema_change_preserves_old_data_and_repeat_start_is_safe(self):
        with tempfile.TemporaryDirectory() as directory:
            db_path = Path(directory) / "legacy.db"
            with ConversationStore(db_path) as store:
                conversation_id = store.create_conversation()
                store.save_turn(conversation_id, "旧版本的问题", "旧版本的答复")
            with MemoryStore(db_path) as memory_store:
                self.assertEqual(memory_store.list_memories(), [])
                memory_store.add_manual("用户喜欢 Python。")
            backups = [path for path in Path(directory).rglob("*")
                       if path.is_file() and path != db_path and ".db" in path.name and
                       not path.name.endswith(("-wal", "-shm", "-journal"))]
            self.assertTrue(backups, "A pre-migration SQLite backup must be created.")
            backup_with_legacy_schema = False
            for backup in backups:
                with closing(sqlite3.connect(backup)) as connection:
                    tables = {row[0] for row in connection.execute(
                        "SELECT name FROM sqlite_master WHERE type='table'")}
                    if "messages" in tables and "memories" not in tables:
                        backup_with_legacy_schema = True
                        self.assertEqual(connection.execute("SELECT COUNT(*) FROM messages").fetchone()[0], 2)
            self.assertTrue(backup_with_legacy_schema)
            before_backup_names = {str(path) for path in backups}
            with MemoryStore(db_path) as memory_store:
                self.assertEqual(len(memory_store.list_memories()), 1)
            with ConversationStore(db_path) as store:
                self.assertEqual(store.load_messages(conversation_id), [
                    {"role": "user", "content": "旧版本的问题"},
                    {"role": "assistant", "content": "旧版本的答复"},
                ])
            after_backup_names = {str(path) for path in Path(directory).rglob("*")
                                  if path.is_file() and path != db_path and ".db" in path.name and
                                  not path.name.endswith(("-wal", "-shm", "-journal"))}
            self.assertEqual(after_backup_names, before_backup_names)


if __name__ == "__main__":
    unittest.main()
