"""Administrative review on isolated synthetic databases; no API or live data."""
import copy
import sqlite3
from unittest import mock

from reflection_correction import TABLE, apply_reflection_corrections, text_sha256
from reflection_service import ReflectionService
from tests.test_memory_system import candidate
from tests.test_reflection_system import (
    ReflectionFixture, FakeReflectionEngine, claim, reflection_result,
)


class ReflectionCorrectionTests(ReflectionFixture):
    def save_inference(self, text="返回摘要不能证明保存了完整内容。"):
        messages = self.turn(user="工具观察：公开读取成功。", assistant="继续核对来源。")
        self.process(reflection_result(inferences=[claim(messages[0], text)]),
                     "claim-" + str(messages[0]["id"]))
        return self.growth._connection.execute("SELECT MAX(id) FROM growth_claims").fetchone()[0]

    def request(self, claim_id):
        text = self.growth._connection.execute("SELECT text FROM growth_claims WHERE id=?", (claim_id,)).fetchone()[0]
        return dict(claim_id=claim_id, original_text_sha256=text_sha256(text),
                    reason="Original interpretation exceeds observed fields.",
                    correction="Engineering review: the projection does not describe all retained evidence.",
                    evidence_refs=[dict(path="synthetic/receipt.json", sha256="a" * 64)])

    def apply(self, requests, operation_id="synthetic-review"):
        return apply_reflection_corrections(self.growth._connection, requests,
                                            operation_id=operation_id, evidence_mode="legacy")

    def derivative(self, source_claim, *, memory=True):
        messages = self.turn(user="工具观察：返回了目录元数据。", assistant="考虑下一步核对。")
        self.growth.record_context_usage([source_claim], self.conversation_id)
        memory_id = None
        if memory:
            result = self.memory_store.apply_extraction(messages, [candidate(
                messages[0], "目录结果已返回。", claim_key="user.directory." + str(messages[0]["id"]))],
                "memory-" + str(messages[0]["id"]))
            memory_id = result["memory_ids"][0]
        self.process(reflection_result(facts=[claim(messages[0], "用户陈述：" + messages[0]["content"])]),
                     "dependent-" + str(messages[0]["id"]))
        claim_id = self.growth._connection.execute("SELECT MAX(id) FROM growth_claims").fetchone()[0]
        return messages, memory_id, claim_id

    def test_correction_retains_original_text_and_closes_memory_and_claim_uses(self):
        root = self.save_inference()
        messages, memory_id, dependent = self.derivative(root)
        before_messages = self.saved_messages()
        texts = list(self.growth._connection.execute("SELECT id,text FROM growth_claims ORDER BY id"))
        memory_text = self.memory_store.get_memory(memory_id)["content"]
        record = self.apply([self.request(root)])
        self.assertEqual(record["affected_claim_ids"], [root, dependent])
        self.assertEqual(record["suppressed_message_ids"], [m["id"] for m in messages])
        self.assertEqual(self.saved_messages(), before_messages)
        self.assertEqual(list(self.growth._connection.execute("SELECT id,text FROM growth_claims ORDER BY id")), texts)
        current = self.memory_store.get_memory(memory_id)
        self.assertEqual(current["content"], memory_text)
        self.assertEqual(current["status"], "invalidated")
        self.assertEqual(self.memory_store.search_candidates("目录结果"), [])
        self.assertEqual(self.memory_store.load_safe_chat_messages(self.conversation_id), [
            {"role": "user", "content": "工具观察：公开读取成功。"},
            {"role": "assistant", "content": "继续核对来源。"}])
        trace = {}
        service = ReflectionService(self.growth, FakeReflectionEngine(),
            reflection_context_enabled=True, retrieval_policy="topic-v2")
        self.assertIsNone(service.context_for("返回摘要完整内容", trace=trace))
        self.assertNotIn(root, trace["reflection_eligible_ids"])
        self.assertFalse(record["correction_installed_as_agent_memory"])
        self.assertEqual(self.growth.current_snapshot(), [])

    def test_memory_free_intermediate_claim_still_closes_later_use(self):
        root = self.save_inference()
        middle_messages, _, middle = self.derivative(root, memory=False)
        # A literal fact is usable as a data reference even though it is not
        # normally selected for qualitative growth-context injection.
        last_messages, memory_id, last = self.derivative(middle)
        record = self.apply([self.request(root)])
        self.assertEqual(record["affected_claim_ids"], [root, middle, last])
        self.assertEqual(record["suppressed_message_ids"],
                         [m["id"] for m in middle_messages + last_messages])
        self.assertEqual(self.memory_store.get_memory(memory_id)["status"], "invalidated")

    def test_record_repeat_is_idempotent_and_identity_conflict_fails(self):
        root = self.save_inference()
        request = self.request(root)
        record = self.apply([request])
        before = self.growth._connection.total_changes
        self.assertEqual(self.apply([request]), record)
        self.assertEqual(self.growth._connection.total_changes, before)
        changed = copy.deepcopy(request)
        changed["reason"] = "Different review."
        with self.assertRaises(ValueError):
            self.apply([changed])
        self.assertEqual(self.growth._connection.execute(f"SELECT COUNT(*) FROM {TABLE}").fetchone()[0], 1)

    def test_dependent_target_keeps_its_own_later_engineering_review(self):
        root = self.save_inference()
        messages = self.turn(user="工具观察：路径存在。", assistant="继续检查路径。")
        self.growth.record_context_usage([root], self.conversation_id)
        self.process(reflection_result(inferences=[claim(messages[0], "存在字段不证明路径可写。")]), "second")
        second = self.growth._connection.execute("SELECT MAX(id) FROM growth_claims").fetchone()[0]
        request = self.request(second)
        self.apply([self.request(root)])
        self.assertEqual(self.growth._connection.execute("SELECT status FROM growth_claims WHERE id=?", (second,)).fetchone()[0], "invalidated")
        record = self.apply([request], operation_id="second-review")
        self.assertEqual(record["corrections"][0]["claim_id"], second)
        self.assertEqual(self.growth._connection.execute(f"SELECT COUNT(*) FROM {TABLE}").fetchone()[0], 2)

    def test_immutable_review_record_and_failed_transaction_are_preserved(self):
        root = self.save_inference()
        self.apply([self.request(root)])
        for sql in (f"DELETE FROM {TABLE}", f"UPDATE {TABLE} SET request_sha256='wrong'"):
            with self.assertRaises(sqlite3.IntegrityError):
                with self.growth._connection:
                    self.growth._connection.execute(sql)
        other = self.save_inference("另一条尚需核对的解释。")
        _, memory_id, _ = self.derivative(other)
        before = list(self.growth._connection.execute("SELECT id,status FROM growth_claims ORDER BY id"))
        memory_before = self.memory_store.get_memory(memory_id)
        processed_before = list(self.growth._connection.execute("SELECT * FROM memory_processed_messages ORDER BY message_id"))
        with mock.patch("reflection_correction._DependencyGrowth._reconcile_inside", side_effect=RuntimeError("synthetic failure")):
            with self.assertRaises(RuntimeError):
                self.apply([self.request(other)], operation_id="failed-review")
        self.assertEqual(list(self.growth._connection.execute("SELECT id,status FROM growth_claims ORDER BY id")), before)
        self.assertEqual(self.memory_store.get_memory(memory_id), memory_before)
        self.assertEqual(list(self.growth._connection.execute("SELECT * FROM memory_processed_messages ORDER BY message_id")), processed_before)
        self.assertEqual(self.growth._connection.execute(f"SELECT COUNT(*) FROM {TABLE}").fetchone()[0], 1)

    def test_stale_original_or_invalid_batch_fails_before_changes(self):
        root = self.save_inference()
        wrong = self.request(root)
        wrong["original_text_sha256"] = "f" * 64
        with self.assertRaises(ValueError):
            self.apply([wrong])
        self.assertEqual(self.growth._connection.execute("SELECT status FROM growth_claims WHERE id=?", (root,)).fetchone()[0], "valid")
        self.assertIsNone(self.growth._connection.execute("SELECT 1 FROM sqlite_master WHERE name=?", (TABLE,)).fetchone())
        with self.assertRaises(ValueError):
            self.apply([self.request(root), self.request(root)])

    def test_suppressed_turn_cannot_be_reextracted_as_new_independent_memory(self):
        root = self.save_inference()
        messages, memory_id, _ = self.derivative(root)
        self.apply([self.request(root)])
        result = self.memory_store.apply_extraction(messages, [candidate(messages[0], "重述同一个观察。")], "relearning")
        self.assertTrue(result["already_processed"])
        self.assertEqual(result["created"], 0)
        self.assertEqual(self.memory_store.get_memory(memory_id)["status"], "invalidated")
