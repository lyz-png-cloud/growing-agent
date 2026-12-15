"""Read-only atomic state derivation on synthetic closed databases."""
from contextlib import closing
import json
import os
import sqlite3
import unittest

from conversation_store import ConversationStore
from growth_store import GrowthStore
from memory_store import MemoryStore
from tests import test_readonly_diagnostics as readonly_tests
from tests.test_reflection_system import proposal, reflection_result


@unittest.skipUnless(os.name == "nt", "Strict Windows read-only guard required")
class AtomicDiagnosticTests(unittest.TestCase):
    setUp = readonly_tests.ReadonlyDiagnosticsTests.setUp
    read_unchanged = readonly_tests.ReadonlyDiagnosticsTests.read_unchanged
    def seed_atomic(self, count=3):
        with ConversationStore(self.db) as chat, MemoryStore(self.db), GrowthStore(self.db, evidence_mode="atomic") as growth:
            cid = chat.create_conversation()
            for i in range(count):
                chat.save_turn(cid, f"合成任务 {i}：预算和停机时间尚未提供。",
                               "请补充以下参数：\n1. **预算**：预算是多少？\n2. 停机时间：能停机多久？")
            messages = growth.list_pending_turns(max_turns=100)
            item = proposal(messages[1::2], text="我通过结构化清单请求缺失参数。", key="agent.atomic.clarify")
            growth.apply_reflection(messages, reflection_result(proposals=[item]), "fake", "atomic")
            return messages

    def test_atomic_readonly_agrees_with_store_and_preserves_privacy(self):
        self.seed_atomic()
        result = self.read_unchanged()
        state = result["derived"]["self_states"][0]
        self.assertEqual(state["evidence_mode"], "atomic")
        self.assertEqual(state["effective_status"], "active")
        self.assertEqual(state["valid_support_turn_count"], 3)
        self.assertEqual(state["atomic_claim_status"], "supported")
        self.assertEqual(result["derived"]["effective_active_count"], 1)
        self.assertNotIn("预算", json.dumps(result, ensure_ascii=False))

    def test_user_version_change_invalidates_pair_without_writing(self):
        messages = self.seed_atomic()
        with closing(sqlite3.connect(self.db)) as conn, conn:
            conn.execute("UPDATE messages SET content='预算已提供。' WHERE id=?", (messages[0]["id"],))
        result = self.read_unchanged()
        self.assertEqual(result["raw"]["self_status_counts"], {"active": 1})
        self.assertEqual(result["derived"]["effective_active_count"], 0)
        self.assertIn("source_snapshot_mismatch", result["derived"]["claims"][0]["evidence_reason_codes"])

    def test_invalidated_sources_are_not_readmitted_by_diagnostic(self):
        self.seed_atomic()
        with closing(sqlite3.connect(self.db)) as conn, conn:
            conn.execute("UPDATE growth_sources SET valid=0")
        result = self.read_unchanged()
        self.assertEqual(result["derived"]["effective_active_count"], 0)
        self.assertEqual(result["derived"]["self_states"][0]["valid_support_turn_count"], 0)

    def test_only_two_turns_are_hypothesis(self):
        self.seed_atomic(2)
        result = self.read_unchanged()
        state = result["derived"]["self_states"][0]
        self.assertEqual(state["effective_status"], "hypothesis")
        self.assertEqual(state["valid_support_turn_count"], 2)
