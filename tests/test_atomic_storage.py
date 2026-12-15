"""Atomic provenance, conservative reads, withdrawal and version regression."""

from contextlib import closing
import json
from pathlib import Path
import sqlite3
from unittest import mock

from growth_store import GrowthStore, _claim_usable, atomic_source_fingerprint
from reflection_service import ReflectionService
from tests.test_reflection_system import (ReflectionFixture, FakeReflectionEngine,
                                          proposal, reflection_result)
from tests.test_atomic_claims import COMPARE, CONSTRAINTS, CLARIFY


KEY = "agent.behavior.atomic_compare"


class AtomicFakeReflectionEngine(FakeReflectionEngine):
    """Normalized storage fixture; adapter wire protocol is tested separately."""
    required_evidence_mode = "atomic"


class AtomicStorageTests(ReflectionFixture):
    def setUp(self):
        super().setUp()
        self.growth.close()
        self.growth = GrowthStore(self.db_path, evidence_mode="atomic")
        self.addCleanup(self.growth.close)

    def batch(self, count=1, text="比较选项的成本。", act=COMPARE, key=KEY,
              category="behavior", user="Choose an option."):
        for index in range(count):
            self.turn(user=f"{user} Case {index}.", assistant=act)
        messages = self.growth.list_pending_turns()
        payload = reflection_result(proposals=[proposal(messages[1::2], key=key, text=text, category=category)])
        events = []
        result = ReflectionService(self.growth, AtomicFakeReflectionEngine(payload), diagnostics=events.append).reflect()
        self.assertEqual(result["status"], "completed")
        return next(event for event in events if event.get("event") == "proposal_decision")

    def reopen_legacy(self):
        self.growth.close()
        self.growth = GrowthStore(self.db_path)
        self.addCleanup(self.growth.close)

    def test_singletons_accumulate_bilingual_atom_without_rewriting(self):
        self.batch()
        self.assertEqual(self.growth.current_snapshot(), [])
        self.batch(text="Compare alternatives by cost.")
        self.assertEqual(self.growth.current_snapshot()[0]["status"], "hypothesis")
        self.batch(text="对比不同方案的代价。")
        item = self.growth.current_snapshot()[0]
        self.assertEqual(item["status"], "active")
        self.assertEqual(len(item["source_message_ids"]), 3)
        self.assertEqual(item["text"], "对比不同方案的代价。")
        with closing(sqlite3.connect(self.db_path)) as connection:
            self.assertTrue(_claim_usable(connection, item["claim_id"]))
            rows = connection.execute("SELECT admission_reason FROM growth_claims WHERE section='proposals'").fetchall()
            self.assertTrue(all(row[0].startswith("atomic:") for row in rows))

    def test_atomic_mode_rejects_production_before_connection(self):
        production = Path(__file__).resolve().parents[1] / "data" / "agent.db"
        with mock.patch("growth_store.sqlite3.connect") as connect:
            with self.assertRaises(ValueError):
                GrowthStore(production, evidence_mode="atomic")
        connect.assert_not_called()

    def test_policy_is_fixed_and_hardlink_alias_is_checked_before_connection(self):
        with self.assertRaises(AttributeError):
            self.growth.evidence_mode = "legacy"
        # A fresh checkout has no data/agent.db. Model both paths within the fixture.
        root = self.db_path.parent
        (root / "data").mkdir()
        (root / "data" / "agent.db").hardlink_to(self.db_path)
        with mock.patch("growth_store.__file__", str(root / "growth_store.py")), mock.patch("growth_store.sqlite3.connect") as connect:
            with self.assertRaises(ValueError):
                GrowthStore(self.db_path, evidence_mode="atomic")
        connect.assert_not_called()

    def test_schema_unchanged_and_pair_fingerprint_supports_readonly_connection(self):
        tables = [tuple(row) for row in self.growth._connection.execute("SELECT type,name,sql FROM sqlite_master ORDER BY type,name")]
        self.batch(3)
        self.assertEqual(tables, [tuple(row) for row in self.growth._connection.execute("SELECT type,name,sql FROM sqlite_master ORDER BY type,name")])
        with closing(sqlite3.connect(self.db_path.as_uri() + "?mode=ro", uri=True)) as connection:
            fingerprint = atomic_source_fingerprint(connection, 2)
            self.assertTrue(fingerprint.startswith("atomic-turn-v1:"))
            self.assertIsNone(atomic_source_fingerprint(connection, 999))
        stored = self.growth._connection.execute("SELECT message_hash FROM growth_sources WHERE message_id=2").fetchone()[0]
        self.assertEqual(stored, fingerprint)

    def test_cost_constraints_categories_and_observations_do_not_merge(self):
        self.batch(2)
        self.batch(text="比较方案的适用条件。", act=CONSTRAINTS)
        self.batch(category="judgment")
        self.batch(text="本轮比较选项的成本。")
        self.assertEqual(self.growth.current_snapshot()[0]["status"], "hypothesis")
        self.assertEqual(len(self.growth.current_snapshot()[0]["source_message_ids"]), 2)

    def test_observation_can_remain_hypothesis_but_never_select_guidance(self):
        self.batch(3, text="本轮比较选项的成本。")
        item = self.growth.current_snapshot()[0]
        self.assertEqual(item["status"], "hypothesis")
        self.assertEqual(item["effective_status"], "hypothesis")
        self.assertEqual(self.growth.context_claims(), [])

    def test_unknown_composite_remains_auditable_and_cannot_create_state(self):
        self.batch(3, text="比较选项并保证最优结果。")
        self.assertEqual(self.growth.current_snapshot(), [])
        item = self.growth.get_reflection(1)["proposals"][0]
        self.assertEqual(item["text"], "比较选项并保证最优结果。")
        self.assertFalse(item["admitted"])

    def test_unknown_counter_cannot_create_state_but_blocks_existing_guidance(self):
        self.turn(user="Provide a suitable choice.", assistant=CLARIFY)
        messages = self.growth.list_pending_turns()
        item = proposal((), key=KEY, text="比较选项的成本。", operation="counter", counterevidence=messages[1::2])
        service = ReflectionService(self.growth, AtomicFakeReflectionEngine(reflection_result(proposals=[item])))
        self.assertEqual(service.reflect()["status"], "failed")
        self.assertEqual(self.growth.current_snapshot(), [])
        self.assertEqual(ReflectionService(self.growth, AtomicFakeReflectionEngine()).reflect()["status"], "completed")
        # The rejected new-key batch cannot create a state or consume its source.
        key = KEY + ".existing"
        self.batch(3, key=key)
        active = next(row for row in self.growth.current_snapshot() if row["key"] == key)
        self.turn(user="Clarify this new task.", assistant=CLARIFY)
        messages = self.growth.list_pending_turns()
        item = proposal((), key=key, text="比较选项的成本。", operation="counter", counterevidence=messages[1::2])
        service = ReflectionService(self.growth, AtomicFakeReflectionEngine(reflection_result(proposals=[item])))
        self.assertEqual(service.reflect()["self_updates"], 0)
        with closing(sqlite3.connect(self.db_path)) as connection:
            self.assertFalse(_claim_usable(connection, active["claim_id"]))
        current = next(row for row in self.growth.current_snapshot() if row["key"] == key)
        self.assertEqual(current["status"], "uncertain")

    def test_invalidated_source_cannot_resurrect_by_restoring_text_or_rollback(self):
        self.batch(3)
        active = self.growth.current_snapshot()[0]
        mid = active["source_message_ids"][0]
        with self.growth._connection:
            self.growth._connection.execute("UPDATE messages SET content='Corrected account of the task' WHERE id=?", (mid - 1,))
        self.assertNotEqual(self.growth.current_snapshot()[0]["status"], "active")
        with self.growth._connection:
            self.growth._connection.execute("UPDATE messages SET content='Choose an option. Case 0.' WHERE id=?", (mid - 1,))
        self.growth.rollback(active["version_id"])
        self.assertNotEqual(self.growth.current_snapshot()[0]["status"], "active")
        self.assertEqual(self.growth.context_claims(), [])

    def test_legacy_read_and_rollback_do_not_relax_atomic_policy(self):
        self.batch(3)
        item = self.growth.current_snapshot()[0]
        version = item["version_id"]
        self.reopen_legacy()
        self.assertEqual(self.growth.current_snapshot()[0]["status"], "active")
        with self.growth._connection:
            self.growth._connection.execute("UPDATE messages SET content='What is your budget?' WHERE id=?", (item["source_message_ids"][0],))
        self.assertNotEqual(self.growth.current_snapshot()[0]["status"], "active")
        self.growth.rollback(version)
        self.assertNotEqual(self.growth.current_snapshot()[0]["status"], "active")
        self.assertEqual(self.growth.context_claims(), [])

    def test_atomic_does_not_borrow_old_policy_support_or_reinterpret_old_state(self):
        self.reopen_legacy()
        for index in range(3):
            self.turn(user=f"Choose old task {index}.", assistant="Compare alternatives: " + COMPARE)
        messages = self.growth.list_pending_turns()
        payload = reflection_result(proposals=[proposal(messages[1::2], key=KEY, text="比较选项的成本。")])
        self.assertEqual(ReflectionService(self.growth, FakeReflectionEngine(payload)).reflect()["status"], "completed")
        self.assertEqual(self.growth.current_snapshot()[0]["status"], "active")
        old_claim = self.growth.current_snapshot()[0]["claim_id"]
        self.growth.close()
        self.growth = GrowthStore(self.db_path, evidence_mode="atomic")
        self.addCleanup(self.growth.close)
        self.assertEqual(self.growth.current_snapshot()[0]["claim_id"], old_claim)
        trace = self.batch()
        self.assertEqual(trace["valid_support_turn_count"], 1)
        self.assertEqual(self.growth.current_snapshot()[0]["claim_id"], old_claim)
        self.batch()
        item = self.growth.current_snapshot()[0]
        self.assertEqual(item["status"], "hypothesis")
        self.assertEqual(len(item["source_message_ids"]), 2)

    def test_user_content_change_and_position_change_invalidate_whole_turn(self):
        for change in ("content", "position"):
            with self.subTest(change=change):
                key = KEY + "." + change
                self.batch(3, key=key)
                item = next(x for x in self.growth.current_snapshot() if x["key"] == key)
                mid = item["source_message_ids"][0]
                with self.growth._connection:
                    if change == "content":
                        self.growth._connection.execute("UPDATE messages SET content='Corrected task with new requirements' WHERE id=?", (mid - 1,))
                    else:
                        # Preserve pair adjacency while changing its version.
                        self.growth._connection.execute("UPDATE messages SET position=position+100 WHERE id IN (?,?)", (mid - 1, mid))
                with closing(sqlite3.connect(self.db_path)) as connection:
                    self.assertFalse(_claim_usable(connection, item["claim_id"]))
                current = next(x for x in self.growth.current_snapshot() if x["key"] == key)
                self.assertNotEqual(current["status"], "active")

    def test_user_half_deletion_and_growth_contamination_withdraw_support(self):
        self.batch(3)
        item = self.growth.current_snapshot()[0]
        with self.growth._connection:
            self.growth._connection.execute("INSERT INTO growth_context_usage VALUES(?,?,?)", (item["claim_id"], item["source_message_ids"][0], "synthetic"))
        self.assertNotEqual(self.growth.current_snapshot()[0]["status"], "active")
        key = KEY + ".delete"
        self.batch(3, key=key)
        item = next(x for x in self.growth.current_snapshot() if x["key"] == key)
        with self.growth._connection:
            self.growth._connection.execute("UPDATE messages SET content='[消息已彻底删除]' WHERE id=?", (item["source_message_ids"][0] - 1,))
        self.assertNotEqual(next(x for x in self.growth.current_snapshot() if x["key"] == key)["status"], "active")

    def test_same_key_method_conflict_survives_rollback_and_legacy_read(self):
        self.batch(3)
        version = self.growth.current_snapshot()[0]["version_id"]
        self.batch(2, text="请求补充信息。", act=CLARIFY)
        self.assertEqual(self.growth.current_snapshot()[0]["status"], "uncertain")
        self.reopen_legacy()
        self.growth.rollback(version)
        self.assertEqual(self.growth.current_snapshot()[0]["status"], "uncertain")
        self.assertEqual(self.growth.context_claims(), [])

    def test_correction_cutoff_old_pending_messages_do_not_become_new_support(self):
        self.batch(3)
        self.turn(user="Old unprocessed case", assistant=COMPARE)
        self.growth.correct_self(KEY, "Needs reassessment.")
        self.batch()
        self.assertEqual(self.growth.current_snapshot()[0]["status"], "uncertain")
        self.batch(2)
        item = self.growth.current_snapshot()[0]
        self.assertEqual(item["status"], "active")
        self.assertEqual(len(item["source_message_ids"]), 3)
        self.assertTrue(all(row["created_at"] > item["evidence_cutoff"] for row in item["evidence"]))

    def test_historical_status_preserved_but_effective_status_is_revalidated(self):
        self.batch(3)
        item = self.growth.current_snapshot()[0]
        version = item["version_id"]
        with self.growth._connection:
            self.growth._connection.execute("UPDATE messages SET content='Revised user task' WHERE id=?", (item["source_message_ids"][0] - 1,))
        historical = self.growth.get_version(version)["items"][0]
        self.assertEqual(historical["status"], "active")
        self.assertNotEqual(historical["effective_status"], "active")

    def test_snapshot_position_change_during_reflection_rejects_whole_batch(self):
        self.turn(user="Choose an option", assistant=COMPARE)
        messages = self.growth.list_pending_turns()
        payload = reflection_result(proposals=[proposal(messages[1::2], key=KEY, text="比较选项的成本。")])
        with self.growth._connection:
            self.growth._connection.execute("UPDATE messages SET position=position+100")
        with self.assertRaises(ValueError):
            self.growth.apply_reflection(messages, payload, "synthetic", "stale-position")
        self.assertEqual(self.growth._connection.execute("SELECT COUNT(*) FROM growth_reflections").fetchone()[0], 0)
        self.assertEqual(self.growth._connection.execute("SELECT COUNT(*) FROM growth_processed_messages").fetchone()[0], 0)
