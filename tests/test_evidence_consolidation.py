"""Structured grouping, provenance, withdrawal and delivered-context regression."""

import json
import sqlite3
from contextlib import closing
from pathlib import Path
from unittest import mock

import chat
from growth_store import GrowthStore, _claim_usable
from growth_diagnostics import inspect_database
from reflection_service import ReflectionService
from tests.test_reflection_system import ReflectionFixture, FakeReflectionEngine, proposal, reflection_result
from tests.test_chat import FakeClient, successful_stream


KEY = "agent.behavior.compare"
ACT = "Option A costs 20 and lasts 8 hours; option B costs 30 and lasts 12 hours."
TEXTS = ("比较不同选项。", "Weigh options before recommending a choice.", "对比不同方案。")


class ConsolidationTests(ReflectionFixture):
    def set_mode(self, mode):
        self.growth.close()
        self.growth = GrowthStore(self.db_path, evidence_mode=mode)
        self.addCleanup(self.growth.close)

    def batch(self, count, text=TEXTS[0], act=ACT, key=KEY, category="behavior", user="Choose a travel plan."):
        for index in range(count):
            self.turn(user=f"{user} Scenario {index}.", assistant=act)
        messages = self.growth.list_pending_turns()
        payload = reflection_result(proposals=[proposal(messages[1::2], key=key, text=text, category=category)])
        events = []
        result = ReflectionService(self.growth, FakeReflectionEngine(payload), diagnostics=events.append).reflect()
        self.assertEqual(result["status"], "completed")
        return next(event for event in events if event.get("event") == "proposal_decision")

    def test_shadow_records_rewrite_delta_without_changing_state(self):
        self.set_mode("shadow")
        self.batch(2)
        event = self.batch(1, TEXTS[1])
        self.assertEqual(event["current_status"], "hypothesis")
        self.assertTrue(event["shadow_differs"])
        self.assertEqual(event["shadow_decision"]["status"], "active")
        self.assertEqual(event["shadow_valid_support_turn_count"], 3)
        self.assertEqual(self.growth.current_snapshot()[0]["status"], "hypothesis")
        self.assertEqual(self.growth.context_claims(), [])

    def test_shadow_failure_does_not_change_legacy_admission(self):
        self.set_mode("shadow")
        with mock.patch("behavior_identity.evaluate_structured_proposal", side_effect=RuntimeError("synthetic")):
            event = self.batch(3, act="比较 A 与 B 的优点和代价。")
        self.assertEqual(event["shadow_status"], "unavailable")
        self.assertEqual(self.growth.current_snapshot()[0]["status"], "active")

    def test_three_distinct_singletons_accumulate_verified_method(self):
        self.set_mode("structured")
        first = self.batch(1, TEXTS[0])
        self.assertEqual(first["valid_support_turn_count"], 1)
        self.assertEqual(self.growth.current_snapshot(), [])
        self.batch(1, TEXTS[1])
        hypothesis = self.growth.current_snapshot()[0]
        self.assertEqual(hypothesis["status"], "hypothesis")
        event = self.batch(1, TEXTS[2])
        state = self.growth.current_snapshot()[0]
        self.assertEqual(state["status"], "active")
        self.assertEqual(len(state["source_message_ids"]), 3)
        self.assertEqual(len(event["merged_behavior_claim_ids"]), 3)
        self.assertEqual(len(event["exact_text_claim_ids"]), 1)
        with closing(sqlite3.connect(self.db_path)) as connection:
            self.assertTrue(_claim_usable(connection, state["claim_id"]))
            ids = json.loads(connection.execute("SELECT evidence_claim_ids FROM self_model_version_items ORDER BY version_id DESC LIMIT 1").fetchone()[0])
            self.assertEqual(len(ids), 3)

    def test_two_supports_never_active(self):
        self.set_mode("structured")
        self.batch(2)
        self.assertEqual(self.growth.current_snapshot()[0]["status"], "hypothesis")
        self.assertEqual(self.growth.context_claims(), [])

    def test_different_categories_and_keys_not_merged(self):
        self.set_mode("structured")
        self.batch(2)
        self.batch(1, TEXTS[1], category="judgment")
        self.batch(1, TEXTS[2], key="agent.behavior.other")
        state = self.growth.current_snapshot()
        self.assertEqual(len(state), 1)
        self.assertEqual(state[0]["status"], "hypothesis")
        self.assertEqual(len(state[0]["source_message_ids"]), 2)

    def test_same_key_new_method_conflicts_and_rollback_cannot_hide_it(self):
        self.set_mode("structured")
        self.batch(3)
        active_version = self.growth.list_versions()[0]["id"]
        self.batch(2, text="先澄清需求。", act="What is your budget and deadline?")
        self.assertEqual(self.growth.current_snapshot()[0]["status"], "uncertain")
        self.growth.rollback(active_version)
        self.assertEqual(self.growth.current_snapshot()[0]["status"], "uncertain")
        self.assertEqual(self.growth.context_claims(), [])

    def test_one_support_with_wrong_method_not_added(self):
        self.set_mode("structured")
        self.batch(2)
        self.batch(1, TEXTS[1], act="What is your budget?")
        self.assertEqual(self.growth.current_snapshot()[0]["status"], "hypothesis")
        self.assertEqual(len(self.growth.current_snapshot()[0]["source_message_ids"]), 2)

    def test_invalidation_withdraws_support_and_historical_rollback(self):
        self.set_mode("structured")
        self.batch(2)
        self.batch(1, TEXTS[1])
        state = self.growth.current_snapshot()[0]
        version = state["version_id"]
        with self.growth._connection:
            self.growth._connection.execute("UPDATE messages SET content='corrected synthetic response' WHERE id=?", (state["source_message_ids"][0],))
        self.assertNotEqual(self.growth.current_snapshot()[0]["status"], "active")
        self.growth.rollback(version)
        self.assertNotEqual(self.growth.current_snapshot()[0]["status"], "active")
        self.assertEqual(self.growth.context_claims(), [])

    def test_growth_contamination_withdraws_independence(self):
        self.set_mode("structured")
        self.batch(2)
        first = self.growth.current_snapshot()[0]
        self.turn(assistant=ACT)
        messages = self.growth.list_pending_turns()
        with self.growth._connection:
            self.growth._connection.execute("INSERT INTO growth_context_usage VALUES(?,?,?)", (first["claim_id"], messages[1]["id"], "synthetic"))
        events = []
        ReflectionService(self.growth, FakeReflectionEngine(reflection_result(proposals=[proposal(
            messages[1::2], key=KEY, text=TEXTS[1], category="behavior")])), diagnostics=events.append).reflect()
        self.assertEqual(self.growth.current_snapshot()[0]["status"], "hypothesis")

    def test_cropped_negation_and_repeated_translation_do_not_activate(self):
        self.set_mode("structured")
        for i in range(3):
            self.turn("Translate this sentence: " + ACT, ACT)
        messages = self.growth.list_pending_turns()
        self.process(reflection_result(proposals=[proposal(messages[1::2], key=KEY, text=TEXTS[0])]))
        self.assertEqual(self.growth.context_claims(), [])
        self.assertEqual(self.growth.current_snapshot(), [])

    def test_reopening_legacy_conservatively_downgrades_structured_active(self):
        self.set_mode("structured")
        self.batch(2)
        self.batch(1, TEXTS[1])
        self.assertEqual(self.growth.current_snapshot()[0]["status"], "active")
        self.set_mode("legacy")
        self.assertEqual(self.growth.context_claims(), [])
        self.assertNotEqual(self.growth.current_snapshot()[0]["status"], "active")

    def test_new_session_actual_prompt_and_usage_are_recorded(self):
        self.set_mode("structured")
        self.batch(2)
        self.batch(1, TEXTS[1])
        service = ReflectionService(self.growth, FakeReflectionEngine(), behavior_enabled=True)
        new_id = self.chat_store.create_conversation()
        client = FakeClient(successful_stream())
        with mock.patch("builtins.print"):
            chat.send_turn(client, "synthetic", self.chat_store, new_id, "Choose between two routes.",
                           reflection_service=service)
        self.assertIn("growth_references", client.requests[0]["messages"][0]["content"])
        self.assertIn("比较它们", client.requests[0]["messages"][0]["content"])
        self.assertGreater(self.growth._connection.execute("SELECT count(*) FROM growth_context_usage").fetchone()[0], 0)

    def test_readonly_diagnostics_match_structured_support_without_writes(self):
        self.set_mode("structured")
        self.batch(2)
        self.batch(1, TEXTS[1])
        self.growth.close(); self.memory_store.close(); self.chat_store.close()
        before = self.db_path.read_bytes()
        result = inspect_database(self.db_path)
        self.assertEqual(result["derived"]["effective_active_count"], 1)
        self.assertEqual(result["derived"]["self_states"][0]["evidence_mode"], "structured")
        self.assertEqual(self.db_path.read_bytes(), before)

    def test_production_mode_refused_before_connection(self):
        target = Path(__file__).resolve().parents[1] / "data" / "agent.db"
        with mock.patch("growth_store.sqlite3.connect", side_effect=AssertionError("must not open")):
            with self.assertRaises(ValueError):
                GrowthStore(target, evidence_mode="structured")

    def test_structured_observer_failure_and_disabled_observation_match(self):
        self.set_mode("structured")
        self.batch(2)
        self.turn(assistant=ACT)
        messages = self.growth.list_pending_turns()
        payload = reflection_result(proposals=[proposal(messages[1::2], key=KEY, text=TEXTS[1], category="behavior")])
        copied_path = self.db_path.parent / "observer-copy.db"
        with closing(sqlite3.connect(copied_path)) as connection:
            self.growth._connection.backup(connection)
        def broken(event):
            event.clear()
            raise RuntimeError("observer failure")
        with GrowthStore(copied_path, evidence_mode="structured") as copied:
            first = ReflectionService(self.growth, FakeReflectionEngine(payload)).reflect()
            second = ReflectionService(copied, FakeReflectionEngine(payload), diagnostics=broken).reflect()
            self.assertEqual(first, second)
            self.assertEqual(self.growth.current_snapshot()[0]["status"], "active")
            self.assertEqual(copied.current_snapshot()[0]["status"], "active")

    def test_background_worker_keeps_evidence_mode(self):
        self.set_mode("structured")
        self.batch(2)
        self.turn(assistant=ACT)
        messages = self.growth.list_pending_turns()
        payload = reflection_result(proposals=[proposal(messages[1::2], key=KEY, text=TEXTS[1], category="behavior")])
        service = ReflectionService(self.growth, FakeReflectionEngine(payload))
        self.assertEqual(service._background_reflect()["status"], "completed")
        self.assertEqual(self.growth.current_snapshot()[0]["status"], "active")

    def test_invalidation_during_stream_rejects_commit(self):
        self.set_mode("structured")
        self.batch(2)
        self.batch(1, TEXTS[1])
        source_id = self.growth.current_snapshot()[0]["source_message_ids"][0]
        original = successful_stream()
        def changed_stream():
            for chunk in original:
                yield chunk
            with self.growth._connection:
                self.growth._connection.execute("UPDATE messages SET content='changed during stream' WHERE id=?", (source_id,))
        client = FakeClient(changed_stream())
        service = ReflectionService(self.growth, FakeReflectionEngine(), behavior_enabled=True)
        current = self.chat_store.create_conversation()
        with self.assertRaises(ValueError), mock.patch("builtins.print"):
            chat.send_turn(client, "synthetic", self.chat_store, current, "Choose a route.", reflection_service=service)
        self.assertEqual(self.chat_store.load_messages(current), [])
