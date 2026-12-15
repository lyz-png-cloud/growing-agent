"""Closed temporary databases only; no production data, configuration or API."""

from contextlib import closing, redirect_stdout
import hashlib
import io
import json
import os
from pathlib import Path
import sqlite3
import tempfile
import unittest
from unittest import mock

from conversation_store import ConversationStore
from growth_store import GrowthStore
from memory_store import MemoryStore
import growth_diagnostics as diagnostics
from tests.test_reflection_system import proposal, reflection_result


def inventory(directory):
    """Hash every file, including existing migration backups; compare timestamps."""
    result = {}
    for path in sorted(Path(directory).rglob("*")):
        if path.is_file():
            stat = path.stat()
            result[str(path.relative_to(directory))] = (
                stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns,
                hashlib.sha256(path.read_bytes()).hexdigest(),
            )
        else:
            result[str(path.relative_to(directory)) + "/"] = "directory"
    return result


@unittest.skipUnless(os.name == "nt", "Strict Windows write-denial handle required")
class ReadonlyDiagnosticsTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.directory = Path(directory.name)
        self.db = self.directory / "synthetic.db"

    def seed(self, turns=0, text="在证据不足时标注不确定。", assistant="证据不足，结论仍不确定。", unrelated=False):
        with ConversationStore(self.db) as chat:
            conversation_id = chat.create_conversation()
            with MemoryStore(self.db), GrowthStore(self.db) as growth:
                for number in range(turns):
                    chat.save_turn(conversation_id, f"第 {number} 份合成报告可信吗？", assistant)
                if turns:
                    messages = growth.list_pending_turns(max_turns=100)
                    growth.apply_reflection(messages, reflection_result(proposals=[proposal(messages[1::2], text=text)]),
                                            "synthetic-model", "first-batch")
                if unrelated:
                    chat.save_turn(conversation_id, "UNRELATED_PRIVATE_SENTINEL", "UNRELATED_REPLY_SENTINEL")

    def read_unchanged(self):
        before = inventory(self.directory)
        result = diagnostics.inspect_database(self.db)
        self.assertEqual(inventory(self.directory), before)
        self.assertTrue(result["access"]["file_unchanged"])
        self.assertFalse(any(path.exists() for path in diagnostics._sidecars(self.db)))
        return result

    def test_missing_database_and_parent_are_not_created(self):
        self.db = self.directory / "absent-parent" / "missing.db"
        before = inventory(self.directory)
        with self.assertRaises(diagnostics.ReadonlyDiagnosticError) as raised:
            diagnostics.inspect_database(self.db)
        self.assertEqual(raised.exception.code, "database_missing")
        self.assertEqual(inventory(self.directory), before)

    def test_empty_file_and_empty_initialized_growth_database_have_no_side_effects(self):
        self.db.touch()
        empty = self.read_unchanged()
        self.assertEqual(self.db.stat().st_size, 0)
        self.assertEqual(empty["derived"]["effective_active_count"], 0)
        self.assertEqual(empty["derived"]["availability"], "no_growth_schema")
        self.assertIsNone(empty["raw"]["table_counts"]["memories"])
        self.seed()
        initialized = self.read_unchanged()
        self.assertEqual(initialized["raw"]["table_counts"]["self_model_state"], 0)
        self.assertEqual(initialized["derived"]["effective_active_count"], 0)
        self.assertEqual(initialized["derived"]["availability"], "computed_without_reconciliation")

    def test_two_and_three_effective_support_turns_keep_existing_activation_rules(self):
        for count, status in ((2, "hypothesis"), (3, "active")):
            with self.subTest(count=count):
                self.db = self.directory / f"synthetic-{count}.db"
                self.seed(count)
                result = self.read_unchanged()
                state = result["derived"]["self_states"][0]
                self.assertEqual(state["raw_status"], status)
                self.assertEqual(state["effective_status"], status)
                self.assertEqual(state["valid_support_turn_count"], count)
                self.assertEqual(state["behavior_key"], "uncertainty")
                self.assertEqual(result["derived"]["effective_active_count"], int(status == "active"))
                self.assertEqual(state["not_active_reason"], "insufficient_activation_turns" if count == 2 else None)

    def test_same_key_different_text_never_merges_support(self):
        self.seed(2)
        with ConversationStore(self.db) as chat, GrowthStore(self.db) as growth:
            cid = chat.get_or_create_latest_conversation()
            chat.save_turn(cid, "第三份合成报告呢？", "证据不足，结论仍不确定。")
            messages = growth.list_pending_turns(max_turns=100)
            growth.apply_reflection(messages, reflection_result(proposals=[proposal(messages[1::2], text="证据不足时明确列出未知事项。")]),
                                    "synthetic-model", "different-text")
        result = self.read_unchanged()
        state = result["derived"]["self_states"][0]
        self.assertEqual(state["valid_support_turn_count"], 2)
        self.assertEqual(len(state["same_key_claim_ids"]), 2)
        self.assertEqual(len(state["exact_text_claim_ids"]), 1)
        self.assertEqual(len(state["excluded_different_text_claim_ids"]), 1)
        self.assertEqual(result["derived"]["effective_active_count"], 0)

    def test_unmatched_behavior_method_is_explicit(self):
        self.seed(3, text="处理报告时重视可复核的流程。")
        result = self.read_unchanged()
        state = result["derived"]["self_states"][0]
        self.assertEqual(state["effective_status"], "hypothesis")
        self.assertIsNone(state["behavior_key"])
        self.assertEqual(state["not_active_reason"], "behavior_method_not_matched")

    def test_bad_quote_and_stale_snapshot_are_derived_without_reconciliation(self):
        self.seed(3, unrelated=True)
        # Bypass application writes to emulate stale/corrupt evidence that the
        # diagnostic must expose without repairing persisted active status.
        with closing(sqlite3.connect(self.db)) as connection, connection:
            connection.execute("UPDATE growth_sources SET quote='QUOTE_NOT_IN_SOURCE' WHERE message_id=(SELECT min(message_id) FROM growth_sources)")
            connection.execute("UPDATE growth_sources SET message_hash='stale-snapshot' WHERE message_id=(SELECT max(message_id) FROM growth_sources)")
        with mock.patch.object(GrowthStore, "__init__", side_effect=AssertionError("constructor invoked")), \
                mock.patch.object(GrowthStore, "reconcile", side_effect=AssertionError("reconcile invoked")), \
                mock.patch.object(MemoryStore, "__init__", side_effect=AssertionError("memory constructor invoked")):
            result = self.read_unchanged()
        self.assertEqual(result["raw"]["self_status_counts"], {"active": 1})
        state = result["derived"]["self_states"][0]
        self.assertEqual(state["raw_status"], "active")
        self.assertEqual(state["effective_status"], "revoked")
        self.assertEqual(result["derived"]["effective_active_count"], 0)
        self.assertEqual(result["raw"]["table_counts"]["self_model_versions"], 2)
        self.assertIn("source_quote_mismatch", result["derived"]["claims"][0]["evidence_reason_codes"])
        self.assertIn("source_snapshot_mismatch", result["derived"]["claims"][0]["evidence_reason_codes"])
        rendered = json.dumps(result, ensure_ascii=False)
        for private in ("QUOTE_NOT_IN_SOURCE", "UNRELATED_PRIVATE_SENTINEL", "UNRELATED_REPLY_SENTINEL", "证据不足，结论仍不确定。", "agent.judgment.uncertainty"):
            self.assertNotIn(private, rendered)

    def test_explicit_source_invalidation_is_not_counted_as_support(self):
        self.seed(3)
        with closing(sqlite3.connect(self.db)) as connection, connection:
            connection.execute("UPDATE growth_sources SET valid=0")
        result = self.read_unchanged()
        state = result["derived"]["self_states"][0]
        self.assertEqual(state["valid_support_turn_count"], 0)
        self.assertEqual(state["effective_status"], "revoked")
        self.assertIn("source_invalidated", result["derived"]["claims"][0]["evidence_reason_codes"])

    def test_suppressed_complete_turn_is_not_effective_support(self):
        self.seed(3)
        with closing(sqlite3.connect(self.db)) as connection, connection:
            # Invalidate a source's paired user record; block applies to the
            # whole turn even though only assistant output supports the claim.
            connection.execute("INSERT INTO memory_processed_messages VALUES(1,'synthetic','suppressed',NULL,'synthetic-time')")
        result = self.read_unchanged()
        self.assertEqual(result["derived"]["effective_active_count"], 0)
        self.assertIn("source_blocked", result["derived"]["claims"][0]["evidence_reason_codes"])

    def test_schema_variations_return_unavailable_without_migrating(self):
        with closing(sqlite3.connect(self.db)) as connection, connection:
            connection.execute("CREATE TABLE self_model_state(claim_id INTEGER,status TEXT)")
            connection.execute("INSERT INTO self_model_state VALUES(1,'active')")
        result = self.read_unchanged()
        self.assertEqual(result["derived"]["availability"], "required_schema_unavailable")
        self.assertIsNone(result["derived"]["effective_active_count"])
        self.assertEqual(result["raw"]["self_status_counts"], {"active": 1})

    def test_future_schema_keeps_raw_counts_but_does_not_guess_derived_rules(self):
        self.seed(3)
        with closing(sqlite3.connect(self.db)) as connection, connection:
            connection.execute("INSERT INTO growth_schema_migrations VALUES(2,'synthetic-time')")
        result = self.read_unchanged()
        self.assertEqual(result["raw"]["self_status_counts"], {"active": 1})
        self.assertEqual(result["derived"]["availability"], "unsupported_schema_version")
        self.assertIsNone(result["derived"]["effective_active_count"])

    def test_invalid_file_is_rejected_without_exposing_contents_or_creating_sidecars(self):
        self.db.write_bytes(b"PRIVATE_INVALID_DATABASE_SENTINEL")
        before = inventory(self.directory)
        output = io.StringIO()
        with redirect_stdout(output):
            status = diagnostics.main(["--db", str(self.db)])
        self.assertEqual(status, 1)
        self.assertEqual(json.loads(output.getvalue())["error"]["code"], "database_read_failed")
        self.assertNotIn("PRIVATE_INVALID_DATABASE_SENTINEL", output.getvalue())
        self.assertEqual(inventory(self.directory), before)

    def test_sidecars_even_empty_are_refused_without_removal(self):
        self.seed()
        for suffix in ("-wal", "-shm", "-journal"):
            with self.subTest(suffix=suffix):
                sidecar = Path(str(self.db) + suffix)
                sidecar.touch()
                before = inventory(self.directory)
                with self.assertRaises(diagnostics.ReadonlyDiagnosticError) as raised:
                    diagnostics.inspect_database(self.db)
                self.assertEqual(raised.exception.code, "database_sidecar_present")
                self.assertEqual(inventory(self.directory), before)
                sidecar.unlink()

    def test_real_uncheckpointed_wal_is_refused_instead_of_stale_main_file(self):
        with closing(sqlite3.connect(self.db)) as connection, connection:
            connection.execute("PRAGMA journal_mode=WAL")
            connection.execute("PRAGMA wal_autocheckpoint=0")
            connection.execute("CREATE TABLE synthetic(value INTEGER)")
            connection.commit()
            self.assertTrue(Path(str(self.db) + "-wal").exists())
            before = inventory(self.directory)
            with self.assertRaises(diagnostics.ReadonlyDiagnosticError):
                diagnostics.inspect_database(self.db)
            self.assertEqual(inventory(self.directory), before)

    def test_windows_read_handle_denies_new_writer_and_open_writer_is_refused(self):
        self.seed()
        with diagnostics._read_guard(self.db):
            with self.assertRaises(PermissionError):
                self.db.open("r+b")
        with self.db.open("r+b"):
            before = inventory(self.directory)
            with self.assertRaises(diagnostics.ReadonlyDiagnosticError) as raised:
                diagnostics.inspect_database(self.db)
            self.assertEqual(raised.exception.code, "database_not_quiescent_or_unreadable")
            self.assertEqual(inventory(self.directory), before)

    def test_authorizer_denies_writes_and_cli_returns_safe_json_errors(self):
        self.seed()
        with diagnostics._read_guard(self.db), closing(sqlite3.connect(self.db.as_uri() + "?mode=ro&immutable=1", uri=True)) as connection:
            connection.set_authorizer(diagnostics._authorize)
            with self.assertRaises(sqlite3.DatabaseError):
                connection.execute("CREATE TABLE forbidden(value TEXT)")
            with self.assertRaises(sqlite3.DatabaseError):
                connection.execute("PRAGMA journal_mode=WAL")
        output = io.StringIO()
        with redirect_stdout(output):
            code = diagnostics.main(["--db", str(self.directory / "PRIVATE_PATH_SENTINEL.db")])
        self.assertEqual(code, 1)
        payload = json.loads(output.getvalue())
        self.assertEqual(payload["error"]["code"], "database_missing")
        self.assertNotIn("PRIVATE_PATH_SENTINEL", output.getvalue())

    def test_runtime_request_and_injection_counts_are_not_guessed(self):
        self.seed(3)
        result = self.read_unchanged()
        self.assertIsNone(result["raw"]["runtime_request_counts"])
        self.assertEqual(result["raw"]["context_usage_meaning"], "persisted_direct_or_inherited_links_not_request_injection_counts")
        self.assertEqual(result["derived"]["injection_or_model_adherence"], "not_observed_by_database_inspection")


if __name__ == "__main__":
    unittest.main()
