"""Synthetic unresolved maintenance transitions; no original instance or API."""
from contextlib import closing
from pathlib import Path
import sqlite3
import tempfile
import unittest
from unittest import mock

from cognitive_maintenance import (TABLE, apply_deferral, deferred_message_ids, plan_deferral)
from conversation_store import ConversationStore
from growth_store import GrowthStore
from memory_store import MemoryStore
from research.growth_causality.common import file_sha


class CognitiveMaintenanceTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix='maintenance-deferral-offline-')
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.db = self.root/'synthetic.db'
        with ConversationStore(self.db) as chat:
            self.conversation = chat.create_conversation()
            chat.save_turn(self.conversation, 'Synthetic tool observation only.', 'Synthetic final action only.')
            chat.save_turn(self.conversation, 'Unrelated new observation.', 'Unrelated decision.')
        with MemoryStore(self.db):
            pass
        with GrowthStore(self.db):
            pass
        self.evidence = self.root/'protected-incomplete-fixture.json'
        self.evidence.write_text('{"synthetic":true}', encoding='utf-8')
        self.proof = dict(kind='judge', status='incomplete', finish_reason='length',
            final_content_chars=0, transport_complete=True, request_id='owned-offline-old-judge',
            budget_domain='owned-offline-sealed-domain')

    def plan(self):
        return plan_deferral(self.db, operation_id='owned-offline-unresolved', message_ids=[1, 2],
            request_proof=self.proof, evidence_files={str(self.evidence):file_sha(self.evidence)},
            expected_database_sha256=file_sha(self.db), created_at_utc='2026-10-23T00:00:00Z')

    def test_exact_append_keeps_unresolved_and_allows_unrelated_future_learning(self):
        with closing(sqlite3.connect(self.db)) as connection:
            before = connection.execute('SELECT * FROM messages ORDER BY id').fetchall()
            processed_before = connection.execute('SELECT * FROM growth_processed_messages').fetchall()
        plan = self.plan()
        receipt = apply_deferral(self.db, plan)
        self.assertEqual(receipt['semantic_verdict'], 'unresolved')
        self.assertEqual(receipt['installed_candidates'], 0)
        with GrowthStore(self.db) as growth:
            self.assertEqual(growth.pending_turn_count(), 1)
            self.assertEqual([m['id'] for m in growth.list_pending_turns(4, 12000)], [3, 4])
            self.assertEqual(deferred_message_ids(growth._connection), {1, 2})
            self.assertEqual(growth._connection.execute('SELECT * FROM growth_processed_messages').fetchall(), processed_before)
            self.assertEqual([tuple(r) for r in growth._connection.execute('SELECT * FROM messages ORDER BY id')], before)
            self.assertEqual(growth._connection.execute('SELECT count(*) FROM growth_reflections').fetchone()[0], 0)
            with self.assertRaises(sqlite3.IntegrityError):
                growth._connection.execute('DELETE FROM '+TABLE)
        # The exact original source pair remains unresolved rather than marked
        # successfully processed, semantically rejected, skipped, or suppressed.
        with closing(sqlite3.connect(self.db)) as connection:
            self.assertEqual(connection.execute('SELECT count(*) FROM growth_processed_messages WHERE message_id IN (1,2)').fetchone()[0], 0)
            self.assertEqual(deferred_message_ids(connection), {1, 2})

    def test_double_apply_and_drift_fail_before_writing(self):
        plan = self.plan()
        apply_deferral(self.db, plan)
        with self.assertRaises(ValueError):
            apply_deferral(self.db, plan)
        with self.assertRaises(ValueError):
            self.plan()

    def test_changed_evidence_or_boundary_rejected(self):
        plan = self.plan()
        self.evidence.write_text('changed fixture', encoding='utf-8')
        with self.assertRaises(ValueError):
            apply_deferral(self.db, plan)
        with closing(sqlite3.connect(self.db)) as connection:
            self.assertIsNone(connection.execute("SELECT 1 FROM sqlite_master WHERE name=?", (TABLE,)).fetchone())

    def test_not_a_semantic_rejection_or_unknown_transport_disposition(self):
        for field, value in [('status', 'returned'), ('finish_reason', 'stop'),
                             ('final_content_chars', 2), ('transport_complete', False), ('kind', 'reflection')]:
            with self.subTest(field=field):
                previous = dict(self.proof)
                self.proof[field] = value
                with self.assertRaises(ValueError):
                    self.plan()
                self.proof = previous

    def test_processed_sources_and_nonturn_sources_refused(self):
        with self.assertRaises(ValueError):
            plan_deferral(self.db, operation_id='bad', message_ids=[1, 4], request_proof=self.proof,
                evidence_files={str(self.evidence):file_sha(self.evidence)},
                expected_database_sha256=file_sha(self.db), created_at_utc='fixture')
        with GrowthStore(self.db) as growth:
            from memory_store import _message_hash
            row = dict(growth._connection.execute('SELECT * FROM messages WHERE id=1').fetchone())
            with growth._connection:
                growth._connection.execute("INSERT INTO growth_processed_messages VALUES(?,?,'skipped',NULL,?)",
                    (1, _message_hash(row), 'fixture'))
        with self.assertRaises(ValueError):
            self.plan()

    def test_writer_between_plan_verification_and_transaction_is_detected(self):
        import cognitive_maintenance as maintenance
        plan = self.plan()
        real_connect = sqlite3.connect
        def intervening_writer(database, *args, **kwargs):
            # Simulate a separate writer precisely after read-only validation
            # but before the guarded append obtains BEGIN IMMEDIATE.
            if Path(database) == self.db and not kwargs.get('uri'):
                with closing(real_connect(self.db)) as writer:
                    writer.execute('CREATE TABLE unrelated_concurrent_record(value TEXT)')
                    writer.execute("INSERT INTO unrelated_concurrent_record VALUES('owned concurrent event')")
                    writer.commit()
            return real_connect(database, *args, **kwargs)
        with mock.patch.object(maintenance.sqlite3, 'connect', side_effect=intervening_writer):
            with self.assertRaisesRegex(ValueError, 'before the guarded'):
                apply_deferral(self.db, plan)
        with closing(real_connect(self.db)) as connection:
            self.assertIsNone(connection.execute("SELECT 1 FROM sqlite_master WHERE name=?", (TABLE,)).fetchone())
            self.assertEqual(connection.execute('SELECT count(*) FROM unrelated_concurrent_record').fetchone()[0], 1)


if __name__ == '__main__':
    unittest.main()
