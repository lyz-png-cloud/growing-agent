"""Synthetic unresolved maintenance transitions; no original instance or API."""
from contextlib import closing, ExitStack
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

    def _after_verification(self, intervene):
        # Run real validation first, including closing its read-only connection.
        # Windows may expand a short TEMP path when applying the plan.
        def verify(database, **kwargs):
            verified = plan_deferral(database, **kwargs)
            self.assertTrue(Path(database).samefile(self.db))
            intervene()
            return verified
        return mock.patch('cognitive_maintenance.plan_deferral', side_effect=verify)

    def test_writer_between_plan_verification_and_transaction_is_detected(self):
        self.db = self.root / '..' / self.root.name / self.db.name
        plan = self.plan()

        def intervening_writer():
            with closing(sqlite3.connect(self.db)) as writer:
                writer.execute('CREATE TABLE unrelated_concurrent_record(value TEXT)')
                writer.execute("INSERT INTO unrelated_concurrent_record VALUES('owned concurrent event')")
                writer.commit()
            self.assertNotEqual(file_sha(self.db), plan['expected_database_sha256'])

        with self._after_verification(intervening_writer) as verified:
            with self.assertRaisesRegex(ValueError, 'before the guarded'):
                apply_deferral(self.db, plan)
        verified.assert_called_once()
        with closing(sqlite3.connect(self.db)) as connection:
            self.assertIsNone(connection.execute("SELECT 1 FROM sqlite_master WHERE name=?", (TABLE,)).fetchone())
            self.assertEqual(connection.execute('SELECT count(*) FROM unrelated_concurrent_record').fetchone()[0], 1)

    def test_plan_snapshots_the_inspected_request(self):
        plan = self.plan()
        self.proof['request_id'] = 'unrelated-later-request'
        self.assertEqual(plan['original_request']['request_id'], 'owned-offline-old-judge')

    def test_evidence_replaced_after_verification_refuses_append(self):
        plan = self.plan()
        with self._after_verification(lambda: self.evidence.write_text('new proof', encoding='utf-8')):
            with self.assertRaisesRegex(ValueError, 'evidence differs'):
                apply_deferral(self.db, plan)
        self.assertEqual(file_sha(self.db), plan['expected_database_sha256'])

    def test_wal_only_commit_after_verification_refuses_append(self):
        with closing(sqlite3.connect(self.db)) as setup:
            self.assertEqual(setup.execute('PRAGMA journal_mode=WAL').fetchone()[0], 'wal')
        plan = self.plan()
        # The last read/write connection closes the empty WAL left by the reader.
        with closing(sqlite3.connect(self.db)) as checkpoint:
            checkpoint.execute('SELECT count(*) FROM messages').fetchone()

        with ExitStack() as connections:
            def commit_to_wal():
                writer = connections.enter_context(closing(sqlite3.connect(self.db)))
                writer.execute('PRAGMA wal_autocheckpoint=0')
                writer.execute("UPDATE messages SET content='changed' WHERE id=1")
                writer.commit()
                self.assertEqual(file_sha(self.db), plan['expected_database_sha256'])

            with self._after_verification(commit_to_wal) as verified:
                with self.assertRaisesRegex(ValueError, 'sidecar'):
                    apply_deferral(self.db, plan)
            verified.assert_called_once()
            with closing(sqlite3.connect(self.db)) as reader:
                self.assertIsNone(reader.execute("SELECT 1 FROM sqlite_master WHERE name=?", (TABLE,)).fetchone())
                self.assertEqual(reader.execute('SELECT content FROM messages WHERE id=1').fetchone()[0], 'changed')

    def test_deferral_blocks_a_previously_selected_reflection(self):
        with GrowthStore(self.db) as growth:
            pending = growth.list_pending_turns()
            apply_deferral(self.db, self.plan())
            result = dict(kind='metacognitive', facts=[], inferences=[], uncertainties=[], proposals=[])
            with self.assertRaisesRegex(ValueError, 'deferred'):
                growth.apply_reflection(pending, result, 'fixture', 'stale-batch')
            for table in ('growth_processed_messages', 'growth_reflections'):
                self.assertEqual(growth._connection.execute('SELECT count(*) FROM '+table).fetchone()[0], 0)
            self.assertEqual([m['id'] for m in growth.list_pending_turns()], [3, 4])

    def test_deferral_blocks_stale_oversize_skip(self):
        with GrowthStore(self.db) as growth:
            pending = growth._pending_turns()
            apply_deferral(self.db, self.plan())
            with mock.patch.object(growth, '_pending_turns', return_value=pending):
                growth.list_pending_turns(max_chars=1)
            rows = growth._connection.execute('SELECT message_id FROM growth_processed_messages ORDER BY message_id')
            self.assertEqual([r[0] for r in rows], [3, 4])


if __name__ == '__main__':
    unittest.main()
