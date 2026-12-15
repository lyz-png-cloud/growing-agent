"""Append-only engineering deferrals of unresolved reflection maintenance.

A deferral is scheduling metadata, never a successful/semantic processing mark.
It does not alter sources, candidates, Judge records, or learning eligibility.
"""
from contextlib import closing, ExitStack
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import sqlite3

from memory_store import _message_hash

TABLE = 'development_maintenance_deferrals'
DISPOSITION = 'unresolved_no_automatic_evaluation'


def _canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(',', ':'))


def _digest(value):
    return hashlib.sha256(_canonical(value).encode('utf-8')).hexdigest()


def _file_sha(path, *, files=None):
    # Inside a write transaction the caller owns all handles until SQLite
    # closes. Closing even an alias of the database can drop POSIX locks.
    with ExitStack() as local:
        owner = local if files is None else files
        stream = owner.enter_context(Path(path).open('rb'))
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def _check_sidecars(database):
    if any(Path(str(database)+suffix).exists() for suffix in ('-wal', '-shm', '-journal')):
        raise ValueError('Open or ambiguous SQLite sidecar; deferral refused')


def _check_evidence(evidence_files, *, files=None):
    if not evidence_files or any(_file_sha(path, files=files) != sha for path, sha in evidence_files.items()):
        raise ValueError('Incomplete request evidence differs')


def deferred_message_ids(connection):
    """Verify appended metadata before excluding only its exact source IDs."""
    if not connection.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", (TABLE,)).fetchone():
        return set()
    excluded = set()
    for raw, sha in connection.execute('SELECT record,sha256 FROM '+TABLE+' ORDER BY rowid'):
        record = json.loads(raw)
        if (_digest(record) != sha or record.get('schema') != 'unresolved-maintenance-deferral-v1'
                or record.get('disposition') != DISPOSITION
                or record.get('semantic_verdict') != 'unresolved'
                or record.get('installed_candidates') != 0
                or record.get('api_request_replayed') is not False):
            raise ValueError('Unresolved maintenance deferral integrity differs')
        for source in record['sources']:
            cursor = connection.execute('SELECT * FROM messages WHERE id=?', (source['message_id'],))
            row = cursor.fetchone()
            message = dict(zip((column[0] for column in cursor.description), row)) if row is not None else None
            if message is None or _message_hash(message) != source['message_hash']:
                raise ValueError('Deferred source hash differs; stop rather than evaluate automatically')
            excluded.add(source['message_id'])
    return excluded


def plan_deferral(database, *, operation_id, message_ids, request_proof, evidence_files,
                  expected_database_sha256, created_at_utc):
    """Read-only plan. Caller supplies the inspected incomplete request proof."""
    database = Path(database).resolve()
    if _file_sha(database) != expected_database_sha256:
        raise ValueError('Deferral database boundary differs')
    if (not operation_id or type(message_ids) is not list or len(message_ids) != 2
            or any(type(i) is not int for i in message_ids) or len(set(message_ids)) != 2):
        raise ValueError('One exact complete source turn is required')
    required = dict(kind='judge', status='incomplete', finish_reason='length',
                    final_content_chars=0, transport_complete=True)
    if any(request_proof.get(k) != v for k, v in required.items()) or not request_proof.get('request_id'):
        raise ValueError('Deferral requires the inspected transport-complete length failure')
    _check_evidence(evidence_files)
    with closing(sqlite3.connect(database.as_uri()+'?mode=ro', uri=True)) as connection:
        connection.row_factory = sqlite3.Row
        rows = [connection.execute('SELECT * FROM messages WHERE id=?', (i,)).fetchone() for i in message_ids]
        if (any(row is None for row in rows) or [row['role'] for row in rows] != ['user', 'assistant']
                or rows[0]['conversation_id'] != rows[1]['conversation_id']
                or rows[0]['position'] + 1 != rows[1]['position']):
            raise ValueError('Deferral must bind one unchanged complete source turn')
        if any(connection.execute('SELECT 1 FROM growth_processed_messages WHERE message_id=?', (i,)).fetchone()
               or connection.execute('SELECT 1 FROM growth_sources WHERE message_id=?', (i,)).fetchone() for i in message_ids):
            raise ValueError('Deferred turn was already processed or supports installed learning')
        if set(message_ids) & deferred_message_ids(connection):
            raise ValueError('Source already has a durable unresolved disposition')
        sources = [dict(message_id=row['id'], message_hash=_message_hash(dict(row))) for row in rows]
    return dict(schema='unresolved-maintenance-deferral-v1', operation_id=operation_id,
        sources=sources, disposition=DISPOSITION, semantic_verdict='unresolved',
        installed_candidates=0, api_request_replayed=False, original_request=deepcopy(request_proof),
        original_evidence_sha256=dict(evidence_files), expected_database_sha256=expected_database_sha256,
        created_at_utc=created_at_utc,
        future_evaluation='Requires separate authorization and a separately identified new evaluation; no automatic replay.')


def apply_deferral(database, plan):
    """Append only against a verified closed, rollback-journal checkpoint.

    The plan binds the main file only. Refuse WAL sidecars even if they first
    appear when acquiring the writer lock. Never change the journal mode.
    """
    database = Path(database).resolve()
    plan = deepcopy(plan)
    _check_sidecars(database)
    if _file_sha(database) != plan['expected_database_sha256']:
        raise ValueError('Database changed after the deferral plan')
    verified = plan_deferral(database, operation_id=plan['operation_id'],
        message_ids=[s['message_id'] for s in plan['sources']], request_proof=plan['original_request'],
        evidence_files=plan['original_evidence_sha256'], expected_database_sha256=plan['expected_database_sha256'],
        created_at_utc=plan['created_at_utc'])
    if verified != plan:
        raise ValueError('Deferral plan differs from its verified exact sources')
    # mode=rw must not recreate a checkpoint removed during verification.
    with ExitStack() as files, closing(sqlite3.connect(database.as_uri()+'?mode=rw', uri=True)) as connection:
        connection.execute('BEGIN IMMEDIATE')
        # A WAL-only commit can leave the main file byte-for-byte unchanged.
        _check_sidecars(database)
        if _file_sha(database, files=files) != plan['expected_database_sha256']:
            raise ValueError('Database changed before the guarded deferral transaction')
        connection.execute('CREATE TABLE IF NOT EXISTS '+TABLE+'(operation_id TEXT PRIMARY KEY,record TEXT NOT NULL,sha256 TEXT NOT NULL)')
        for event in ('UPDATE', 'DELETE'):
            connection.execute('CREATE TRIGGER IF NOT EXISTS maintenance_deferral_no_'+event.lower()+' BEFORE '+event+' ON '+TABLE+
                               " BEGIN SELECT RAISE(ABORT,'immutable unresolved maintenance deferral'); END")
        connection.execute('INSERT INTO '+TABLE+' VALUES(?,?,?)', (plan['operation_id'], _canonical(plan), _digest(plan)))
        # External evidence is not protected by SQLite. A mismatch here rolls
        # back both the metadata and any schema changes in this transaction.
        _check_evidence(plan['original_evidence_sha256'], files=files)
        connection.commit()
    return dict(operation_id=plan['operation_id'], record_sha256=_digest(plan), appended_records=1,
        affected_message_ids=[s['message_id'] for s in plan['sources']],
        original_processed_rows_changed=0, installed_candidates=0, semantic_verdict='unresolved',
        api_requests=0, database_sha256=_file_sha(database))
