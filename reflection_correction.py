"""Administrative reflection corrections using the existing dependency hooks.

The caller owns the connection, backup, identity and external evidence review.
This module opens no database, model or credential. Correction prose stays in
an append-only engineering ledger; it is never installed as an Agent memory or
as a self-model claim. Original messages and claim texts are retained.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re
import sqlite3

from growth_store import GrowthStore, ensure_growth_privacy_hooks
from memory_store import MemoryStore, _utc_timestamp, _whole_turn_message_ids


SCHEMA = "growing-agent-reflection-engineering-correction-v1"
TABLE = "development_reflection_corrections"


def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True,
                      separators=(",", ":"), allow_nan=False)


def text_sha256(value):
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


class _DependencyMemory(MemoryStore):
    """Borrow only dependency methods; never initialize or own this database."""

    def __init__(self, connection):
        self._connection = connection
        self.fts_enabled = connection.execute(
            "SELECT 1 FROM sqlite_master WHERE name='memory_search_fts'").fetchone() is not None


class _DependencyGrowth(GrowthStore):
    """Reuse reconciliation/versioning on the same administrative transaction."""

    def __init__(self, connection, evidence_mode):
        self._connection = connection
        self._evidence_mode = evidence_mode


def _states(connection):
    return {
        "claims": {row[0]: dict(row) for row in connection.execute(
            "SELECT id,status FROM growth_claims ORDER BY id")},
        "memories": {row[0]: dict(row) for row in connection.execute(
            "SELECT id,status,updated_at FROM memories ORDER BY id")},
        "processed_messages": {row[0]: dict(row) for row in connection.execute(
            "SELECT message_id,processing_status,message_hash,batch_key,processed_at "
            "FROM memory_processed_messages ORDER BY message_id")},
    }


def _changes(before, after):
    return {kind: [dict(id=key, before=old.get(key), after=new.get(key))
                   for key in sorted(old.keys() | new.keys())
                   if old.get(key) != new.get(key)]
            for kind, old in before.items() for new in [after[kind]]}


def _validate_requests(corrections):
    if not isinstance(corrections, list) or not 0 < len(corrections) <= 20:
        raise ValueError("Supply one to twenty explicit engineering corrections")
    result, seen = [], set()
    for item in corrections:
        if not isinstance(item, dict) or set(item) != {
                "claim_id", "original_text_sha256", "reason", "correction", "evidence_refs"}:
            raise ValueError("Exact correction fields required")
        claim_id = item["claim_id"]
        if type(claim_id) is not int or claim_id < 1 or claim_id in seen:
            raise ValueError("Unique positive claim IDs required")
        seen.add(claim_id)
        if not isinstance(item["original_text_sha256"], str) or not re.fullmatch(
                r"[0-9a-f]{64}", item["original_text_sha256"]):
            raise ValueError("Original UTF-8 text SHA256 required")
        for field in ("reason", "correction"):
            if not isinstance(item[field], str) or not item[field].strip() or len(item[field]) > 6000:
                raise ValueError("Bounded nonempty engineering review required")
        refs = item["evidence_refs"]
        if not isinstance(refs, list) or not 0 < len(refs) <= 20:
            raise ValueError("Bound external evidence references required")
        for ref in refs:
            if (not isinstance(ref, dict) or set(ref) != {"path", "sha256"}
                    or not isinstance(ref["path"], str) or not ref["path"].strip()
                    or len(ref["path"]) > 2000 or not isinstance(ref["sha256"], str)
                    or not re.fullmatch(r"[0-9a-f]{64}", ref["sha256"])):
                raise ValueError("Each evidence reference requires path and SHA256")
        result.append(json.loads(canonical(item)))
    return result


def apply_reflection_corrections(connection, corrections, *, operation_id,
                                 evidence_mode="structured"):
    """Atomically retire reviewed interpretations and their dependent uses.

    A repeat of the same operation returns its original receipt without replay.
    A reused operation ID with different input fails. The supplied evidence
    references record the caller's separately verified review; this function
    does not judge their semantics or install their prose into model context.
    """
    corrections = _validate_requests(corrections)
    if (not isinstance(operation_id, str) or not operation_id.strip()
            or len(operation_id) > 160 or "\x00" in operation_id):
        raise ValueError("Stable bounded correction operation ID required")
    if evidence_mode not in {"legacy", "shadow", "structured", "atomic"}:
        raise ValueError("Unknown evidence mode")
    if connection.row_factory is not sqlite3.Row or connection.in_transaction:
        raise ValueError("An idle caller-owned sqlite3.Row connection is required")
    production = Path(__file__).resolve().parent / "data/agent.db"
    for row in connection.execute("PRAGMA database_list"):
        if row[2]:
            candidate = Path(row[2])
            if (candidate.resolve() == production.resolve()
                    or candidate.exists() and production.exists() and candidate.samefile(production)):
                raise ValueError("Production database is excluded from development correction")
    request = dict(schema=SCHEMA, operation_id=operation_id,
                   origin="engineering_external_evidence_review_not_agent_discovery",
                   corrections=corrections, evidence_mode=evidence_mode)
    request_sha = text_sha256(canonical(request))
    with connection:
        connection.execute("BEGIN IMMEDIATE")
        connection.execute(f"""CREATE TABLE IF NOT EXISTS {TABLE}(
            operation_id TEXT PRIMARY KEY,request_sha256 TEXT NOT NULL,
            record TEXT NOT NULL,sha256 TEXT NOT NULL)""")
        for action in ("UPDATE", "DELETE"):
            connection.execute(f"""CREATE TRIGGER IF NOT EXISTS {TABLE}_no_{action.lower()}
                BEFORE {action} ON {TABLE}
                BEGIN SELECT RAISE(ABORT,'immutable engineering reflection correction'); END""")
        prior = connection.execute(f"SELECT request_sha256,record,sha256 FROM {TABLE} "
                                   "WHERE operation_id=?", (operation_id,)).fetchone()
        if prior:
            if prior[0] != request_sha or text_sha256(prior[1]) != prior[2]:
                raise ValueError("Existing correction identity or receipt differs")
            return json.loads(prior[1])
        # Validate all targets before any invalidation, including targets that a
        # preceding operation has already retired through dependency closure.
        for item in corrections:
            row = connection.execute("SELECT text,section,status FROM growth_claims WHERE id=?",
                                     (item["claim_id"],)).fetchone()
            if (row is None or row[1] not in {"inferences", "uncertainties"}
                    or row[2] == "redacted" or text_sha256(row[0]) != item["original_text_sha256"]):
                raise ValueError("Original bounded reflection target differs")
        before = _states(connection)
        ensure_growth_privacy_hooks(connection)
        memory = _DependencyMemory(connection)
        growth = _DependencyGrowth(connection, evidence_mode)
        affected = {item["claim_id"] for item in corrections}
        connection.executemany("UPDATE growth_claims SET status='invalidated' WHERE id=? AND status='valid'",
                               ((claim_id,) for claim_id in sorted(affected)))
        suppressed = set()
        while True:
            old_affected, old_suppressed = set(affected), set(suppressed)
            # This is the missing ordinary-reflection entry into the existing
            # privacy/correction graph, rather than a second dependency graph.
            turns = _whole_turn_message_ids(connection, {
                row[0] for claim_id in affected for row in connection.execute(
                    "SELECT message_id FROM growth_context_usage WHERE claim_id=?", (claim_id,))})
            fresh_turns = turns - suppressed
            seeds = {row[0] for message_id in fresh_turns for row in connection.execute(
                "SELECT memory_id FROM memory_sources WHERE message_id=?", (message_id,))}
            for memory_id in sorted(seeds):
                row = connection.execute("SELECT * FROM memories WHERE id=?", (memory_id,)).fetchone()
                if row["status"] == "active":
                    memory._tombstone(row, "corrected")
                    connection.execute("UPDATE memories SET status='invalidated',updated_at=? WHERE id=?",
                                       (_utc_timestamp(), memory_id))
                    memory._index(memory_id)
            # The original traversal follows memory uses, reflection uses and
            # recalled whole turns, and suppresses their eligible source turns.
            if seeds:
                suppressed.update(memory._invalidate_dependents(seeds, reason="corrected"))
            if fresh_turns:
                memory._suppress(fresh_turns)
                suppressed.update(fresh_turns)
            growth._reconcile_inside()
            affected.update(row[0] for row in connection.execute(
                "SELECT id FROM growth_claims WHERE status!='valid'")
                if before["claims"][row[0]]["status"] == "valid")
            if affected == old_affected and suppressed == old_suppressed:
                break
        after = _states(connection)
        record = dict(**request, request_sha256=request_sha, created_at_utc=_utc_timestamp(),
                      effects=_changes(before, after),
                      affected_claim_ids=sorted(affected), suppressed_message_ids=sorted(suppressed),
                      original_claim_texts_preserved=True, original_messages_preserved=True,
                      correction_installed_as_agent_memory=False, self_discovery_claimed=False,
                      dependency_policy="existing_memory_and_growth_whole_turn_hooks")
        encoded = canonical(record)
        connection.execute(f"INSERT INTO {TABLE} VALUES(?,?,?,?)",
                           (operation_id, request_sha, encoded, text_sha256(encoded)))
        return record
