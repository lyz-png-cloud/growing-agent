"""Explicit, side-effect-free inspection of a closed Windows SQLite database.

Never construct application stores here: their reads may migrate/reconcile.
The Windows handle denies concurrent writes/deletes before SQLite opens the
file; existing WAL, SHM and rollback journals are refused, even if empty.
SQLite then uses mode=ro&immutable=1, query_only, and an authorizer that rejects
writes. This deliberately fails closed on other platforms and on live SQLite
files. Close the application normally first; this tool never checkpoints,
copies, deletes sidecars, or repairs a database.

Only messages actually referenced by growth evidence are fetched with content,
privately to verify stored hashes/quotes. Returned data contains no chat,
claim text, quotes, keys, provider data or paths. Counts are raw persisted
facts; derived evidence/state is separately labeled and never written back.
Context usage rows include inherited influence, so are not per-request proof
of direct injection, model understanding, or behavioral adherence.
"""

import argparse
from contextlib import closing, contextmanager
import ctypes
from ctypes import wintypes
import hashlib
import json
import os
from pathlib import Path
import sqlite3

from growth_store import _memory_hash, _source_fingerprint_matches
from memory_store import DELETED_MESSAGE, _message_hash
from memory_text import normalize
from self_model import BEHAVIORS, CATEGORIES, STATUSES, evaluate_proposal


PROTOCOL_VERSION = "growth-readonly-v1"
_TABLES = (
    "conversations", "messages", "memories", "memory_sources",
    "memory_context_usage", "memory_extraction_batches", "memory_processed_messages",
    "memory_schema_migrations", "conversation_context_usage",
    "growth_schema_migrations", "growth_reflections", "growth_claims",
    "growth_sources", "growth_claim_memories", "growth_processed_messages",
    "self_model_state", "self_model_versions", "self_model_version_items",
    "growth_events", "growth_context_usage",
)
_REASONS = {
    "unsupported_self_claim", "missing_counterevidence", "counterevidence",
    "insufficient_independent_observations", "contradictory_observed_action",
    "unverified_interest_or_preference", "conflicting_pattern", "observed_pattern",
    "tentative_hypothesis", "unchanged", "no_existing_hypothesis",
    "observed_atomic_pattern", "local_observation", "unresolved_counter",
}
_REQUIRED = {
    "messages": {"id", "conversation_id", "position", "role", "content", "created_at"},
    "growth_claims": {"id", "reflection_id", "section", "text", "claim_key", "category",
                      "operation", "confidence", "status", "admission_reason"},
    "growth_sources": {"claim_id", "message_id", "message_hash", "quote", "polarity", "valid"},
    "growth_claim_memories": {"claim_id", "memory_id", "memory_hash", "valid"},
    "growth_context_usage": {"claim_id", "message_id"},
    "self_model_state": {"claim_key", "claim_id", "category", "status", "confidence", "behavior_key"},
}
_OPTIONAL = {
    "memory_processed_messages": {"message_id", "processing_status"},
    "memories": {"id", "content", "status", "updated_at", "subject", "evidence_kind"},
    "memory_sources": {"memory_id", "message_id"},
    "memory_context_usage": {"memory_id", "message_id"},
    "conversation_context_usage": {"source_message_id", "message_id"},
}


class ReadonlyDiagnosticError(ValueError):
    """Stable safe code only; never include SQLite/provider/private errors."""

    def __init__(self, code, access_reason=None):
        self.code = code
        self.access_reason = access_reason
        super().__init__(code)


def _sidecars(path):
    return [Path(str(path) + suffix) for suffix in ("-wal", "-shm", "-journal")]


def _check_sidecars(path):
    # lexists also detects dangling symlinks rather than silently ignoring them.
    if any(os.path.lexists(item) for item in _sidecars(path)):
        raise ReadonlyDiagnosticError("database_sidecar_present")


@contextmanager
def _read_guard(path):
    if os.name != "nt":
        raise ReadonlyDiagnosticError("unsupported_platform_requires_windows")
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.CreateFileW.argtypes = (wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD,
                                  wintypes.LPVOID, wintypes.DWORD, wintypes.DWORD, wintypes.HANDLE)
    kernel.CreateFileW.restype = wintypes.HANDLE
    kernel.CloseHandle.argtypes = (wintypes.HANDLE,)
    kernel.CloseHandle.restype = wintypes.BOOL
    # GENERIC_READ; FILE_SHARE_READ only; OPEN_EXISTING; FILE_ATTRIBUTE_NORMAL.
    handle = kernel.CreateFileW(str(path), 0x80000000, 1, None, 3, 0x80, None)
    if handle == ctypes.c_void_p(-1).value:
        native_error = ctypes.get_last_error()
        raise ReadonlyDiagnosticError("database_not_quiescent_or_unreadable", {
            5: "access_denied", 32: "sharing_violation", 33: "lock_violation",
        }.get(native_error, "file_open_failed"))
    try:
        yield
    finally:
        kernel.CloseHandle(handle)


def _file_signature(path):
    stat = path.stat()
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    return (stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns, digest)


def _authorize(action, first, second, _database, _trigger):
    if action in {sqlite3.SQLITE_SELECT, sqlite3.SQLITE_READ}:
        return sqlite3.SQLITE_OK
    if action == sqlite3.SQLITE_FUNCTION and second in {"count", "max"}:
        return sqlite3.SQLITE_OK
    if action == sqlite3.SQLITE_PRAGMA and first == "table_info" and second in _TABLES:
        return sqlite3.SQLITE_OK
    return sqlite3.SQLITE_DENY


def _enum(value, allowed):
    return value if value in allowed else "unknown"


def _identifier(value, nullable=False):
    # SQLite INTEGER affinity alone does not guarantee the value's type.
    # Fail closed rather than output arbitrary strings from malformed tables.
    if nullable and value is None:
        return None
    if type(value) is not int or value < 1:
        raise ReadonlyDiagnosticError("invalid_identifier_in_schema")
    return value


def _schema(connection):
    names = {row[0] for row in connection.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    return {name: {row[1] for row in connection.execute(f'PRAGMA table_info("{name}")')}
            for name in _TABLES if name in names}


def _groups(connection, schema, table, column, allowed):
    if column not in schema.get(table, set()):
        return None
    counts = {}
    for value, count in connection.execute(f'SELECT "{column}",count(*) FROM "{table}" GROUP BY "{column}"'):
        safe = _enum(value, allowed)
        counts[safe] = counts.get(safe, 0) + count
    return counts


def _raw(connection, schema):
    counts = {table: connection.execute(f'SELECT count(*) FROM "{table}"').fetchone()[0]
              if table in schema else None for table in _TABLES}
    states = []
    if {"claim_id", "status", "category", "confidence", "behavior_key"}.issubset(schema.get("self_model_state", set())):
        for row in connection.execute("SELECT claim_id,status,category,confidence,behavior_key FROM self_model_state ORDER BY claim_id"):
            states.append({"claim_id": _identifier(row[0]), "status": _enum(row[1], STATUSES),
                           "category": _enum(row[2], CATEGORIES),
                           "behavior_key": row[4] if row[4] in BEHAVIORS else None})
    versions = {}
    for table in ("memory_schema_migrations", "growth_schema_migrations"):
        version = connection.execute(f'SELECT max(version) FROM "{table}"').fetchone()[0] if "version" in schema.get(table, set()) else None
        versions[table] = version if type(version) is int and version >= 0 else None
    return {
        "table_counts": counts,
        "schema_versions": versions,
        "memory_status_counts": _groups(connection, schema, "memories", "status", {"active", "invalidated", "superseded"}),
        "memory_processing_status_counts": _groups(connection, schema, "memory_processed_messages", "processing_status", {"processed", "suppressed", "skipped"}),
        "reflection_status_counts": _groups(connection, schema, "growth_reflections", "status", {"valid", "invalidated", "redacted"}),
        "self_status_counts": _groups(connection, schema, "self_model_state", "status", STATUSES),
        "self_states": states,
        "context_usage_meaning": "persisted_direct_or_inherited_links_not_request_injection_counts",
        "runtime_request_counts": None,
        "runtime_request_counts_availability": "not_persisted_in_database",
    }


def _blocked(connection, schema):
    restricted = set()
    if "memory_processed_messages" in schema:
        restricted.update(row[0] for row in connection.execute("SELECT message_id FROM memory_processed_messages WHERE processing_status='suppressed'"))
    for table in ("memory_sources", "memory_context_usage"):
        if {"memories", table}.issubset(schema):
            restricted.update(row[0] for row in connection.execute(f"SELECT s.message_id FROM {table} s JOIN memories m ON m.id=s.memory_id WHERE m.status!='active'"))
    restricted.update(row[0] for row in connection.execute("SELECT u.message_id FROM growth_context_usage u JOIN growth_claims c ON c.id=u.claim_id WHERE c.status!='valid'"))
    restricted.update(row[0] for row in connection.execute("SELECT id FROM messages WHERE content=?", (DELETED_MESSAGE,)))
    # Same complete-turn + recall dependency closure as production, metadata only.
    pending, blocked = set(restricted), set()
    while pending:
        mid = pending.pop()
        if mid in blocked:
            continue
        message = connection.execute("SELECT id,conversation_id,position,role FROM messages WHERE id=?", (mid,)).fetchone()
        if message is None:
            continue
        blocked.add(mid)
        opposite = "assistant" if message[3] == "user" else "user"
        position = message[2] + (1 if message[3] == "user" else -1)
        other = connection.execute("SELECT id FROM messages WHERE conversation_id=? AND position=? AND role=?", (message[1], position, opposite)).fetchone()
        pair = {mid, other[0]} if other else {mid}
        blocked.update(pair)
        if "conversation_context_usage" in schema:
            for source in pair:
                pending.update(row[0] for row in connection.execute("SELECT message_id FROM conversation_context_usage WHERE source_message_id=?", (source,)) if row[0] not in blocked)
    return blocked


def _claim_evidence(connection, claim, schema, blocked):
    sources = connection.execute("SELECT message_id,message_hash,quote,polarity,valid FROM growth_sources WHERE claim_id=?", (claim["id"],)).fetchall()
    reasons, records = set(), []
    if claim["status"] != "valid":
        reasons.add("claim_not_valid")
    if not sources:
        reasons.add("no_sources")
    for source in sources:
        _identifier(source[0])
        row = connection.execute("SELECT id,conversation_id,position,role,content,created_at FROM messages WHERE id=?", (source[0],)).fetchone()
        if row is None:
            reasons.add("source_missing")
            continue
        message = dict(row)
        if not source[4]:
            reasons.add("source_invalidated")
        if source[0] in blocked:
            reasons.add("source_blocked")
        if not _source_fingerprint_matches(connection, message, source[1]):
            reasons.add("source_snapshot_mismatch")
        if not source[2] or source[2] not in message["content"]:
            reasons.add("source_quote_mismatch")
        user_position = message["position"] if message["role"] == "user" else message["position"] - 1
        pair = connection.execute("SELECT role FROM messages WHERE conversation_id=? AND position IN (?,?)", (message["conversation_id"], user_position, user_position + 1)).fetchall()
        if sorted(row[0] for row in pair) != ["assistant", "user"]:
            reasons.add("source_incomplete_turn")
        influenced = connection.execute("SELECT 1 FROM growth_context_usage WHERE message_id=? LIMIT 1", (source[0],)).fetchone() is not None
        user = connection.execute("SELECT content FROM messages WHERE conversation_id=? AND position=? AND role='user'",
                                  (message["conversation_id"], user_position)).fetchone()
        records.append({"message_id": source[0], "role": message["role"], "quote": source[2],
                        "source_content": message["content"], "user_content": user[0] if user else None,
                        "created_at": message["created_at"],
                        "turn_id": (message["conversation_id"], user_position),
                        "influenced": influenced, "polarity": source[3]})
    for memory_id, fingerprint, valid in connection.execute("SELECT memory_id,memory_hash,valid FROM growth_claim_memories WHERE claim_id=?", (claim["id"],)):
        if not valid:
            reasons.add("memory_link_invalidated")
        row = connection.execute("SELECT id,content,status,updated_at,subject,evidence_kind FROM memories WHERE id=?", (memory_id,)).fetchone() if "memories" in schema else None
        if row is None:
            reasons.add("memory_missing")
        elif row["status"] != "active":
            reasons.add("memory_not_active")
        elif _memory_hash(row) != fingerprint:
            reasons.add("memory_snapshot_mismatch")
    return {"claim_id": _identifier(claim["id"]), "reflection_id": _identifier(claim["reflection_id"], nullable=True),
            "section": _enum(claim["section"], {"facts", "inferences", "uncertainties", "proposals", "correction"}),
            "evidence_valid": not reasons, "evidence_reason_codes": sorted(reasons),
            "source_message_ids": sorted({source[0] for source in sources})}, records


def _derived(connection, schema):
    for table in ("memory_schema_migrations", "growth_schema_migrations"):
        if "version" in schema.get(table, set()):
            version = connection.execute(f'SELECT max(version) FROM "{table}"').fetchone()[0]
            if type(version) is not int or version > 1:
                return {"availability": "unsupported_schema_version", "unavailable_tables": [table],
                        "self_states": [], "claims": [], "effective_active_count": None}
    missing = [table for table, required in _REQUIRED.items() if not required.issubset(schema.get(table, set()))]
    missing += [table for table, required in _OPTIONAL.items() if table in schema and not required.issubset(schema[table])]
    if missing:
        no_self = "self_model_state" not in schema
        return {"availability": "no_growth_schema" if no_self else "required_schema_unavailable",
                "unavailable_tables": sorted(set(missing)), "self_states": [], "claims": [],
                "effective_active_count": 0 if no_self else None}
    blocked = _blocked(connection, schema)
    # Growth evidence only: no unrelated message bodies are fetched.
    claims = {row["id"]: dict(row) for row in connection.execute("SELECT id,reflection_id,section,text,claim_key,category,operation,confidence,status,admission_reason FROM growth_claims")}
    evidence = {cid: _claim_evidence(connection, claim, schema, blocked) for cid, claim in claims.items()}
    states = []
    for raw in connection.execute("SELECT * FROM self_model_state ORDER BY claim_id"):
        current = claims.get(raw["claim_id"])
        item = {"claim_id": _identifier(raw["claim_id"]), "raw_status": _enum(raw["status"], STATUSES),
                "effective_status": "revoked", "evidence_valid": False,
                "effective_active_for_injection": False,
                "valid_support_turn_count": 0, "behavior_key": None,
                "decision_reason": "claim_missing", "not_active_reason": "candidate_invalid",
                "same_key_claim_ids": [], "exact_text_claim_ids": [], "excluded_different_text_claim_ids": []}
        if current is None:
            states.append(item)
            continue
        same_key = [cid for cid, claim in claims.items() if claim["claim_key"] == raw["claim_key"] and claim["section"] == "proposals" and claim["status"] == "valid"]
        exact_text = [cid for cid in same_key if normalize(claims[cid]["text"]) == normalize(current["text"])]
        same_valid = [cid for cid in exact_text if evidence[cid][0]["evidence_valid"]]
        all_valid = [cid for cid in same_key if evidence[cid][0]["evidence_valid"]]
        structured = str(current["admission_reason"]).startswith("structured:")
        atomic = str(current["admission_reason"]).startswith("atomic:")
        from growth_store import _evidence_cutoff
        cutoff = _evidence_cutoff(connection, raw["claim_key"])
        if atomic:
            from atomic_claims import atomic_claim_identity, verify_atomic_claim, evaluate_atomic_proposal
            identity = atomic_claim_identity(current["text"])
            same_valid = []
            if identity:
                for cid in all_valid:
                    claim = claims[cid]
                    if not str(claim["admission_reason"]).startswith("atomic:"):
                        continue
                    rows = [record for record in evidence[cid][1] if record["polarity"] == "support"
                            and (not cutoff or record["created_at"] > cutoff)]
                    checked = verify_atomic_claim(claim["text"], rows)
                    if (claim["category"] == raw["category"] and claim["operation"] == "support"
                            and checked["status"] == "supported" and checked["identity"] == identity):
                        same_valid.append(cid)
        elif structured:
            from behavior_identity import consolidation_identity, verified_claim_identity, evaluate_structured_proposal
            identity = consolidation_identity(current["text"])
            if identity:
                same_valid = [cid for cid in all_valid if claims[cid]["category"] == raw["category"]
                              and claims[cid]["operation"] == "support"
                              and verified_claim_identity(claims[cid]["text"], [record for record in evidence[cid][1]
                                  if record["polarity"] == "support" and (not cutoff or record["created_at"] > cutoff)]) == identity]
        def records(ids, polarity):
            result, seen = [], set()
            for cid in ids:
                for record in evidence[cid][1]:
                    marker = (record["message_id"], record["quote"])
                    if record["polarity"] == polarity and marker not in seen:
                        seen.add(marker)
                        result.append(record)
            return result
        support, counter = records(same_valid, "support"), records(all_valid, "counter")
        support = [record for record in support if not cutoff or record["created_at"] > cutoff]
        trace = {}
        evaluator = evaluate_atomic_proposal if atomic else evaluate_structured_proposal if structured else evaluate_proposal
        decision = evaluator({"text": current["text"], "category": raw["category"], "confidence": raw["confidence"], "operation": "support"}, support, counter, trace=trace)
        fresh = evidence[current["id"]][0]["evidence_valid"]
        effective = raw["status"]
        if current["section"] == "correction" and current["status"] == "valid":
            effective = "uncertain"
            reason = "administrative_correction"
        elif not fresh or not decision["eligible"]:
            effective, reason = "revoked", "candidate_invalid" if not fresh else decision["reason"]
        else:
            rank = {"revoked": 0, "uncertain": 1, "hypothesis": 2, "active": 3}
            effective = min((raw["status"], decision["status"]), key=lambda status: rank[status])
            reason = decision["reason"]
        if fresh and decision["eligible"] and any(claims[cid]["admission_reason"] in {"conflicting_pattern", "structured:conflicting_pattern", "atomic:conflicting_pattern"} for cid in same_key):
            effective, reason = ("revoked" if raw["status"] == "revoked" else "uncertain"), "conflicting_pattern"
        item.update({"effective_status": effective, "evidence_valid": fresh,
                     "evidence_mode": "atomic" if atomic else "structured" if structured else "legacy",
                     "evidence_cutoff_applied": cutoff is not None,
                     "valid_support_turn_count": trace.get("valid_support_turn_count", 0),
                     "excluded_support_count": trace.get("excluded_support_count", 0),
                     "behavior_key": decision.get("behavior_key"),
                     "decision_reason": reason if reason in _REASONS | {"candidate_invalid", "administrative_correction"} else "unknown",
                     "not_active_reason": trace.get("not_active_reason") if effective == "active" else
                                          ("candidate_invalid" if not fresh else trace.get("not_active_reason") or "persisted_state_not_active"),
                     "same_key_claim_ids": sorted(same_key), "exact_text_claim_ids": sorted(exact_text),
                     "excluded_different_text_claim_ids": sorted(set(same_key) - set(exact_text)),
                     "valid_support_claim_ids": sorted(same_valid),
                     "source_message_ids": sorted({row["message_id"] for row in support}),
                     "raw_behavior_key": raw["behavior_key"] if raw["behavior_key"] in BEHAVIORS else None})
        item["effective_active_for_injection"] = effective == "active" and item["raw_behavior_key"] is not None
        if atomic:
            # Enumerated statuses only. Never echo claim text or unknown reasons.
            item["atomic_claim_status"] = _enum(trace.get("atomic_claim_status"), {"supported", "unsupported", "undetermined"})
            item["atomic_observation_only"] = bool(trace.get("observation_only", False))
        if effective == "active" and not item["effective_active_for_injection"]:
            item["not_active_reason"] = "persisted_behavior_method_missing"
        states.append(item)
    return {"availability": "computed_without_reconciliation", "claims": [evidence[cid][0] for cid in sorted(evidence)],
            "self_states": states, "effective_active_count": sum(row["effective_active_for_injection"] for row in states),
            "state_semantics": "conservative_current_evidence_no_promotion_or_persistence",
            "injection_or_model_adherence": "not_observed_by_database_inspection"}


def inspect_database(db_path):
    """Return safe raw/derived JSON data or raise a stable safe error code.

    Requires a normally closed/quiescent Windows database with no sidecars.
    An empty existing file is inspectable; a missing file is never created.
    """
    try:
        path = Path(db_path).resolve(strict=True)
        if not path.is_file():
            raise ReadonlyDiagnosticError("database_not_regular_file")
        with _read_guard(path):
            _check_sidecars(path)
            before = _file_signature(path)
            uri = path.as_uri() + "?mode=ro&immutable=1"
            with closing(sqlite3.connect(uri, uri=True, timeout=0)) as connection:
                connection.row_factory = sqlite3.Row
                connection.execute("PRAGMA query_only=ON")
                connection.execute("PRAGMA trusted_schema=OFF")
                connection.set_authorizer(_authorize)
                schema = _schema(connection)
                result = {"protocol_version": PROTOCOL_VERSION, "status": "ok",
                          "access": {"mode": "ro", "immutable": True, "write_handle_guard": "windows_deny_write_delete",
                                     "sidecars": "absent_before_and_after", "database_sha256": before[-1]},
                          "raw": _raw(connection, schema), "derived": _derived(connection, schema)}
            _check_sidecars(path)
            if _file_signature(path) != before:
                raise ReadonlyDiagnosticError("database_changed_during_inspection")
            result["access"]["file_unchanged"] = True
            return result
    except ReadonlyDiagnosticError:
        raise
    except FileNotFoundError:
        raise ReadonlyDiagnosticError("database_missing") from None
    except sqlite3.Error:
        raise ReadonlyDiagnosticError("database_read_failed") from None
    except (OSError, TypeError, ValueError, KeyError):
        raise ReadonlyDiagnosticError("diagnostic_unavailable") from None


def main(argv=None):
    parser = argparse.ArgumentParser(description="Read closed SQLite growth state without migration, writes or private text.")
    parser.add_argument("--db", required=True, help="Explicit existing database path; close app first, no sidecars.")
    args = parser.parse_args(argv)
    try:
        result = inspect_database(args.db)
    except ReadonlyDiagnosticError as error:
        print(json.dumps({"protocol_version": PROTOCOL_VERSION, "status": "error", "error": {
            "code": error.code, "access_reason": error.access_reason, "exception_type": type(error).__name__}}))
        return 1
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
