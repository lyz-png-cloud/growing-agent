"""Incremental SQLite persistence for reflection, self state and growth history.

The LLM supplies proposals, never SQL. Source snapshots, local acceptance,
checkpoints and versions are committed together. Historical versions reference
claim IDs rather than copying potentially private text into immutable JSON.
"""

import hashlib
import json
import re
import sqlite3
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

from cognitive_maintenance import deferred_message_ids
from diagnostic_events import emit_diagnostic, failure_metadata
from memory_store import DELETED_MESSAGE, _message_hash, _whole_turn_message_ids
from memory_text import normalize, terms
from self_model import evaluate_proposal, safe_self_text


REDACTED = "[反思内容已随来源彻底删除]"


def _now():
    return datetime.now(timezone.utc).isoformat(timespec="microseconds")


def _memory_hash(row):
    fields = (row["id"], row["content"], row["status"], row["updated_at"], row["subject"], row["evidence_kind"])
    return hashlib.sha256(json.dumps(fields, ensure_ascii=False).encode("utf-8")).hexdigest()


def _table_names(connection):
    return {row[0] for row in connection.execute("SELECT name FROM sqlite_master WHERE type='table'")}


def _evidence_cutoff(connection, key, at=None):
    """Persistent relearning barrier using existing audit history, no schema.

    A later hypothesis must not erase an earlier correction/revocation. For a
    historical view, only barriers already present at that version are applied.
    """
    boundary = at or "9999"
    rows = connection.execute("""SELECT e.created_at FROM growth_events e JOIN growth_claims c ON c.id=e.claim_id
        WHERE c.claim_key=? AND e.kind IN ('correction','retraction') AND e.created_at<=?
        UNION ALL SELECT i.updated_at FROM self_model_version_items i JOIN self_model_versions v ON v.id=i.version_id
        WHERE i.claim_key=? AND i.status='revoked' AND v.created_at<=? AND i.updated_at<=?""",
        (key, boundary, key, boundary, boundary)).fetchall()
    return max((row[0] for row in rows), default=None)


def atomic_source_fingerprint(connection, message_id):
    """Read-only whole-turn version hash; None for an incomplete source turn.

    The existing message_hash column carries this explicit experimental prefix.
    Ordinary legacy/structured fingerprints and schema remain unchanged.
    """
    row = connection.execute("SELECT conversation_id,position,role FROM messages WHERE id=?", (message_id,)).fetchone()
    if row is None or row[2] not in {"user", "assistant"}:
        return None
    start = row[1] if row[2] == "user" else row[1] - 1
    pair = connection.execute("SELECT id,conversation_id,position,role,content,created_at FROM messages WHERE conversation_id=? AND position IN (?,?) ORDER BY position", (row[0], start, start + 1)).fetchall()
    if len(pair) != 2 or pair[0][3] != "user" or pair[1][3] != "assistant":
        return None
    encoded = json.dumps([tuple(item) for item in pair], ensure_ascii=False, separators=(",", ":"))
    return "atomic-turn-v1:" + hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def _source_fingerprint_matches(connection, message, fingerprint):
    if str(fingerprint).startswith("atomic-turn-v1:"):
        return atomic_source_fingerprint(connection, message["id"]) == fingerprint
    return _message_hash(message) == fingerprint


def _stored_policy(connection, claim_id, default="legacy"):
    row = connection.execute("SELECT admission_reason FROM growth_claims WHERE id=?", (claim_id,)).fetchone()
    if row is not None and str(row[0]).startswith("atomic:"):
        return "atomic"
    if default == "atomic" and row is not None and row[0]:
        return "structured" if str(row[0]).startswith("structured:") else "legacy"
    return default


def _claim_sources_fresh(connection, claim_id):
    sources = connection.execute("SELECT message_id,message_hash,quote,valid FROM growth_sources WHERE claim_id=?", (claim_id,)).fetchall()
    if not sources:
        return False
    blocked = _blocked_source_message_ids(connection)
    for message_id, message_hash, quote, valid in sources:
        message = connection.execute("SELECT id,conversation_id,role,content,created_at,position FROM messages WHERE id=?", (message_id,)).fetchone()
        if message is None or message_id in blocked or not valid or not _source_fingerprint_matches(connection, dict(zip(("id", "conversation_id", "role", "content", "created_at", "position"), message)), message_hash) or quote not in message[3]:
            return False
        user_position = message[5] if message[2] == "user" else message[5] - 1
        pair = connection.execute("SELECT role FROM messages WHERE conversation_id=? AND position IN (?,?)",
                                  (message[1], user_position, user_position + 1)).fetchall()
        if sorted(row[0] for row in pair) != ["assistant", "user"]:
            return False
    if "memories" in _table_names(connection):
        for memory_id, fingerprint, valid in connection.execute("SELECT memory_id,memory_hash,valid FROM growth_claim_memories WHERE claim_id=?", (claim_id,)):
            memory = connection.execute("SELECT id,content,status,updated_at,subject,evidence_kind FROM memories WHERE id=?", (memory_id,)).fetchone()
            if memory is None or not valid or memory[2] != "active" or _memory_hash(dict(zip(("id", "content", "status", "updated_at", "subject", "evidence_kind"), memory))) != fingerprint:
                return False
    return True


def _blocked_source_message_ids(connection):
    """Same privacy closure for store reads and in-flight commit checks."""
    names = _table_names(connection)
    restricted = set()
    if "memory_processed_messages" in names:
        restricted.update(row[0] for row in connection.execute("SELECT message_id FROM memory_processed_messages WHERE processing_status='suppressed'"))
    for table in ("memory_sources", "memory_context_usage"):
        if {"memories", table}.issubset(names):
            restricted.update(row[0] for row in connection.execute(f"SELECT s.message_id FROM {table} s JOIN memories m ON m.id=s.memory_id WHERE m.status!='active'"))
    if "growth_context_usage" in names:
        restricted.update(row[0] for row in connection.execute("SELECT u.message_id FROM growth_context_usage u JOIN growth_claims c ON c.id=u.claim_id WHERE c.status!='valid'"))
    restricted.update(row[0] for row in connection.execute("SELECT id FROM messages WHERE content=?", (DELETED_MESSAGE,)))
    return _whole_turn_message_ids(connection, restricted)


def _claim_usable(connection, claim_id):
    row = connection.execute("SELECT status,section,claim_key,text,category,confidence,admission_reason FROM growth_claims WHERE id=?", (claim_id,)).fetchone()
    if row is None or row[0] != "valid" or not _claim_sources_fresh(connection, claim_id):
        return False
    if row[1] != "proposals":
        return True
    state = connection.execute("SELECT status FROM self_model_state WHERE claim_id=?", (claim_id,)).fetchone()
    if state is None or state[0] != "active":
        return False
    atomic = str(row[6]).startswith("atomic:")
    structured = str(row[6]).startswith("structured:")
    cutoff = _evidence_cutoff(connection, row[2])
    if structured:
        from behavior_identity import consolidation_identity, verified_claim_identity, evaluate_structured_proposal
        target = consolidation_identity(row[3])
        if target is None:
            return False
    elif atomic:
        from atomic_claims import atomic_claim_identity, verify_atomic_claim, evaluate_atomic_proposal
        target = atomic_claim_identity(row[3])
        if target is None:
            return False
    support, counter = [], []
    # Admission counts the aggregate evidence. Recheck older sources as well as
    # the latest claim while the streaming response is saved, closing a race
    # where an earlier supporting memory was corrected during the API request.
    claims = connection.execute("SELECT id,text,category,operation,admission_reason FROM growth_claims WHERE claim_key=? AND section='proposals' AND status='valid'", (row[2],)).fetchall()
    for candidate_id, text, category, operation, admission_reason in claims:
        if atomic and not str(admission_reason).startswith("atomic:"):
            continue
        if not _claim_sources_fresh(connection, candidate_id):
            continue
        same = normalize(text) == normalize(row[3])
        candidate_support, candidate_counter = [], []
        for message_id, quote, polarity, role, conversation_id, position, source_content, user_content, created_at in connection.execute(
            """SELECT s.message_id,s.quote,s.polarity,m.role,m.conversation_id,m.position,m.content,u.content,m.created_at FROM growth_sources s
            JOIN messages m ON m.id=s.message_id
            LEFT JOIN messages u ON u.conversation_id=m.conversation_id AND u.position=m.position-1 AND u.role='user'
            WHERE s.claim_id=? AND s.valid=1""", (candidate_id,)
        ):
            if polarity == "support" and not same and not (structured or atomic):
                continue
            if polarity == "support" and cutoff and created_at <= cutoff:
                continue
            influenced = connection.execute("SELECT 1 FROM growth_context_usage WHERE message_id=? LIMIT 1", (message_id,)).fetchone() is not None
            record = {"role": role, "quote": quote, "source_content": source_content, "user_content": user_content,
                      "turn_id": (conversation_id, position if role == "user" else position - 1), "influenced": influenced}
            (candidate_support if polarity == "support" else candidate_counter).append(record)
        counter.extend(candidate_counter)
        if atomic:
            verified = verify_atomic_claim(text, candidate_support)
            if (category == row[4] and operation == "support" and verified["status"] == "supported"
                    and verified["identity"] == target):
                support.extend(candidate_support)
        elif not structured or (category == row[4] and operation == "support"
                                 and verified_claim_identity(text, candidate_support) == target):
            support.extend(candidate_support)
    evaluator = evaluate_atomic_proposal if atomic else evaluate_structured_proposal if structured else evaluate_proposal
    decision = evaluator({"text": row[3], "category": row[4], "confidence": row[5], "operation": "support"}, support, counter)
    return decision["eligible"] and decision["status"] == "active"


def ensure_growth_privacy_hooks(connection):
    """Install optional v0.3 hooks without committing the caller's transaction."""
    names = _table_names(connection)
    if "growth_claims" not in names:
        return
    if "memories" in names:
        connection.execute("""CREATE TRIGGER IF NOT EXISTS growth_memory_change
            AFTER UPDATE OF content,status,updated_at ON memories
            WHEN OLD.status!='active' OR NEW.status!='active' OR OLD.content!=NEW.content OR OLD.updated_at!=NEW.updated_at BEGIN
            UPDATE growth_claims SET status='invalidated' WHERE id IN(
                SELECT claim_id FROM growth_claim_memories WHERE memory_id=OLD.id);
            UPDATE growth_claim_memories SET valid=0 WHERE memory_id=OLD.id;
            END""")
        connection.execute(f"""CREATE TRIGGER IF NOT EXISTS growth_memory_delete AFTER DELETE ON memories BEGIN
            UPDATE growth_claims SET status='redacted',text='{REDACTED}' WHERE id IN(
                SELECT claim_id FROM growth_claim_memories WHERE memory_id=OLD.id);
            UPDATE growth_sources SET valid=0,quote='' WHERE claim_id IN(
                SELECT claim_id FROM growth_claim_memories WHERE memory_id=OLD.id);
            UPDATE growth_claim_memories SET valid=0 WHERE memory_id=OLD.id;
            END""")
    if "memory_processed_messages" in names:
        for event in ("INSERT", "UPDATE"):
            connection.execute(f"""CREATE TRIGGER IF NOT EXISTS growth_memory_suppression_{event.lower()}
                AFTER {event} ON memory_processed_messages WHEN NEW.processing_status='suppressed' BEGIN
                UPDATE growth_claims SET status='invalidated' WHERE status='valid' AND id IN(
                    SELECT claim_id FROM growth_sources WHERE message_id=NEW.message_id);
                UPDATE growth_sources SET valid=0 WHERE message_id=NEW.message_id;
                END""")


def filter_growth_history(connection, records, include_self=False, include_reflections=False):
    """Remove whole turns conditioned by disabled or superseded growth channels."""
    if "growth_context_usage" not in _table_names(connection):
        return list(records)
    blocked = set()
    for record in records:
        for claim_id, section in connection.execute(
            "SELECT c.id,c.section FROM growth_context_usage u JOIN growth_claims c ON c.id=u.claim_id WHERE u.message_id=?",
            (record["id"],),
        ):
            enabled = include_self if section == "proposals" else include_reflections
            if not enabled or not _claim_usable(connection, claim_id):
                blocked.add(record["id"])
    blocked = _whole_turn_message_ids(connection, blocked)
    return [record for record in records if record["id"] not in blocked]


def growth_memory_claim_ids(connection, memory_ids):
    """Follow extracted memory back to actual growth-conditioned source turns.

    Memory is background, not a provenance reset. Follow older v0.3 memory-use
    links too, so databases created before this hook still cannot launder a
    generated self description through another memory or a new conversation.
    """
    names = _table_names(connection)
    if not {"memory_sources", "growth_context_usage"}.issubset(names):
        return set()
    pending = set(memory_ids)
    if any(type(value) is not int or value < 1 for value in pending):
        raise ValueError("无效的记忆来源 ID。")
    seen, claims = set(), set()
    while pending:
        memory_id = pending.pop()
        if memory_id in seen:
            continue
        seen.add(memory_id)
        message_ids = [row[0] for row in connection.execute("SELECT message_id FROM memory_sources WHERE memory_id=?", (memory_id,))]
        for message_id in message_ids:
            claims.update(row[0] for row in connection.execute("SELECT claim_id FROM growth_context_usage WHERE message_id=?", (message_id,)))
            if "memory_context_usage" in names:
                pending.update(row[0] for row in connection.execute("SELECT memory_id FROM memory_context_usage WHERE message_id=?", (message_id,)) if row[0] not in seen)
    return claims


def inherit_growth_context_usage(connection, conversation_id, history_message_ids, *,
                                 allow_cross_conversation=False):
    """Propagate exact sent history provenance inside the chat save transaction.

    This safety hook works while reflection and self behavior are disabled.
    The caller must not include unsent history IDs. A session-recall caller may
    explicitly allow IDs from another conversation after checking its exact
    sent source snapshot; ordinary chat history stays restricted by default.
    """
    if "growth_context_usage" not in _table_names(connection):
        return
    if type(allow_cross_conversation) is not bool:
        raise ValueError("跨会话来源开关必须是布尔值。")
    ids = tuple(dict.fromkeys(history_message_ids))
    if not connection.in_transaction:
        raise ValueError("成长上下文来源必须在保存对话事务中继承。")
    claim_ids = set()
    for message_id in ids:
        if type(message_id) is not int or message_id < 1:
            raise ValueError("无效的历史消息 ID。")
        row = connection.execute("SELECT conversation_id FROM messages WHERE id=?", (message_id,)).fetchone()
        if row is None or (not allow_cross_conversation and row[0] != conversation_id):
            raise ValueError("成长历史来源必须属于当前会话。")
        for claim_id, status in connection.execute(
            """SELECT c.id,c.status FROM growth_claims c JOIN growth_context_usage u ON u.claim_id=c.id
               WHERE u.message_id=?""", (message_id,)
        ):
            if status != "valid" or not _claim_usable(connection, claim_id):
                raise ValueError("历史成长依据已失效，本轮需要重试。")
            claim_ids.add(claim_id)
    if "memory_context_usage" in _table_names(connection):
        latest_ids = [row[0] for row in connection.execute("SELECT id FROM messages WHERE conversation_id=? ORDER BY position DESC LIMIT 2", (conversation_id,))]
        memory_ids = {row[0] for mid in latest_ids for row in connection.execute("SELECT memory_id FROM memory_context_usage WHERE message_id=?", (mid,))}
        claim_ids.update(growth_memory_claim_ids(connection, memory_ids))
    if claim_ids:
        _write_context_links(connection, conversation_id, claim_ids)


def _write_context_links(connection, conversation_id, claim_ids):
    rows = connection.execute(
        "SELECT id,role,position FROM messages WHERE conversation_id=? ORDER BY position DESC LIMIT 2",
        (conversation_id,),
    ).fetchall()
    if len(rows) != 2 or rows[0][1] != "assistant" or rows[1][1] != "user" or rows[0][2] != rows[1][2] + 1:
        raise ValueError("成长上下文引用必须指向刚保存的完整轮。")
    for claim_id in claim_ids:
        claim = connection.execute("SELECT status FROM growth_claims WHERE id=?", (claim_id,)).fetchone()
        if claim is None or claim[0] != "valid" or not _claim_usable(connection, claim_id):
            raise ValueError("成长上下文依据在请求期间已失效。")
        connection.executemany(
            "INSERT OR IGNORE INTO growth_context_usage VALUES(?,?,?)",
            ((claim_id, row[0], _now()) for row in rows),
        )


class GrowthStore:
    """One connection per worker/thread; never calls a model."""

    def __init__(self, db_path, *, evidence_mode="legacy"):
        if evidence_mode not in {"legacy", "shadow", "structured", "atomic"}:
            raise ValueError("未知的自我证据实验模式。")
        self.db_path = Path(db_path)
        production = Path(__file__).resolve().parent / "data" / "agent.db"
        if evidence_mode in {"structured", "atomic"}:
            same_file = (self.db_path.resolve() == production.resolve()
                         or self.db_path.exists() and production.exists() and self.db_path.samefile(production))
            if same_file:
                raise ValueError("结构化证据机制仅允许隔离实验数据库。")
        self._evidence_mode = evidence_mode
        self.backup_path = None
        if not self.db_path.is_file():
            raise ValueError("请先初始化聊天数据库。")
        self._connection = sqlite3.connect(self.db_path, timeout=10)
        self._connection.row_factory = sqlite3.Row
        self._connection.execute("PRAGMA foreign_keys=ON")
        self._connection.execute("PRAGMA secure_delete=ON")
        try:
            names = _table_names(self._connection)
            if not {"messages", "conversations"}.issubset(names):
                raise ValueError("聊天数据库缺少原始消息结构。")
            self._migrate(names)
            self._ensure_memory_hooks(_table_names(self._connection))
        except BaseException:
            self._connection.close()
            raise

    @property
    def evidence_mode(self):
        """Admission policy is fixed before opening the database connection."""
        return self._evidence_mode

    def _migrate(self, names):
        version = self._connection.execute("SELECT COALESCE(MAX(version),0) FROM growth_schema_migrations").fetchone()[0] if "growth_schema_migrations" in names else 0
        if version > 1:
            raise ValueError("成长数据库版本较新，请升级程序。")
        if version == 1:
            return
        directory = self.db_path.parent / "backups"
        directory.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        self.backup_path = directory / f"{self.db_path.stem}.pre-growth-v1.{stamp}.{uuid4().hex[:8]}.db"
        with closing(sqlite3.connect(self.backup_path)) as destination:
            self._connection.backup(destination)
        statements = [
            "CREATE TABLE growth_schema_migrations(version INTEGER PRIMARY KEY,applied_at TEXT NOT NULL)",
            """CREATE TABLE growth_reflections(id INTEGER PRIMARY KEY AUTOINCREMENT,batch_key TEXT UNIQUE NOT NULL,
                kind TEXT NOT NULL CHECK(kind IN ('experience','metacognitive','self')),model TEXT NOT NULL,
                created_at TEXT NOT NULL,status TEXT NOT NULL CHECK(status IN ('valid','invalidated','redacted')))""",
            """CREATE TABLE growth_claims(id INTEGER PRIMARY KEY AUTOINCREMENT,reflection_id INTEGER REFERENCES growth_reflections(id),
                section TEXT NOT NULL CHECK(section IN ('facts','inferences','uncertainties','proposals','correction')),
                text TEXT NOT NULL,claim_key TEXT,category TEXT,operation TEXT,
                confidence REAL NOT NULL CHECK(confidence BETWEEN 0 AND 1),behavior_key TEXT,
                admitted INTEGER CHECK(admitted IN (0,1)),admission_reason TEXT,
                status TEXT NOT NULL CHECK(status IN ('valid','invalidated','redacted')),created_at TEXT NOT NULL)""",
            "CREATE INDEX growth_claim_key ON growth_claims(claim_key,status)",
            """CREATE TABLE growth_sources(claim_id INTEGER NOT NULL REFERENCES growth_claims(id),
                message_id INTEGER NOT NULL REFERENCES messages(id),message_hash TEXT NOT NULL,quote TEXT NOT NULL,
                polarity TEXT NOT NULL CHECK(polarity IN ('support','counter')),valid INTEGER NOT NULL CHECK(valid IN (0,1)),
                PRIMARY KEY(claim_id,message_id,quote,polarity))""",
            "CREATE INDEX growth_source_message ON growth_sources(message_id)",
            """CREATE TABLE growth_claim_memories(claim_id INTEGER NOT NULL REFERENCES growth_claims(id),
                memory_id INTEGER NOT NULL,memory_hash TEXT NOT NULL,valid INTEGER NOT NULL CHECK(valid IN (0,1)),
                PRIMARY KEY(claim_id,memory_id))""",
            """CREATE TABLE growth_processed_messages(message_id INTEGER PRIMARY KEY REFERENCES messages(id),
                message_hash TEXT NOT NULL,status TEXT NOT NULL CHECK(status IN ('processed','skipped','suppressed')),
                batch_key TEXT,processed_at TEXT NOT NULL)""",
            """CREATE TABLE self_model_state(claim_key TEXT PRIMARY KEY,claim_id INTEGER NOT NULL REFERENCES growth_claims(id),
                category TEXT NOT NULL,status TEXT NOT NULL CHECK(status IN ('hypothesis','active','uncertain','revoked')),
                confidence REAL NOT NULL CHECK(confidence BETWEEN 0 AND 1),behavior_key TEXT,
                formed_at TEXT NOT NULL,updated_at TEXT NOT NULL)""",
            """CREATE TABLE self_model_versions(id INTEGER PRIMARY KEY AUTOINCREMENT,created_at TEXT NOT NULL,
                reason TEXT NOT NULL,reflection_id INTEGER REFERENCES growth_reflections(id))""",
            """CREATE TABLE self_model_version_items(version_id INTEGER NOT NULL REFERENCES self_model_versions(id),
                claim_key TEXT NOT NULL,claim_id INTEGER NOT NULL REFERENCES growth_claims(id),category TEXT NOT NULL,
                status TEXT NOT NULL,confidence REAL NOT NULL,behavior_key TEXT,formed_at TEXT NOT NULL,updated_at TEXT NOT NULL,
                evidence_claim_ids TEXT NOT NULL,counter_claim_ids TEXT NOT NULL,
                PRIMARY KEY(version_id,claim_key))""",
            """CREATE TABLE growth_events(id INTEGER PRIMARY KEY AUTOINCREMENT,kind TEXT NOT NULL,created_at TEXT NOT NULL,
                reflection_id INTEGER REFERENCES growth_reflections(id),version_id INTEGER REFERENCES self_model_versions(id),
                claim_id INTEGER REFERENCES growth_claims(id))""",
            """CREATE TABLE growth_context_usage(claim_id INTEGER NOT NULL REFERENCES growth_claims(id),
                message_id INTEGER NOT NULL REFERENCES messages(id),created_at TEXT NOT NULL,PRIMARY KEY(claim_id,message_id))""",
            "CREATE INDEX growth_context_message ON growth_context_usage(message_id)",
        ]
        with self._connection:
            self._connection.execute("BEGIN IMMEDIATE")
            for statement in statements:
                self._connection.execute(statement)
            # SQL triggers participate in the original v0.3 privacy transaction.
            # No Python callback or enabled reflection service is needed.
            self._connection.execute(f"""CREATE TRIGGER growth_message_change AFTER UPDATE OF content ON messages
                WHEN OLD.content != NEW.content BEGIN
                UPDATE growth_claims SET text=CASE WHEN NEW.content='{DELETED_MESSAGE}' THEN '{REDACTED}' ELSE text END,
                    status=CASE WHEN NEW.content='{DELETED_MESSAGE}' THEN 'redacted' ELSE 'invalidated' END
                    WHERE id IN(SELECT claim_id FROM growth_sources WHERE message_id=NEW.id);
                UPDATE growth_sources SET valid=0,quote=CASE WHEN NEW.content='{DELETED_MESSAGE}' THEN '' ELSE quote END
                    WHERE message_id=NEW.id;
                UPDATE growth_reflections SET status=CASE WHEN NEW.content='{DELETED_MESSAGE}' THEN 'redacted' ELSE 'invalidated' END
                    WHERE id IN(SELECT reflection_id FROM growth_claims WHERE id IN(
                        SELECT claim_id FROM growth_sources WHERE message_id=NEW.id));
                END""")
            if "memories" in names:
                for event, condition, privacy in [("UPDATE OF content,status,updated_at", "OLD.status!='active' OR NEW.status!='active' OR OLD.content!=NEW.content OR OLD.updated_at!=NEW.updated_at", False), ("DELETE", "1", True)]:
                    suffix = "delete" if privacy else "change"
                    self._connection.execute(f"""CREATE TRIGGER growth_memory_{suffix} AFTER {event} ON memories
                        WHEN {condition} BEGIN
                        UPDATE growth_claims SET status='{'redacted' if privacy else 'invalidated'}'
                            {",text='" + REDACTED + "'" if privacy else ''}
                            WHERE id IN(SELECT claim_id FROM growth_claim_memories WHERE memory_id=OLD.id);
                        {"UPDATE growth_sources SET valid=0,quote='' WHERE claim_id IN(SELECT claim_id FROM growth_claim_memories WHERE memory_id=OLD.id);" if privacy else ''}
                        UPDATE growth_claim_memories SET valid=0 WHERE memory_id=OLD.id;
                        END""")
            if "memory_processed_messages" in names:
                for event in ("INSERT", "UPDATE"):
                    self._connection.execute(f"""CREATE TRIGGER growth_memory_suppression_{event.lower()} AFTER {event} ON memory_processed_messages
                        WHEN NEW.processing_status='suppressed' BEGIN
                        UPDATE growth_claims SET status='invalidated' WHERE status='valid' AND id IN(
                            SELECT claim_id FROM growth_sources WHERE message_id=NEW.message_id);
                        UPDATE growth_sources SET valid=0 WHERE message_id=NEW.message_id;
                        END""")
            self._connection.execute("INSERT INTO growth_schema_migrations VALUES(1,?)", (_now(),))
            self._make_version("initial")

    def _ensure_memory_hooks(self, names):
        """v0.3 may be enabled after growth was opened on a v0.2 database."""
        ensure_growth_privacy_hooks(self._connection)

    @staticmethod
    def _limit(value, maximum=500):
        if type(value) is not int or value < 0:
            raise ValueError("限制值必须是非负整数。")
        return min(value, maximum)

    def _blocked_messages(self):
        return _blocked_source_message_ids(self._connection)

    def _pending_turns(self):
        excluded = self._blocked_messages()
        # Engineering deferrals preserve unresolved candidates and the absence
        # of a semantic verdict; they only prevent automatic repeated evaluation.
        excluded = excluded | deferred_message_ids(self._connection)
        from research.growth_causality.unified_life_provenance import conversation_maintenance_excluded_ids
        excluded = excluded | conversation_maintenance_excluded_ids(self._connection)
        rows = self._connection.execute("""SELECT u.id user_id,a.id assistant_id,length(u.content)+length(a.content) char_count
            FROM messages u JOIN messages a ON a.conversation_id=u.conversation_id AND a.position=u.position+1
            LEFT JOIN growth_processed_messages pu ON pu.message_id=u.id
            LEFT JOIN growth_processed_messages pa ON pa.message_id=a.id
            WHERE u.role='user' AND a.role='assistant' AND pu.message_id IS NULL AND pa.message_id IS NULL ORDER BY u.id""")
        return [dict(row) for row in rows if row["user_id"] not in excluded and row["assistant_id"] not in excluded]

    def pending_turn_count(self):
        return len(self._pending_turns())

    def list_pending_turns(self, max_turns=8, max_chars=16000):
        max_turns, max_chars = self._limit(max_turns, 100), self._limit(max_chars, 200000)
        selected, used = [], 0
        if not max_turns or not max_chars:
            return selected
        for turn in self._pending_turns():
            if turn["char_count"] > max_chars:
                with self._connection:
                    if not self._connection.in_transaction:
                        self._connection.execute("BEGIN IMMEDIATE")
                    pair = (turn["user_id"], turn["assistant_id"])
                    if deferred_message_ids(self._connection).intersection(pair):
                        continue
                    for message_id in pair:
                        row = dict(self._connection.execute("SELECT * FROM messages WHERE id=?", (message_id,)).fetchone())
                        self._connection.execute("INSERT INTO growth_processed_messages VALUES(?,?,'skipped',NULL,?)", (message_id, _message_hash(row), _now()))
                continue
            if used + turn["char_count"] > max_chars or len(selected) // 2 >= max_turns:
                break
            for message_id in (turn["user_id"], turn["assistant_id"]):
                record = dict(self._connection.execute("SELECT * FROM messages WHERE id=?", (message_id,)).fetchone())
                record["injected_growth"] = self._connection.execute("SELECT 1 FROM growth_context_usage WHERE message_id=? LIMIT 1", (message_id,)).fetchone() is not None
                selected.append(record)
            used += turn["char_count"]
        return selected

    pending_messages = list_pending_turns

    def related_memories(self, messages, limit=12, max_chars=3500):
        if "memories" not in _table_names(self._connection):
            return []
        query_terms = set(terms(" ".join(row["content"] for row in messages if row["role"] == "user")[:16000]))
        if not query_terms:
            return []
        selected, used = [], 0
        # Uses v0.3 indexed token candidates without another MemoryStore/migration.
        token_list = sorted(query_terms)[:120]
        placeholders = ",".join("?" for _ in token_list)
        rows = self._connection.execute(f"""SELECT m.*,count(DISTINCT t.term) matches FROM memories m
            JOIN memory_search_terms t ON t.memory_id=m.id WHERE m.status='active' AND t.term IN({placeholders})
            GROUP BY m.id ORDER BY matches DESC,m.importance DESC,m.id DESC LIMIT 50""", token_list)
        for row in rows:
            if len(selected) >= self._limit(limit, 50):
                break
            if used + len(row["content"]) > self._limit(max_chars, 20000):
                continue
            item = dict(row)
            item.pop("search_text", None)
            item.pop("normalized_content", None)
            item.pop("matches", None)
            item["sources"] = [dict(source) for source in self._connection.execute("SELECT message_id,quote FROM memory_sources WHERE memory_id=? ORDER BY message_id", (row["id"],))]
            item["fingerprint"] = _memory_hash(row)
            selected.append(item)
            used += len(row["content"])
        return selected

    def _source_records(self, claim_ids, polarity="support", only_valid=True):
        if not claim_ids:
            return []
        placeholders = ",".join("?" for _ in claim_ids)
        sql = f"""SELECT s.*,m.role,m.conversation_id,m.position,m.created_at,m.content AS source_content,u.content AS user_content FROM growth_sources s
            JOIN messages m ON m.id=s.message_id
            LEFT JOIN messages u ON u.conversation_id=m.conversation_id AND u.position=m.position-1 AND u.role='user'
            WHERE s.claim_id IN({placeholders}) AND s.polarity=?"""
        if only_valid:
            sql += " AND s.valid=1"
        rows = self._connection.execute(sql, (*claim_ids, polarity)).fetchall()
        results = []
        seen = set()
        for row in rows:
            if (row["message_id"], row["quote"]) in seen:
                continue
            seen.add((row["message_id"], row["quote"]))
            user_position = row["position"] if row["role"] == "user" else row["position"] - 1
            influenced = self._connection.execute("SELECT 1 FROM growth_context_usage WHERE message_id=? LIMIT 1", (row["message_id"],)).fetchone() is not None
            results.append(dict(row) | {"turn_id": (row["conversation_id"], user_position), "influenced": influenced})
        return results

    def _claim_ids_for_key(self, key, text=None):
        rows = self._connection.execute("SELECT id,text FROM growth_claims WHERE claim_key=? AND status='valid' AND section='proposals'", (key,))
        return [row["id"] for row in rows if text is None or normalize(row["text"]) == normalize(text)]

    def _support_records(self, ids, key, *, at=None, only_valid=True):
        records = self._source_records(ids, only_valid=only_valid)
        cutoff = _evidence_cutoff(self._connection, key, at)
        return [row for row in records if not cutoff or row["created_at"] > cutoff]

    def _support_claim_ids(self, key, text, category, *, structured=None, policy=None):
        """Same key/category AND verified bounded full claim/method/scope.

        Unmatched claims retain exact grouping, but the structured evaluator
        cannot activate them. Extra specific assertions stay unverified; neither
        text similarity nor a model-selected abstract method creates equivalence.
        """
        policy = policy or self.evidence_mode
        if structured is not None:
            policy = "structured" if structured else "legacy"
        if policy == "atomic":
            from atomic_claims import atomic_claim_identity, verify_atomic_claim
            identity = atomic_claim_identity(text)
            if identity is None:
                return self._claim_ids_for_key(key, text)
            matches = []
            for row in self._connection.execute(
                    "SELECT id,text,category,operation FROM growth_claims WHERE claim_key=? AND status='valid' AND section='proposals' AND admission_reason LIKE 'atomic:%'",
                    (key,)).fetchall():
                if (row["category"] != category or row["operation"] != "support"
                        or atomic_claim_identity(row["text"]) != identity
                        or not _claim_sources_fresh(self._connection, row["id"])):
                    continue
                verified = verify_atomic_claim(row["text"], self._support_records([row["id"]], key))
                if verified["status"] == "supported" and verified["identity"] == identity:
                    matches.append(row["id"])
            return matches
        structured = policy == "structured"
        if not structured:
            return self._claim_ids_for_key(key, text)
        from behavior_identity import consolidation_identity, verified_claim_identity
        identity = consolidation_identity(text)
        if identity is None:
            return self._claim_ids_for_key(key, text)
        matches = []
        for row in self._connection.execute(
                "SELECT id,text,category,operation FROM growth_claims WHERE claim_key=? AND status='valid' AND section='proposals'",
                (key,)).fetchall():
            if (row["category"] == category and row["operation"] == "support"
                    and consolidation_identity(row["text"]) == identity
                    and _claim_sources_fresh(self._connection, row["id"])
                    and verified_claim_identity(row["text"], self._support_records([row["id"]], key)) == identity):
                matches.append(row["id"])
        return matches

    def _evaluate(self, proposal, evidence, counters, previous=None, trace=None, *, policy=None):
        policy = policy or self.evidence_mode
        if policy == "atomic":
            from atomic_claims import evaluate_atomic_proposal
            return evaluate_atomic_proposal(proposal, evidence, counters, previous, trace=trace)
        if policy == "structured":
            from behavior_identity import evaluate_structured_proposal
            return evaluate_structured_proposal(proposal, evidence, counters, previous, trace=trace)
        return evaluate_proposal(proposal, evidence, counters, previous, trace=trace)

    def _state_item(self, row, version_id=None):
        item = dict(row)
        item["key"] = item.pop("claim_key")
        claim = self._connection.execute("SELECT text,status FROM growth_claims WHERE id=?", (item["claim_id"],)).fetchone()
        policy = _stored_policy(self._connection, item["claim_id"], self.evidence_mode)
        item["text"] = claim["text"]
        item["evidence_valid"] = claim["status"] == "valid"
        ids = json.loads(item.pop("evidence_claim_ids")) if "evidence_claim_ids" in item else self._support_claim_ids(item["key"], item["text"], item["category"], policy=policy)
        counter_ids = json.loads(item.pop("counter_claim_ids")) if "counter_claim_ids" in item else self._claim_ids_for_key(item["key"])
        version_time = self._connection.execute("SELECT created_at FROM self_model_versions WHERE id=?", (version_id,)).fetchone()[0] if version_id is not None else None
        item["evidence"] = self._support_records(ids, item["key"], at=version_time, only_valid=version_id is None)
        item["evidence_cutoff"] = _evidence_cutoff(self._connection, item["key"], version_time)
        item["counterevidence"] = self._source_records(counter_ids, "counter", version_id is None)
        item["source_message_ids"] = sorted({record["message_id"] for record in item["evidence"]})
        item["memory_ids"] = sorted({r[0] for cid in ids for r in self._connection.execute("SELECT memory_id FROM growth_claim_memories WHERE claim_id=? AND valid=1", (cid,))})
        item["version_id"] = version_id if version_id is not None else self._connection.execute("SELECT MAX(id) FROM self_model_versions").fetchone()[0]
        if policy == "atomic":
            # Preserve historical rows as audit facts while exposing a current
            # conservative effective state; no read can manufacture promotion.
            allowed = set(self._support_claim_ids(item["key"], item["text"], item["category"], policy="atomic"))
            checked = self._support_records([cid for cid in ids if cid in allowed], item["key"], at=version_time)
            decision = self._evaluate(dict(text=item["text"], category=item["category"], confidence=item["confidence"], operation="support"), checked,
                                      self._source_records(self._claim_ids_for_key(item["key"]), "counter"), policy="atomic")
            ranks = {"revoked": 0, "uncertain": 1, "hypothesis": 2, "active": 3}
            derived = decision.get("status", "revoked") if item["evidence_valid"] else "revoked"
            item["effective_status"] = derived if ranks[derived] < ranks[item["status"]] else item["status"]
            item["atomic_decision_reason"] = decision["reason"]
        return item

    def current_snapshot(self):
        self.reconcile()
        return [self._state_item(row) for row in self._connection.execute("SELECT * FROM self_model_state ORDER BY claim_key")]

    def list_self(self, limit=50, include_inactive=False):
        items = self.current_snapshot()
        if not include_inactive:
            items = [item for item in items if item["status"] != "revoked"]
        return items[:self._limit(limit)]

    def _make_version(self, reason, reflection_id=None):
        cursor = self._connection.execute("INSERT INTO self_model_versions(created_at,reason,reflection_id) VALUES(?,?,?)", (_now(), reason, reflection_id))
        for state in self._connection.execute("SELECT * FROM self_model_state").fetchall():
            claim = self._connection.execute("SELECT text FROM growth_claims WHERE id=?", (state["claim_id"],)).fetchone()
            policy = _stored_policy(self._connection, state["claim_id"], self.evidence_mode)
            ids = self._support_claim_ids(state["claim_key"], claim["text"], state["category"], policy=policy)
            counters = self._claim_ids_for_key(state["claim_key"])
            self._connection.execute("INSERT INTO self_model_version_items VALUES(?,?,?,?,?,?,?,?,?,?,?)", (cursor.lastrowid,
                state["claim_key"],state["claim_id"],state["category"],state["status"],state["confidence"],state["behavior_key"],
                state["formed_at"],state["updated_at"],json.dumps(ids),json.dumps(counters)))
        return cursor.lastrowid

    def _event(self, kind, reflection_id=None, version_id=None, claim_id=None):
        self._connection.execute("INSERT INTO growth_events(kind,created_at,reflection_id,version_id,claim_id) VALUES(?,?,?,?,?)", (kind, _now(), reflection_id, version_id, claim_id))

    def _store_claim(self, reflection_id, section, claim, lookup, memories):
        proposal = section == "proposals"
        cursor = self._connection.execute("""INSERT INTO growth_claims(reflection_id,section,text,claim_key,category,operation,
            confidence,status,created_at) VALUES(?,?,?,?,?,?,?,'valid',?)""",
            (reflection_id, section, claim["text"], claim.get("key"), claim.get("category"), claim.get("operation"), claim.get("confidence", 0.5 if section != "facts" else 1.0), _now()))
        claim_id = cursor.lastrowid
        if proposal and self.evidence_mode == "atomic":
            # The freshly stored candidate participates in its own evaluation,
            # while old policies cannot lend weaker-version sources to atomic.
            self._connection.execute("UPDATE growth_claims SET admission_reason='atomic:pending' WHERE id=?", (claim_id,))
        if proposal:
            support, counter = claim["evidence"], claim["counterevidence"]
        else:
            support = [{"message_id": mid, "quote": quote} for mid, quote in zip(claim["source_message_ids"], claim["source_quotes"])]
            counter = []
        for polarity, records in (("support", support), ("counter", counter)):
            for source in records:
                message = lookup[source["message_id"]]
                fingerprint = atomic_source_fingerprint(self._connection, message["id"]) if self.evidence_mode == "atomic" else _message_hash(message)
                if fingerprint is None:
                    raise ValueError("原子证据缺少完整来源轮。")
                self._connection.execute("INSERT OR IGNORE INTO growth_sources VALUES(?,?,?,?,?,1)", (claim_id, message["id"], fingerprint, source["quote"], polarity))
        for memory_id in claim.get("memory_ids", []):
            self._connection.execute("INSERT INTO growth_claim_memories VALUES(?,?,?,1)", (claim_id, memory_id, _memory_hash(memories[memory_id])))
        return claim_id

    def _apply_proposal(self, proposal, claim_id, trace=None):
        key = proposal["key"]
        if not isinstance(key, str) or not re.fullmatch(r"[a-z][a-z0-9_.-]{0,119}", key):
            raise ValueError("自我认识 key 必须是简短稳定的技术标识。")
        previous = self._connection.execute("SELECT * FROM self_model_state WHERE claim_key=?", (key,)).fetchone()

        def finish(changed, reason):
            if trace is not None:
                try:
                    current = self._connection.execute("SELECT status,behavior_key,claim_id FROM self_model_state WHERE claim_key=?", (key,)).fetchone()
                except Exception as error:
                    trace.update(stage="self_model", event="proposal_decision", claim_id=original_claim_id,
                                 state_changed=changed, transition_reason=reason, status="unavailable",
                                 **failure_metadata(error, "diagnostic_read"))
                    return changed, reason
                trace.update(stage="self_model", event="proposal_decision", claim_id=original_claim_id,
                             key=key, previous_status=previous["status"] if previous else None,
                             current_status=current["status"] if current else None,
                             current_claim_id=current["claim_id"] if current else None,
                             state_changed=changed, transition_reason=reason,
                             status="updated" if changed else "unchanged" if reason == "unchanged" else "rejected",
                             source_evidence_status="storage_verified")
            return changed, reason

        original_claim_id = claim_id
        # A revoked or corrected concept is not silently resurrected by old
        # supporting quotes. Only a new independent sequence may relearn it.
        cutoff = _evidence_cutoff(self._connection, key)
        if previous:
            current_claim = self._connection.execute(
                "SELECT section FROM growth_claims WHERE id=?", (previous["claim_id"],)
            ).fetchone()
            if previous["status"] == "revoked" or (current_claim and current_claim["section"] == "correction"):
                cutoff = max(filter(None, (cutoff, previous["updated_at"])))
        all_ids = self._claim_ids_for_key(key)
        exact_ids = self._claim_ids_for_key(key, proposal["text"])
        same_ids = self._support_claim_ids(key, proposal["text"], proposal["category"])
        evidence = self._source_records(same_ids)
        if cutoff:
            evidence = [row for row in evidence if row["created_at"] > cutoff]
        counters = self._source_records(all_ids, "counter")
        if trace is not None:
            trace.update(same_key_claim_ids=all_ids, merged_same_text_claim_ids=exact_ids,
                         same_key_different_text_claim_ids=[cid for cid in all_ids if cid not in exact_ids],
                         evidence_mode=self.evidence_mode,
                         merge_rule="verified_atomic_claim_identity" if self.evidence_mode == "atomic" else "verified_behavior_identity" if self.evidence_mode == "structured" else "normalized_exact_text", evidence_cutoff_applied=cutoff is not None,
                         normalized_text_sha256=hashlib.sha256(normalize(proposal["text"]).encode("utf-8")).hexdigest(),
                         support_message_ids=sorted({row["message_id"] for row in evidence}))
        if self.evidence_mode == "shadow":
            # A shadow read/evaluator failure cannot affect legacy admission.
            try:
                from behavior_identity import evaluate_structured_proposal
                shadow_ids = self._support_claim_ids(key, proposal["text"], proposal["category"], structured=True)
                shadow_evidence = self._source_records(shadow_ids)
                if cutoff:
                    shadow_evidence = [row for row in shadow_evidence if row["created_at"] > cutoff]
                shadow_trace = {}
                shadow = evaluate_structured_proposal(proposal, shadow_evidence, counters,
                    dict(previous) if previous else None, trace=shadow_trace)
                if trace is not None:
                    trace.update(shadow_decision=shadow, shadow_support_claim_ids=shadow_ids,
                                 shadow_valid_support_turn_count=shadow_trace.get("valid_support_turn_count"),
                                 shadow_status="computed")
            except Exception as error:
                if trace is not None:
                    trace.update(shadow_status="unavailable", shadow_error_type=type(error).__name__)
        decision = self._evaluate(proposal, evidence, counters, dict(previous) if previous else None, trace=trace)
        if trace is not None:
            trace["exact_text_claim_ids"] = exact_ids
            trace["merged_behavior_claim_ids"] = same_ids if self.evidence_mode in {"structured", "atomic"} else []
            if "shadow_decision" in trace:
                trace["shadow_differs"] = trace["shadow_decision"] != decision
        if not decision["eligible"]:
            return finish(False, decision["reason"])
        existing_conflict = previous and self._connection.execute(
            "SELECT 1 FROM growth_claims WHERE claim_key=? AND status='valid' AND admission_reason IN ('conflicting_pattern','structured:conflicting_pattern','atomic:conflicting_pattern') LIMIT 1",
            (key,),
        ).fetchone() is not None
        if proposal["operation"] == "support" and (decision["reason"] == "conflicting_pattern" or existing_conflict):
            # A stable key changing meaning is an unresolved conflict. Retain the
            # existing conclusion and both auditable proposals; never let a new
            # act silently redefine the key or re-enable its guidance later.
            claim_id = previous["claim_id"]
            category = previous["category"]
            decision = decision | {"reason": "conflicting_pattern", "status": "uncertain",
                                   "confidence": min(decision["confidence"], 0.3),
                                   "behavior_key": None}
            if trace is not None:
                trace.update(decision_reason="conflicting_pattern", proposed_status="uncertain",
                             behavior_key=None, not_active_reason="counterevidence_or_conflict")
        elif proposal["operation"] in {"counter", "retract"}:
            if previous is None:
                return finish(False, "no_existing_hypothesis")
            claim_id = previous["claim_id"]
            category = previous["category"]
        else:
            category = proposal["category"]
        stamp = _now()
        new_values = (claim_id, category, decision["status"], decision["confidence"], decision["behavior_key"])
        if previous and tuple(previous[field] for field in ("claim_id", "category", "status", "confidence", "behavior_key")) == new_values:
            return finish(False, "unchanged")
        self._connection.execute("""INSERT INTO self_model_state VALUES(?,?,?,?,?,?,?,?) ON CONFLICT(claim_key) DO UPDATE SET
            claim_id=excluded.claim_id,category=excluded.category,status=excluded.status,confidence=excluded.confidence,
            behavior_key=excluded.behavior_key,updated_at=excluded.updated_at""",
            (key, *new_values, previous["formed_at"] if previous else stamp, stamp))
        self._connection.execute("UPDATE growth_claims SET behavior_key=? WHERE id=?", (decision["behavior_key"], claim_id))
        return finish(True, decision["reason"])

    def apply_reflection(self, messages, result, model, batch_key, memory_snapshots=None, diagnostics=None,
                         *, source_authority=None):
        from reflection_models import validate_reflection_result

        if not isinstance(batch_key, str) or not 0 < len(batch_key) <= 200:
            raise ValueError("无效的反思批次标识。")
        if not isinstance(model, str) or len(model) > 200:
            raise ValueError("无效的模型标识。")
        outcome = {"created": 0, "self_updates": 0, "processed_messages": 0, "already_processed": False, "reflection_id": None, "version_id": None, "skipped_proposals": []}
        diagnostic_records = []
        with self._connection:
            self._connection.execute("BEGIN IMMEDIATE")
            if source_authority is not None:
                raise ValueError("External social batches are unavailable in the standalone edition.")
            if self._connection.execute("SELECT id FROM growth_reflections WHERE batch_key=?", (batch_key,)).fetchone():
                outcome["already_processed"] = True
                return outcome
            if not messages or len(messages) % 2 or len(messages) > 16:
                raise ValueError("反思需要有界的完整对话轮。")
            # Selection precedes model work. A deferral may have committed since.
            if deferred_message_ids(self._connection).intersection(m["id"] for m in messages):
                raise ValueError("Reflection batch contains a deferred turn")
            lookup, blocked = {}, self._blocked_messages()
            for index, original in enumerate(messages):
                stored = self._connection.execute("SELECT * FROM messages WHERE id=?", (original["id"],)).fetchone()
                if stored is None or any(stored[field] != original[field] for field in ("id", "conversation_id", "role", "content", "created_at")):
                    raise ValueError("反思期间原始消息已改变。")
                if self.evidence_mode == "atomic" and stored["position"] != original.get("position"):
                    raise ValueError("原子反思期间来源位置已改变。")
                if stored["id"] in lookup or stored["id"] in blocked:
                    raise ValueError("反思来源重复或已失效。")
                lookup[stored["id"]] = dict(stored)
                lookup[stored["id"]]["injected_growth"] = self._connection.execute("SELECT 1 FROM growth_context_usage WHERE message_id=? LIMIT 1", (stored["id"],)).fetchone() is not None
                if index % 2 == 0 and stored["role"] != "user":
                    raise ValueError("反思完整轮必须以用户消息开始。")
                if index % 2:
                    user = lookup[messages[index - 1]["id"]]
                    if stored["role"] != "assistant" or stored["conversation_id"] != user["conversation_id"] or stored["position"] != user["position"] + 1:
                        raise ValueError("反思来源不是相邻完整轮。")
            checkpoints = [self._connection.execute("SELECT 1 FROM growth_processed_messages WHERE message_id=?", (mid,)).fetchone() is not None for mid in lookup]
            if any(checkpoints):
                if all(checkpoints):
                    outcome["already_processed"] = True
                    return outcome
                raise ValueError("反思批次混合了已经处理的经历。")
            related = self.related_memories(list(lookup.values()))
            if memory_snapshots is not None:
                snapshots = {item["id"]: item for item in memory_snapshots}
                used_ids = {memory_id for section in ("facts", "inferences", "uncertainties", "proposals")
                            for claim in result.get(section, []) for memory_id in claim.get("memory_ids", [])}
                for memory_id in used_ids:
                    old = snapshots.get(memory_id)
                    current = self._connection.execute("SELECT * FROM memories WHERE id=?", (memory_id,)).fetchone()
                    if old is None or current is None or old.get("fingerprint", _memory_hash(old)) != _memory_hash(current):
                        raise ValueError("反思期间相关记忆已经变化。")
            validated = validate_reflection_result(result, list(lookup.values()), related,
                [self._state_item(row) for row in self._connection.execute("SELECT * FROM self_model_state")],
                fact_prefix_resolver=(source_authority.fact_prefix if source_authority is not None else None))
            memories = {row["id"]: row for row in related}
            cursor = self._connection.execute("INSERT INTO growth_reflections(batch_key,kind,model,created_at,status) VALUES(?,?,?,?,'valid')", (batch_key, validated["kind"], model, _now()))
            reflection_id = cursor.lastrowid
            outcome["reflection_id"] = reflection_id
            outcome["created"] = 1
            for section in ("facts", "inferences", "uncertainties", "proposals"):
                for claim in validated[section]:
                    claim_id = self._store_claim(reflection_id, section, claim, lookup, memories)
                    if section == "proposals":
                        trace = {} if diagnostics is not None else None
                        changed, reason = self._apply_proposal(claim, claim_id, trace=trace)
                        if trace is not None:
                            diagnostic_records.append(trace)
                        stored_reason = self.evidence_mode + ":" + reason if self.evidence_mode in {"structured", "atomic"} else reason
                        self._connection.execute("UPDATE growth_claims SET admitted=?,admission_reason=? WHERE id=?",
                            (int(changed or reason == "unchanged"), stored_reason, claim_id))
                        if changed:
                            outcome["self_updates"] += 1
                        else:
                            outcome["skipped_proposals"].append({"key": claim["key"], "reason": reason})
            if outcome["self_updates"]:
                outcome["version_id"] = self._make_version("reflection", reflection_id)
            self._event("reflection", reflection_id, outcome["version_id"])
            for message in messages:
                self._connection.execute("INSERT INTO growth_processed_messages VALUES(?,?,'processed',?,?)", (message["id"], _message_hash(message), batch_key, _now()))
            outcome["processed_messages"] = len(messages)
        # Emit only after the transaction commits; observers cannot change the
        # candidate decisions or make rolled-back updates appear committed.
        if diagnostics is not None:
            try:
                counts = {row[0]: row[1] for row in self._connection.execute("SELECT status,COUNT(*) FROM self_model_state GROUP BY status")}
                active_ids = [row[0] for row in self._connection.execute("SELECT claim_id FROM self_model_state WHERE status='active'")]
                summary = dict(stage="self_model", event="state_summary", status="committed",
                    state_counts=counts, hypothesis_count=counts.get("hypothesis", 0), raw_active_count=len(active_ids),
                    effective_active_count=sum(_claim_usable(self._connection, cid) for cid in active_ids),
                    reflection_id=outcome["reflection_id"], version_id=outcome["version_id"])
            except Exception as error:
                # Additional observational reads cannot turn a committed batch
                # into a processing failure or trigger a retry.
                summary = dict(stage="self_model", event="state_summary", status="unavailable",
                               **failure_metadata(error, "diagnostic_read"))
            for record in diagnostic_records:
                record.update(reflection_id=outcome["reflection_id"], version_id=outcome["version_id"])
                emit_diagnostic(diagnostics, record)
            emit_diagnostic(diagnostics, summary)
        return outcome

    def _reconcile_inside(self):
        ensure_growth_privacy_hooks(self._connection)
        blocked = self._blocked_messages()
        for source in self._connection.execute("SELECT * FROM growth_sources WHERE valid=1").fetchall():
            row = self._connection.execute("SELECT * FROM messages WHERE id=?", (source["message_id"],)).fetchone()
            if row is None or row["id"] in blocked or not _source_fingerprint_matches(self._connection, dict(row), source["message_hash"]) or source["quote"] not in row["content"]:
                self._connection.execute("UPDATE growth_sources SET valid=0 WHERE claim_id=? AND message_id=?", (source["claim_id"], source["message_id"]))
                self._connection.execute("UPDATE growth_claims SET status='invalidated' WHERE id=? AND status='valid'", (source["claim_id"],))
        if "memories" in _table_names(self._connection):
            for link in self._connection.execute("SELECT * FROM growth_claim_memories WHERE valid=1").fetchall():
                row = self._connection.execute("SELECT * FROM memories WHERE id=?", (link["memory_id"],)).fetchone()
                if row is None or row["status"] != "active" or _memory_hash(row) != link["memory_hash"]:
                    self._connection.execute("UPDATE growth_claim_memories SET valid=0 WHERE claim_id=? AND memory_id=?", (link["claim_id"], link["memory_id"]))
                    self._connection.execute("UPDATE growth_claims SET status='invalidated' WHERE id=? AND status='valid'", (link["claim_id"],))
        changed = False
        for row in self._connection.execute("SELECT * FROM self_model_state").fetchall():
            claim = self._connection.execute("SELECT * FROM growth_claims WHERE id=?", (row["claim_id"],)).fetchone()
            if claim["section"] == "correction" and claim["status"] == "valid":
                continue  # Administrative correction is an unresolved question.
            policy = _stored_policy(self._connection, row["claim_id"], self.evidence_mode)
            ids = self._support_claim_ids(row["claim_key"], claim["text"], row["category"], policy=policy)
            supports = self._support_records(ids, row["claim_key"])
            counters = self._source_records(self._claim_ids_for_key(row["claim_key"]), "counter")
            proposal = {"text": claim["text"], "category": row["category"], "confidence": row["confidence"], "operation": "support"}
            decision = self._evaluate(proposal, supports, counters, policy=policy)
            status = row["status"]
            confidence = row["confidence"]
            if claim["status"] != "valid" or not decision["eligible"]:
                status, confidence = "revoked", 0.0
            elif status != "revoked":
                ranks = {"revoked": 0, "uncertain": 1, "hypothesis": 2, "active": 3}
                if ranks[decision["status"]] < ranks[status]:
                    status = decision["status"]
                confidence = min(confidence, decision["confidence"])
            if (status, confidence) != (row["status"], row["confidence"]):
                self._connection.execute("UPDATE self_model_state SET status=?,confidence=?,updated_at=? WHERE claim_key=?", (status, confidence, _now(), row["claim_key"]))
                changed = True
        if changed:
            version_id = self._make_version("evidence_invalidated")
            self._event("reconcile", version_id=version_id)
        return changed

    def reconcile(self):
        with self._connection:
            self._connection.execute("BEGIN IMMEDIATE")
            return self._reconcile_inside()

    def _reflection(self, row):
        result = dict(row)
        for section in ("facts", "inferences", "uncertainties", "proposals"):
            result[section] = []
        for claim in self._connection.execute("SELECT * FROM growth_claims WHERE reflection_id=? ORDER BY id", (row["id"],)):
            item = dict(claim)
            sources = self._source_records([claim["id"]], only_valid=False)
            item["source_message_ids"] = [source["message_id"] for source in sources]
            item["source_quotes"] = [source["quote"] for source in sources]
            item["evidence"] = sources
            item["counterevidence"] = self._source_records([claim["id"]], "counter", False)
            item["memory_ids"] = [r[0] for r in self._connection.execute("SELECT memory_id FROM growth_claim_memories WHERE claim_id=?", (claim["id"],))]
            result[claim["section"]].append(item)
        if any(item["status"] != "valid" for section in ("facts", "inferences", "uncertainties", "proposals") for item in result[section]):
            result["status"] = "redacted" if any(item["status"] == "redacted" for section in ("facts", "inferences", "uncertainties", "proposals") for item in result[section]) else "invalidated"
        return result

    def list_reflections(self, limit=50, offset=0):
        self.reconcile()
        rows = self._connection.execute("SELECT * FROM growth_reflections ORDER BY id DESC LIMIT ? OFFSET ?", (self._limit(limit), self._limit(offset, 2**31 - 1)))
        return [self._reflection(row) for row in rows]

    reflections = list_reflections

    def get_reflection(self, reflection_id):
        self.reconcile()
        row = self._connection.execute("SELECT * FROM growth_reflections WHERE id=?", (reflection_id,)).fetchone()
        return self._reflection(row) if row else None

    def list_versions(self, limit=50):
        self.reconcile()
        return [dict(row) for row in self._connection.execute("SELECT * FROM self_model_versions ORDER BY id DESC LIMIT ?", (self._limit(limit),))]

    versions = list_versions

    def get_version(self, version_id):
        self.reconcile()
        row = self._connection.execute("SELECT * FROM self_model_versions WHERE id=?", (version_id,)).fetchone()
        if row is None:
            return None
        result = dict(row)
        result["items"] = [self._state_item(item, version_id) for item in self._connection.execute("SELECT * FROM self_model_version_items WHERE version_id=? ORDER BY claim_key", (version_id,))]
        return result

    def diff_versions(self, before, after):
        first, second = self.get_version(before), self.get_version(after)
        if first is None or second is None:
            raise ValueError("自我模型版本不存在。")
        a = {row["key"]: row for row in first["items"]}
        b = {row["key"]: row for row in second["items"]}
        fields = ("claim_id", "text", "category", "status", "confidence", "behavior_key")
        return {"before": before, "after": after, "added": [b[key] for key in sorted(b.keys() - a.keys())],
                "removed": [a[key] for key in sorted(a.keys() - b.keys())],
                "changed": [{"key": key, "before": a[key], "after": b[key]} for key in sorted(a.keys() & b.keys())
                            if any(a[key][field] != b[key][field] for field in fields)]}

    def rollback(self, version_id):
        with self._connection:
            self._connection.execute("BEGIN IMMEDIATE")
            self._reconcile_inside()
            if self._connection.execute("SELECT 1 FROM self_model_versions WHERE id=?", (version_id,)).fetchone() is None:
                raise ValueError("自我模型版本不存在。")
            current = {row["claim_key"]: dict(row) for row in self._connection.execute("SELECT * FROM self_model_state")}
            desired = self._connection.execute("SELECT * FROM self_model_version_items WHERE version_id=?", (version_id,)).fetchall()
            self._connection.execute("DELETE FROM self_model_state")
            for item in desired:
                claim = self._connection.execute("SELECT * FROM growth_claims WHERE id=?", (item["claim_id"],)).fetchone()
                supports = self._support_records(json.loads(item["evidence_claim_ids"]), item["claim_key"])
                counters = self._source_records(self._claim_ids_for_key(item["claim_key"]), "counter")
                # Historical IDs are intersected with current valid grouping.
                policy = _stored_policy(self._connection, item["claim_id"], self.evidence_mode)
                if policy in {"structured", "atomic"}:
                    allowed = set(self._support_claim_ids(item["claim_key"], claim["text"], item["category"], policy=policy))
                    supports = self._support_records([cid for cid in json.loads(item["evidence_claim_ids"]) if cid in allowed], item["claim_key"])
                decision = self._evaluate({"text": claim["text"], "category": item["category"], "confidence": item["confidence"], "operation": "support"}, supports, counters, policy=policy)
                revoked_later = current.get(item["claim_key"], {}).get("status") == "revoked"
                status = "revoked" if claim["status"] != "valid" or not decision["eligible"] or revoked_later else decision["status"]
                if status == "active" and item["status"] != "active":
                    status = item["status"]
                confidence = 0.0 if status == "revoked" else min(item["confidence"], decision["confidence"])
                unresolved_conflict = self._connection.execute(
                    "SELECT 1 FROM growth_claims WHERE claim_key=? AND status='valid' AND admission_reason IN ('conflicting_pattern','structured:conflicting_pattern','atomic:conflicting_pattern') LIMIT 1",
                    (item["claim_key"],),
                ).fetchone() is not None
                behavior_key = item["behavior_key"]
                if unresolved_conflict and status != "revoked":
                    # A version predating a conflict cannot make current opposing
                    # evidence disappear. Management correction can resolve it.
                    status, confidence, behavior_key = "uncertain", min(confidence, 0.3), None
                self._connection.execute("INSERT INTO self_model_state VALUES(?,?,?,?,?,?,?,?)", (item["claim_key"], item["claim_id"], item["category"], status, confidence, behavior_key, item["formed_at"], _now()))
            new_version = self._make_version("rollback")
            self._event("rollback", version_id=new_version)
        return new_version

    def retract_self(self, key):
        with self._connection:
            self._connection.execute("BEGIN IMMEDIATE")
            row = self._connection.execute("SELECT * FROM self_model_state WHERE claim_key=?", (key,)).fetchone()
            if row is None:
                raise ValueError("自我认识不存在。")
            self._connection.execute("UPDATE self_model_state SET status='revoked',confidence=0,updated_at=? WHERE claim_key=?", (_now(), key))
            # Any prior supporting claim is no longer safe prompt guidance.
            self._connection.execute("UPDATE growth_claims SET status='invalidated' WHERE claim_key=?", (key,))
            version_id = self._make_version("retraction")
            self._event("retraction", version_id=version_id, claim_id=row["claim_id"])
        return version_id

    def correct_self(self, key, text):
        if not safe_self_text(text):
            raise ValueError("纠正必须是有界的低风险自我认识；身份和能力不属于该模型。")
        with self._connection:
            self._connection.execute("BEGIN IMMEDIATE")
            old = self._connection.execute("SELECT * FROM self_model_state WHERE claim_key=?", (key,)).fetchone()
            if old is None:
                raise ValueError("自我认识不存在。")
            self._connection.execute("UPDATE growth_claims SET status='invalidated' WHERE claim_key=?", (key,))
            cursor = self._connection.execute("""INSERT INTO growth_claims(section,text,claim_key,category,operation,confidence,status,created_at)
                VALUES('correction',?,?,?,'support',0,'valid',?)""", (text.strip(), key, old["category"], _now()))
            # Retain deletion lineage without treating the old evidence as proof
            # of this administrative correction or copying its original quotes.
            # A later source purge must redact corrected historical text too.
            ancestor_ids = [row[0] for row in self._connection.execute("SELECT id FROM growth_claims WHERE claim_key=? AND id!=?", (key, cursor.lastrowid))]
            for ancestor_id in ancestor_ids:
                self._connection.execute("""INSERT OR IGNORE INTO growth_sources
                    SELECT ?,message_id,message_hash,'','counter',0 FROM growth_sources WHERE claim_id=?""", (cursor.lastrowid, ancestor_id))
                self._connection.execute("""INSERT OR IGNORE INTO growth_claim_memories
                    SELECT ?,memory_id,memory_hash,0 FROM growth_claim_memories WHERE claim_id=?""", (cursor.lastrowid, ancestor_id))
            self._connection.execute("UPDATE self_model_state SET claim_id=?,status='uncertain',confidence=0,behavior_key=NULL,updated_at=? WHERE claim_key=?", (cursor.lastrowid, _now(), key))
            version_id = self._make_version("correction")
            self._event("correction", version_id=version_id, claim_id=cursor.lastrowid)
        return version_id

    def list_growth(self, limit=50):
        self.reconcile()
        result = []
        for row in self._connection.execute("SELECT * FROM growth_events ORDER BY id DESC LIMIT ?", (self._limit(limit),)):
            event = dict(row)
            event["source_message_ids"] = []
            if row["claim_id"]:
                claim = self._connection.execute("SELECT text,status FROM growth_claims WHERE id=?", (row["claim_id"],)).fetchone()
                event["conclusion"] = claim["text"]
                event["evidence_valid"] = claim["status"] == "valid"
                event["source_message_ids"] = sorted({source["message_id"] for source in self._source_records([row["claim_id"]], only_valid=False)})
            else:
                event["conclusion"] = None
            if event["reflection_id"]:
                ids = [r[0] for r in self._connection.execute("SELECT id FROM growth_claims WHERE reflection_id=?", (event["reflection_id"],))]
                event["source_message_ids"] = sorted({source["message_id"] for source in self._source_records(ids, only_valid=False)})
                if event["version_id"]:
                    event["conclusions"] = [self._state_item(item, event["version_id"]) for item in self._connection.execute("SELECT * FROM self_model_version_items WHERE version_id=?", (event["version_id"],))]
                event["observations"] = [dict(r) for r in self._connection.execute("SELECT id,section,text,status FROM growth_claims WHERE reflection_id=? AND section!='proposals' ORDER BY id", (event["reflection_id"],))]
            result.append(event)
        return result

    def narrative(self, limit=50):
        from autobiographical_narrative import AutobiographicalNarrative
        return AutobiographicalNarrative(self).render(limit)

    def context_claims(self, include_self=True, include_reflections=False, limit=5, trace=None, query=None):
        # Opt-in prospective retrieval: rank valid topic matches before the item
        # cap. Legacy callers retain their exact recency-first candidate window.
        if query is not None and not isinstance(query, str):
            raise ValueError("Reflection retrieval query must be text")
        if trace is not None:
            try:
                trace["raw_state_counts"] = {row[0]: row[1] for row in self._connection.execute("SELECT status,COUNT(*) FROM self_model_state GROUP BY status")}
            except Exception as error:
                trace.update(raw_state_counts=None, diagnostic_status="unavailable",
                             diagnostic_error=failure_metadata(error, "diagnostic_read"))
        self.reconcile()
        result = []
        exclusions = []
        if include_self:
            for row in self._connection.execute("SELECT * FROM self_model_state WHERE status='active' ORDER BY updated_at DESC"):
                item = self._state_item(row)
                if item["evidence_valid"] and item["behavior_key"]:
                    result.append(item | {"id": row["claim_id"], "kind": "self"})
                elif trace is not None:
                    exclusions.append(dict(id=row["claim_id"], kind="self",
                        reason="candidate_evidence_invalid" if not item["evidence_valid"] else "behavior_method_not_matched"))
        if include_reflections:
            statement = "SELECT * FROM growth_claims WHERE status='valid' AND section IN('inferences','uncertainties') ORDER BY id DESC"
            rows = self._connection.execute(statement + " LIMIT ?", (self._limit(limit, 10),)) if query is None else self._connection.execute(statement)
            query_terms = set(terms(query[:2000])) if query is not None else None
            matching_reflections, eligible_ids = [], []
            for row in rows:
                sources = self._source_records([row["id"]])
                if sources:
                    item = dict(row) | {"kind": "reflection", "source_message_ids": sorted({r["message_id"] for r in sources})}
                    if query_terms is None:
                        result.append(item)
                        continue
                    eligible_ids.append(row["id"])
                    overlap = len(query_terms.intersection(terms(row["text"])))
                    if overlap:
                        matching_reflections.append((overlap, row["id"], item))
                    elif trace is not None:
                        exclusions.append(dict(id=row["id"], kind="reflection", reason="topic_not_matched"))
                elif trace is not None:
                    exclusions.append(dict(id=row["id"], kind="reflection", reason="candidate_evidence_invalid"))
            if query_terms is not None:
                matching_reflections.sort(key=lambda item: (item[0], item[1]), reverse=True)
                result.extend(item[2] for item in matching_reflections)
                if trace is not None:
                    trace.update(reflection_eligible_ids=eligible_ids,
                                 reflection_topic_matched_ids=[item[1] for item in matching_reflections],
                                 reflection_relevance_scores={str(item[1]): item[0] for item in matching_reflections},
                                 retrieval_policy_version="topic-v2")
        if trace is not None:
            try:
                active_ids = [row[0] for row in self._connection.execute("SELECT claim_id FROM self_model_state WHERE status='active'")]
                trace.update(raw_active_count=trace["raw_state_counts"].get("active", 0)
                             if trace["raw_state_counts"] is not None else None,
                             active_count_after_existing_reconcile=len(active_ids),
                             effective_active_count=sum(_claim_usable(self._connection, cid) for cid in active_ids))
            except Exception as error:
                trace.update(raw_active_count=None, active_count_after_existing_reconcile=None,
                             effective_active_count=None, diagnostic_status="unavailable",
                             diagnostic_error=failure_metadata(error, "diagnostic_read"))
            trace.update(store_candidate_ids=[item["id"] for item in result],
                         exclusions=exclusions + [dict(id=item["id"], kind=item["kind"], reason="retrieval_item_limit")
                             for item in result[self._limit(limit, 10):]])
        return result[:self._limit(limit, 10)]

    def record_context_usage(self, claim_ids, conversation_id, connection=None, history_message_ids=()):
        ids = tuple(dict.fromkeys(claim_ids))
        if len(ids) > 20 or any(type(value) is not int or value < 1 for value in ids):
            raise ValueError("无效的成长上下文引用。")
        def write(target):
            if not target.in_transaction:
                raise ValueError("成长上下文必须与完整聊天轮一起保存。")
            if ids:
                _write_context_links(target, conversation_id, ids)
            inherit_growth_context_usage(target, conversation_id, history_message_ids)
        if connection is not None:
            write(connection)
        else:
            with self._connection:
                self._connection.execute("BEGIN IMMEDIATE")
                write(self._connection)

    def close(self):
        self._connection.close()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()
