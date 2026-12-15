"""SQLite long-term memory, independent of the model and chat UI.

Opening this store requires the existing ConversationStore schema. Upgrades
back up SQLite consistently before changing its schema. No model is called here.
"""

import hashlib
import math
import sqlite3
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

from memory_text import normalize, terms


DELETED_MESSAGE = "[内容已根据彻底删除请求移除]"
MAX_MEMORY_CHARS = 6000


def _whole_turn_message_ids(connection, message_ids) -> set[int]:
    result = set()
    pending = set(message_ids)
    has_recall = connection.execute("SELECT 1 FROM sqlite_master WHERE name='conversation_context_usage'").fetchone()
    while pending:
        message_id = pending.pop()
        if message_id in result:
            continue
        row = connection.execute(
            "SELECT id, conversation_id, position, role FROM messages WHERE id=?", (message_id,)
        ).fetchone()
        if row is None:
            continue
        current_id, conversation_id, position, role = row
        result.add(current_id)
        offset = 1 if role == "user" else -1
        counterpart = "assistant" if role == "user" else "user"
        other = connection.execute(
            "SELECT id FROM messages WHERE conversation_id=? AND position=? AND role=?",
            (conversation_id, position + offset, counterpart),
        ).fetchone()
        if other:
            result.add(other[0])
        if has_recall:
            for source in (current_id, other[0] if other else current_id):
                pending.update(row[0] for row in connection.execute(
                    "SELECT message_id FROM conversation_context_usage WHERE source_message_id=?",
                    (source,)) if row[0] not in result)
    return result


def filter_chat_messages(connection, conversation_id: int, limit: int | None = None,
                         include_ids=False, message_ids=None) -> list[dict]:
    """Read the recent window safely, without constructing/migrating MemoryStore.

    The safety policy remains active when automatic memory use is disabled.
    Missing memory tables mean a v0.2 database; other read errors propagate.
    """
    if limit is not None and (type(limit) is not int or limit < 0):
        raise ValueError("消息数量限制不能为负数。")
    if limit == 0:
        return []
    sql = "SELECT id, role, content FROM messages WHERE conversation_id=?"
    parameters = (conversation_id,)
    if message_ids is not None:
        if not message_ids:
            return []
        sql += " AND id IN (%s)" % ",".join("?" for _ in message_ids)
        parameters += tuple(message_ids)
    sql += " ORDER BY position DESC"
    if limit is not None:
        sql += " LIMIT ?"
        parameters += (limit,)
    rows = connection.execute(sql, parameters).fetchall()
    table_names = {row[0] for row in connection.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    restricted = set()
    if {"memories", "memory_sources"}.issubset(table_names):
        restricted.update(row[0] for row in connection.execute(
            """SELECT s.message_id FROM memory_sources s JOIN memories r ON r.id=s.memory_id
                JOIN messages m ON m.id=s.message_id
                WHERE r.status!='active'"""
        ))
    if {"memories", "memory_context_usage"}.issubset(table_names):
        restricted.update(row[0] for row in connection.execute(
            """SELECT u.message_id FROM memory_context_usage u JOIN memories r ON r.id=u.memory_id
                JOIN messages m ON m.id=u.message_id
                WHERE r.status!='active'"""
        ))
    if "memory_processed_messages" in table_names:
        restricted.update(row[0] for row in connection.execute(
            """SELECT p.message_id FROM memory_processed_messages p JOIN messages m ON m.id=p.message_id
                WHERE p.processing_status='suppressed'"""
        ))
    excluded = _whole_turn_message_ids(connection, restricted)
    return [({"id": row[0], "role": row[1], "content": row[2]} if include_ids
             else {"role": row[1], "content": row[2]})
            for row in reversed(rows) if row[0] not in excluded]


def inherit_context_usage(connection, conversation_id: int, history_message_ids,
                          *, allow_cross_conversation=False) -> None:
    """Propagate memory provenance through the exact history sent to the model.

    The caller runs this inside the new turn's save transaction. A downstream
    paraphrase remains associated with the original reference even when a later
    request used recent history without retrieving that memory again.
    """
    ids = tuple(dict.fromkeys(history_message_ids))
    if not ids:
        return
    tables = {row[0] for row in connection.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    if "memory_context_usage" not in tables:
        return
    if not connection.in_transaction:
        raise ValueError("上下文来源继承必须在保存对话的事务中执行。")
    if any(type(item) is not int or item < 1 for item in ids):
        raise ValueError("无效的历史消息 ID。")
    memory_ids = set()
    for message_id in ids:
        row = connection.execute("SELECT conversation_id FROM messages WHERE id=?", (message_id,)).fetchone()
        if row is None or (not allow_cross_conversation and row[0] != conversation_id):
            raise ValueError("历史上下文消息必须属于当前会话。")
        if connection.execute(
            "SELECT 1 FROM memory_processed_messages WHERE message_id=? AND processing_status='suppressed'",
            (message_id,),
        ).fetchone():
            raise ValueError("历史上下文在请求期间已被修正或删除，本轮需要重试。")
        links = connection.execute(
            """SELECT r.id, r.status FROM memories r WHERE r.id IN (
                    SELECT memory_id FROM memory_context_usage WHERE message_id=?
                    UNION SELECT memory_id FROM memory_sources WHERE message_id=?)""",
            (message_id, message_id),
        )
        for memory_id, status in links:
            if status != "active":
                raise ValueError("历史关联记忆在请求期间已失效，本轮需要重试。")
            memory_ids.add(memory_id)
    messages = connection.execute(
        "SELECT id,role,position FROM messages WHERE conversation_id=? ORDER BY position DESC LIMIT 2",
        (conversation_id,),
    ).fetchall()
    if len(messages) != 2 or messages[0][1] != "assistant" or messages[1][1] != "user" or messages[0][2] != messages[1][2] + 1:
        raise ValueError("历史来源继承必须指向刚保存的完整轮。")
    if "conversation_context_usage" in tables:
        connection.executemany("INSERT OR IGNORE INTO conversation_context_usage VALUES(?,?)",
            ((source, message[0]) for source in ids for message in messages))
    connection.executemany(
        "INSERT OR IGNORE INTO memory_context_usage(memory_id,message_id,created_at) VALUES(?,?,?)",
        ((memory_id, message[0], _utc_timestamp()) for memory_id in memory_ids for message in messages),
    )


def _utc_timestamp() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="microseconds")


def _fingerprint(content: str, subject: str) -> str:
    return hashlib.sha256((subject + "\0" + normalize(content)).encode("utf-8")).hexdigest()


def _claim_fingerprint(claim_key: str, subject: str) -> str:
    return hashlib.sha256(("claim\0" + subject + "\0" + claim_key).encode("utf-8")).hexdigest()


def _message_hash(message: dict) -> str:
    fields = (str(message["id"]), str(message["conversation_id"]),
              message["role"], message["content"], message["created_at"])
    return hashlib.sha256("\0".join(fields).encode("utf-8")).hexdigest()


class MemoryStore:
    """Own its SQLite connection; use one instance per thread."""

    def __init__(self, db_path: str | Path):
        self.db_path = Path(db_path)
        if not self.db_path.is_file():
            raise ValueError("请先使用 ConversationStore 初始化聊天数据库。")
        self._connection = sqlite3.connect(self.db_path, timeout=10.0)
        self._connection.row_factory = sqlite3.Row
        self._connection.execute("PRAGMA foreign_keys = ON")
        self._connection.execute("PRAGMA secure_delete = ON")
        self.backup_path = None
        self.fts_enabled = False
        try:
            names = {row[0] for row in self._connection.execute(
                "SELECT name FROM sqlite_master WHERE type = 'table'"
            )}
            if not {"conversations", "messages"}.issubset(names):
                raise ValueError("现有数据库缺少 conversations/messages 表。")
            self._migrate(names)
            # A growth schema may predate a later enabling of v0.3 memory.
            # Install its privacy hooks on this same connection before any edit.
            from growth_store import ensure_growth_privacy_hooks
            ensure_growth_privacy_hooks(self._connection)
            self._connection.commit()
            from conversation_recall import initialize_recall_schema
            initialize_recall_schema(self)
            self.fts_enabled = self._connection.execute(
                "SELECT 1 FROM sqlite_master WHERE name = 'memory_search_fts'"
            ).fetchone() is not None
        except BaseException:
            self._connection.close()
            raise

    def _migrate(self, existing_tables: set[str]) -> None:
        version = 0
        if "memory_schema_migrations" in existing_tables:
            version = self._connection.execute(
                "SELECT COALESCE(MAX(version), 0) FROM memory_schema_migrations"
            ).fetchone()[0]
        if version > 1:
            raise ValueError("记忆数据库版本较新，请升级程序后再打开。")
        if version == 1:
            return
        # SQLite's backup API includes committed WAL data, unlike copying a file.
        backups = self.db_path.parent / "backups"
        backups.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        self.backup_path = backups / f"{self.db_path.stem}.pre-memory-v1.{stamp}.{uuid4().hex[:8]}.db"
        with closing(sqlite3.connect(self.backup_path)) as destination:
            self._connection.backup(destination)
        statements = [
            """CREATE TABLE IF NOT EXISTS memory_schema_migrations (
                version INTEGER PRIMARY KEY, applied_at TEXT NOT NULL)""",
            """CREATE TABLE IF NOT EXISTS memories (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                content TEXT NOT NULL CHECK(length(content) BETWEEN 1 AND 6000),
                normalized_content TEXT NOT NULL,
                memory_type TEXT NOT NULL CHECK(memory_type IN ('semantic','episodic')),
                subject TEXT NOT NULL CHECK(subject IN ('user','agent','other')),
                claim_key TEXT NOT NULL,
                evidence_kind TEXT NOT NULL CHECK(evidence_kind IN ('statement','observation','inference')),
                confidence REAL NOT NULL CHECK(confidence BETWEEN 0 AND 1),
                importance REAL NOT NULL CHECK(importance BETWEEN 0 AND 1),
                source_type TEXT NOT NULL CHECK(source_type IN ('conversation','manual','correction')),
                created_at TEXT NOT NULL, updated_at TEXT NOT NULL, event_time TEXT,
                status TEXT NOT NULL CHECK(status IN ('active','superseded','invalidated')),
                search_text TEXT NOT NULL)""",
            """CREATE INDEX IF NOT EXISTS memories_status_claim
                ON memories(status, subject, claim_key)""",
            """CREATE INDEX IF NOT EXISTS memories_normalized
                ON memories(subject, memory_type, normalized_content)""",
            """CREATE TABLE IF NOT EXISTS memory_sources (
                memory_id INTEGER NOT NULL REFERENCES memories(id) ON DELETE CASCADE,
                message_id INTEGER NOT NULL REFERENCES messages(id),
                quote TEXT NOT NULL, created_at TEXT NOT NULL,
                PRIMARY KEY(memory_id, message_id, quote))""",
            """CREATE INDEX IF NOT EXISTS memory_sources_message
                ON memory_sources(message_id)""",
            """CREATE TABLE IF NOT EXISTS memory_context_usage (
                memory_id INTEGER NOT NULL REFERENCES memories(id) ON DELETE CASCADE,
                message_id INTEGER NOT NULL REFERENCES messages(id),
                created_at TEXT NOT NULL, PRIMARY KEY(memory_id, message_id))""",
            """CREATE INDEX IF NOT EXISTS memory_context_usage_message
                ON memory_context_usage(message_id)""",
            """CREATE TABLE IF NOT EXISTS memory_relations (
                from_memory_id INTEGER NOT NULL REFERENCES memories(id) ON DELETE CASCADE,
                to_memory_id INTEGER NOT NULL REFERENCES memories(id) ON DELETE CASCADE,
                relation_type TEXT NOT NULL CHECK(relation_type IN ('supersedes','related','contradicts')),
                created_at TEXT NOT NULL,
                PRIMARY KEY(from_memory_id, to_memory_id, relation_type),
                CHECK(from_memory_id != to_memory_id))""",
            """CREATE TABLE IF NOT EXISTS memory_extraction_batches (
                batch_key TEXT PRIMARY KEY, created_at TEXT NOT NULL,
                message_count INTEGER NOT NULL CHECK(message_count >= 0))""",
            """CREATE TABLE IF NOT EXISTS memory_processed_messages (
                message_id INTEGER PRIMARY KEY REFERENCES messages(id),
                message_hash TEXT NOT NULL,
                processing_status TEXT NOT NULL CHECK(processing_status IN ('processed','suppressed','skipped')),
                batch_key TEXT REFERENCES memory_extraction_batches(batch_key),
                processed_at TEXT NOT NULL)""",
            """CREATE TABLE IF NOT EXISTS memory_tombstones (
                fingerprint TEXT PRIMARY KEY, created_at TEXT NOT NULL,
                reason TEXT NOT NULL CHECK(reason IN ('forgotten','corrected','purged')))""",
            """CREATE TABLE IF NOT EXISTS memory_search_terms (
                memory_id INTEGER NOT NULL REFERENCES memories(id) ON DELETE CASCADE,
                term TEXT NOT NULL, PRIMARY KEY(memory_id, term))""",
            """CREATE INDEX IF NOT EXISTS memory_search_terms_term
                ON memory_search_terms(term)""",
        ]
        with self._connection:
            self._connection.execute("BEGIN IMMEDIATE")
            for statement in statements:
                self._connection.execute(statement)
            try:
                self._connection.execute(
                    "CREATE VIRTUAL TABLE IF NOT EXISTS memory_search_fts USING fts5(memory_id UNINDEXED, search_text)"
                )
            except sqlite3.OperationalError as error:
                if "no such module" not in str(error).lower():
                    raise
            self._connection.execute(
                "INSERT OR IGNORE INTO memory_schema_migrations(version, applied_at) VALUES(1, ?)",
                (_utc_timestamp(),),
            )

    @staticmethod
    def _limit(value: int, name: str, maximum: int = 500) -> int:
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise ValueError(f"{name} 必须是非负整数。")
        return min(value, maximum)

    def _enrich(self, row) -> dict:
        memory = dict(row)
        memory.pop("search_text", None)
        memory.pop("normalized_content", None)
        memory["sources"] = [dict(source) for source in self._connection.execute(
            """SELECT s.message_id, s.quote, s.created_at, m.conversation_id, m.role,
                      'conversation' AS source_type
                FROM memory_sources s JOIN messages m ON m.id = s.message_id
                WHERE s.memory_id = ? ORDER BY s.message_id, s.quote""", (memory["id"],)
        )]
        memory["source_message_ids"] = tuple(dict.fromkeys(
            source["message_id"] for source in memory["sources"]
        ))
        memory["relations"] = [dict(relation) for relation in self._connection.execute(
            """SELECT from_memory_id, to_memory_id, relation_type, created_at
                FROM memory_relations WHERE from_memory_id = ? OR to_memory_id = ?
                ORDER BY created_at""", (memory["id"], memory["id"])
        )]
        return memory

    def list_memories(self, limit=50, offset=0, include_inactive=False) -> list[dict]:
        limit = self._limit(limit, "limit")
        offset = self._limit(offset, "offset", 2**31 - 1)
        where = "" if include_inactive else "WHERE status = 'active'"
        rows = self._connection.execute(
            f"SELECT * FROM memories {where} ORDER BY id DESC LIMIT ? OFFSET ?", (limit, offset)
        )
        return [self._enrich(row) for row in rows]

    def get_memory(self, memory_id: int) -> dict | None:
        row = self._connection.execute("SELECT * FROM memories WHERE id = ?", (memory_id,)).fetchone()
        return self._enrich(row) if row is not None else None

    def excluded_context_message_ids(self, conversation_id: int) -> set[int]:
        """Keep corrected/forgotten evidence out of the recent chat context too."""
        rows = self._connection.execute(
            """SELECT DISTINCT s.message_id FROM memory_sources s
                JOIN memories r ON r.id=s.memory_id JOIN messages m ON m.id=s.message_id
                WHERE m.conversation_id=? AND r.status!='active'
                UNION SELECT u.message_id FROM memory_context_usage u
                JOIN memories r ON r.id=u.memory_id JOIN messages m ON m.id=u.message_id
                WHERE m.conversation_id=? AND r.status!='active'
                UNION SELECT p.message_id FROM memory_processed_messages p
                JOIN messages m ON m.id=p.message_id
                WHERE m.conversation_id=? AND p.processing_status='suppressed'""",
            (conversation_id, conversation_id, conversation_id),
        )
        return self._whole_turn_ids(row[0] for row in rows)

    def load_safe_chat_messages(self, conversation_id: int, limit: int | None = None) -> list[dict]:
        """Take the existing recent window, then omit whole restricted turns.

        This deliberately does not refill the window with more distant messages.
        Original message bodies remain available in the database unless purged.
        """
        if limit is not None:
            limit = self._limit(limit, "limit", 10000)
        if limit == 0:
            return []
        return filter_chat_messages(self._connection, conversation_id, limit)

    def record_context_usage(self, memory_ids, conversation_id: int, connection=None) -> None:
        """Associate the latest saved whole turn with actually injected memories.

        Passing ConversationStore's transaction connection makes saving a turn
        and its provenance atomic; no commit is issued on that connection.
        """
        ids = tuple(dict.fromkeys(memory_ids))
        if not ids:
            return
        if len(ids) > 50 or any(type(item) is not int or item < 1 for item in ids):
            raise ValueError("无效的上下文记忆 ID。")

        def write_links(target):
            messages = target.execute(
                "SELECT id, role, position FROM messages WHERE conversation_id=? ORDER BY position DESC LIMIT 2",
                (conversation_id,),
            ).fetchall()
            if len(messages) != 2 or messages[0][1] != "assistant" or messages[1][1] != "user" or messages[0][2] != messages[1][2] + 1:
                raise ValueError("上下文关联必须指向刚保存的完整轮。")
            for memory_id in ids:
                row = target.execute("SELECT status FROM memories WHERE id=?", (memory_id,)).fetchone()
                if row is None or row[0] != "active":
                    raise ValueError("注入的记忆已删除或更改，本轮需要重试。")
                target.executemany(
                    "INSERT OR IGNORE INTO memory_context_usage(memory_id,message_id,created_at) VALUES(?,?,?)",
                    ((memory_id, message[0], _utc_timestamp()) for message in messages),
                )
        if connection is not None:
            if not connection.in_transaction:
                raise ValueError("外部连接必须处于保存对话的事务中。")
            write_links(connection)
        else:
            with self._connection:
                self._connection.execute("BEGIN IMMEDIATE")
                write_links(self._connection)

    def _index(self, memory_id: int) -> None:
        self._connection.execute("DELETE FROM memory_search_terms WHERE memory_id = ?", (memory_id,))
        if self.fts_enabled:
            self._connection.execute("DELETE FROM memory_search_fts WHERE memory_id = ?", (memory_id,))
        row = self._connection.execute(
            "SELECT status, search_text FROM memories WHERE id = ?", (memory_id,)
        ).fetchone()
        if row is None or row["status"] != "active":
            return
        self._connection.executemany(
            "INSERT INTO memory_search_terms(memory_id, term) VALUES(?, ?)",
            ((memory_id, term) for term in row["search_text"].split()),
        )
        if self.fts_enabled:
            self._connection.execute(
                "INSERT INTO memory_search_fts(memory_id, search_text) VALUES(?, ?)",
                (memory_id, row["search_text"]),
            )

    def _insert(self, candidate: dict, source_type: str) -> int:
        stamp = _utc_timestamp()
        cursor = self._connection.execute(
            """INSERT INTO memories(content, normalized_content, memory_type, subject,
                claim_key, evidence_kind, confidence, importance, source_type,
                created_at, updated_at, event_time, status, search_text)
                VALUES(?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'active', ?)""",
            (candidate["content"].strip(), normalize(candidate["content"]),
             candidate["memory_type"], candidate["subject"], candidate["claim_key"],
             candidate["evidence_kind"], candidate["confidence"], candidate["importance"],
             source_type, stamp, stamp, candidate.get("event_time"),
             " ".join(terms(candidate["content"]))),
        )
        self._index(cursor.lastrowid)
        return cursor.lastrowid

    @staticmethod
    def _validate_content(content: str) -> str:
        if not isinstance(content, str) or not normalize(content) or len(content.strip()) > MAX_MEMORY_CHARS:
            raise ValueError("记忆内容必须非空且不超过 6000 字符。")
        return content.strip()

    def add_manual(self, content, memory_type="semantic", subject="user") -> dict:
        content = self._validate_content(content)
        if memory_type not in {"semantic", "episodic"} or subject not in {"user", "agent", "other"}:
            raise ValueError("无效的记忆类型或主体。")
        candidate = dict(content=content, memory_type=memory_type, subject=subject,
                         claim_key="manual:" + _fingerprint(content, subject),
                         evidence_kind="statement", confidence=1.0, importance=0.8)
        with self._connection:
            self._connection.execute("BEGIN IMMEDIATE")
            row = self._connection.execute(
                """SELECT id FROM memories WHERE status = 'active' AND subject = ?
                    AND memory_type = ? AND normalized_content = ? LIMIT 1""",
                (subject, memory_type, normalize(content)),
            ).fetchone()
            # An explicit manual save can restore previously forgotten knowledge.
            self._connection.execute("DELETE FROM memory_tombstones WHERE fingerprint = ?",
                                     (_fingerprint(content, subject),))
            memory_id = row["id"] if row else self._insert(candidate, "manual")
        return self.get_memory(memory_id)

    def _tombstone(self, row, reason: str) -> None:
        stamp = _utc_timestamp()
        self._connection.executemany(
            """INSERT INTO memory_tombstones(fingerprint, created_at, reason) VALUES(?, ?, ?)
                ON CONFLICT(fingerprint) DO UPDATE SET reason=excluded.reason, created_at=excluded.created_at""",
            ((_fingerprint(row["content"], row["subject"]), stamp, reason),
             (_claim_fingerprint(row["claim_key"], row["subject"]), stamp, reason)),
        )

    def _whole_turn_ids(self, message_ids) -> set[int]:
        return _whole_turn_message_ids(self._connection, message_ids)

    def _memory_message_ids(self, memory_id: int) -> set[int]:
        message_ids = {row[0] for row in self._connection.execute(
            """SELECT message_id FROM memory_sources WHERE memory_id=?
                UNION SELECT message_id FROM memory_context_usage WHERE memory_id=?""",
            (memory_id, memory_id),
        )}
        names = {row[0] for row in self._connection.execute(
            "SELECT name FROM sqlite_master WHERE type='table'")}
        if not {"growth_sources", "growth_context_usage", "growth_claim_memories"}.issubset(names):
            return message_ids
        # A reflection is another route by which a remembered fact can affect
        # later dialogue. Its descendants participate in the same v0.3 deletion
        # closure, including when a model omitted the optional memory ID.
        pending_messages = self._whole_turn_ids(message_ids)
        pending_claims = {row[0] for row in self._connection.execute(
            "SELECT claim_id FROM growth_claim_memories WHERE memory_id=?", (memory_id,))}
        seen_messages, seen_claims = set(), set()
        while pending_messages or pending_claims:
            while pending_messages:
                message_id = pending_messages.pop()
                if message_id in seen_messages:
                    continue
                seen_messages.add(message_id)
                message_ids.add(message_id)
                pending_claims.update(row[0] for row in self._connection.execute(
                    "SELECT claim_id FROM growth_sources WHERE message_id=?", (message_id,))
                    if row[0] not in seen_claims)
            while pending_claims:
                claim_id = pending_claims.pop()
                if claim_id in seen_claims:
                    continue
                seen_claims.add(claim_id)
                descendants = {row[0] for row in self._connection.execute(
                    "SELECT message_id FROM growth_context_usage WHERE claim_id=?", (claim_id,))}
                pending_messages.update(self._whole_turn_ids(descendants) - seen_messages)
        return message_ids

    def _invalidate_dependents(self, seed_ids, protected_ids=(), reason="corrected") -> set[int]:
        """Disable paraphrased derivatives and their downstream usage atomically.

        Shared evidence is treated conservatively: a whole affected conversation
        turn and memories derived from it stop being used. Explicit replacement
        versions supplied by the same operation are protected from this closure.
        """
        seeds = set(seed_ids)
        protected = set(protected_ids)
        memory_ids = seeds - protected
        turn_ids = set()
        while True:
            old_sizes = len(memory_ids), len(turn_ids)
            for memory_id in tuple(memory_ids):
                turn_ids.update(self._whole_turn_ids(self._memory_message_ids(memory_id)))
            for message_id in tuple(turn_ids):
                memory_ids.update(row[0] for row in self._connection.execute(
                    "SELECT memory_id FROM memory_sources WHERE message_id=?", (message_id,)
                ) if row[0] not in protected)
            if old_sizes == (len(memory_ids), len(turn_ids)):
                break
        for memory_id in memory_ids - seeds:
            memory = self._connection.execute("SELECT * FROM memories WHERE id=?", (memory_id,)).fetchone()
            if memory is None:
                continue
            self._tombstone(memory, reason)
            if memory["status"] == "active":
                self._connection.execute(
                    "UPDATE memories SET status='invalidated', updated_at=? WHERE id=?",
                    (_utc_timestamp(), memory_id),
                )
            self._index(memory_id)
        self._suppress(turn_ids)
        return turn_ids

    def _suppress(self, message_ids, status="suppressed") -> None:
        for message_id in message_ids:
            row = self._connection.execute("SELECT * FROM messages WHERE id = ?", (message_id,)).fetchone()
            if row:
                self._connection.execute(
                    """INSERT INTO memory_processed_messages(message_id, message_hash,
                        processing_status, batch_key, processed_at) VALUES(?, ?, ?, NULL, ?)
                        ON CONFLICT(message_id) DO UPDATE SET processing_status=excluded.processing_status,
                        message_hash=excluded.message_hash, batch_key=NULL, processed_at=excluded.processed_at""",
                    (message_id, _message_hash(dict(row)), status, _utc_timestamp()),
                )

    def correct_memory(self, memory_id: int, content: str) -> dict:
        content = self._validate_content(content)
        with self._connection:
            self._connection.execute("BEGIN IMMEDIATE")
            old = self._connection.execute("SELECT * FROM memories WHERE id = ?", (memory_id,)).fetchone()
            if old is None:
                raise ValueError("指定记忆不存在。")
            if old["status"] != "active":
                raise ValueError("只能修正当前有效的记忆。")
            candidate = dict(content=content, memory_type=old["memory_type"], subject=old["subject"],
                             claim_key=old["claim_key"], evidence_kind="statement", confidence=1.0,
                             importance=old["importance"], event_time=None)
            new_id = self._insert(candidate, "correction")
            self._connection.execute(
                "UPDATE memories SET status='superseded', updated_at=? WHERE id=?",
                (_utc_timestamp(), memory_id),
            )
            self._index(memory_id)
            self._tombstone(old, "corrected")
            self._connection.execute(
                "INSERT INTO memory_relations VALUES(?, ?, 'supersedes', ?)",
                (new_id, memory_id, _utc_timestamp()),
            )
            self._invalidate_dependents({memory_id}, protected_ids={new_id}, reason="corrected")
        return self.get_memory(new_id)

    def forget_memory(self, memory_id: int, purge=False) -> bool:
        with self._connection:
            self._connection.execute("BEGIN IMMEDIATE")
            target = self._connection.execute("SELECT * FROM memories WHERE id = ?", (memory_id,)).fetchone()
            if target is None:
                return False
            source_ids = self._memory_message_ids(memory_id)
            turn_ids = self._whole_turn_ids(source_ids)
            if not purge:
                self._tombstone(target, "forgotten")
                self._connection.execute(
                    "UPDATE memories SET status='invalidated', updated_at=? WHERE id=?",
                    (_utc_timestamp(), memory_id),
                )
                self._index(memory_id)
                self._invalidate_dependents({memory_id}, reason="forgotten")
                return True
            # Purge all linked versions and memories sharing evidence. Repeating
            # the closure also catches other turns quoting the same stored memory.
            memory_ids = {memory_id}
            while True:
                old_sizes = (len(memory_ids), len(turn_ids))
                for current_id in tuple(memory_ids):
                    for relation in self._connection.execute(
                        """SELECT from_memory_id, to_memory_id FROM memory_relations
                            WHERE relation_type = 'supersedes' AND (from_memory_id=? OR to_memory_id=?)""",
                        (current_id, current_id),
                    ):
                        memory_ids.update(relation)
                    ids = self._memory_message_ids(current_id)
                    turn_ids.update(self._whole_turn_ids(ids))
                for message_id in tuple(turn_ids):
                    memory_ids.update(row[0] for row in self._connection.execute(
                        "SELECT memory_id FROM memory_sources WHERE message_id=?", (message_id,)
                    ))
                if old_sizes == (len(memory_ids), len(turn_ids)):
                    break
            for current_id in memory_ids:
                row = self._connection.execute("SELECT * FROM memories WHERE id=?", (current_id,)).fetchone()
                if row:
                    self._tombstone(row, "purged")
                    self._connection.execute("DELETE FROM memory_search_terms WHERE memory_id=?", (current_id,))
                    if self.fts_enabled:
                        self._connection.execute("DELETE FROM memory_search_fts WHERE memory_id=?", (current_id,))
                    self._connection.execute("DELETE FROM memories WHERE id=?", (current_id,))
            self._connection.executemany("UPDATE messages SET content=? WHERE id=?",
                                         ((DELETED_MESSAGE, item) for item in turn_ids))
            self._connection.executemany("DELETE FROM memory_context_usage WHERE message_id=?",
                                         ((item,) for item in turn_ids))
            self._suppress(turn_ids)
        # SQLite logical deletion does not erase prior backups, snapshots or OS
        # storage copies. This only scrubs free pages/WAL in the current database.
        if self.fts_enabled:
            with self._connection:
                self._connection.execute("INSERT INTO memory_search_fts(memory_search_fts) VALUES('rebuild')")
        self._connection.execute("PRAGMA wal_checkpoint(TRUNCATE)")
        self._connection.execute("VACUUM")
        self._connection.execute("PRAGMA wal_checkpoint(TRUNCATE)")
        return True

    def _pending_turns(self):
        rows = self._connection.execute(
            """SELECT u.id AS user_id, a.id AS assistant_id,
                       length(u.content) + length(a.content) AS char_count
                FROM messages u JOIN messages a
                  ON a.conversation_id=u.conversation_id AND a.position=u.position+1
                LEFT JOIN memory_processed_messages pu ON pu.message_id=u.id
                LEFT JOIN memory_processed_messages pa ON pa.message_id=a.id
                WHERE u.role='user' AND a.role='assistant'
                  AND pu.message_id IS NULL AND pa.message_id IS NULL
                  AND NOT EXISTS(SELECT 1 FROM memory_sources s JOIN memories r ON r.id=s.memory_id
                      WHERE s.message_id IN(u.id,a.id) AND r.status!='active')
                  AND NOT EXISTS(SELECT 1 FROM memory_context_usage x JOIN memories r ON r.id=x.memory_id
                      WHERE x.message_id IN(u.id,a.id) AND r.status!='active')
                ORDER BY u.id"""
        )
        from research.growth_causality.unified_life_provenance import conversation_maintenance_excluded_ids
        excluded = conversation_maintenance_excluded_ids(self._connection)
        return [row for row in rows if row['user_id'] not in excluded and row['assistant_id'] not in excluded]

    def pending_turn_count(self) -> int:
        return len(self._pending_turns())

    def pending_messages(self, max_turns=8, max_chars=24000) -> list[dict]:
        max_turns = self._limit(max_turns, "max_turns", 100)
        max_chars = self._limit(max_chars, "max_chars", 200000)
        if not max_turns or not max_chars:
            return []
        selected = []
        used = 0
        turns = self._pending_turns()
        for turn in turns:
            if turn["char_count"] > max_chars:
                # An oversized pair cannot block every later extraction forever.
                with self._connection:
                    self._suppress({turn["user_id"], turn["assistant_id"]}, "skipped")
                continue
            if used + turn["char_count"] > max_chars or len(selected) // 2 >= max_turns:
                break
            ids = (turn["user_id"], turn["assistant_id"])
            for message_id in ids:
                row = self._connection.execute(
                    "SELECT id, conversation_id, role, content, created_at FROM messages WHERE id=?",
                    (message_id,),
                ).fetchone()
                selected.append(dict(row))
            used += turn["char_count"]
        return selected

    def is_processed(self, ids) -> bool:
        ids = tuple(ids)
        if not ids:
            return False
        return all(self._connection.execute(
            "SELECT 1 FROM memory_processed_messages WHERE message_id=?", (message_id,)
        ).fetchone() is not None for message_id in ids)

    def search_candidates(self, query: str, limit=50) -> list[dict]:
        limit = self._limit(limit, "limit", 200)
        query_terms = terms(query)[:80]
        if not query_terms or not limit:
            return []
        marks = ",".join("?" for _ in query_terms)
        if self.fts_enabled:
            expression = " OR ".join('"' + term.replace('"', '""') + '"' for term in query_terms)
            rows = self._connection.execute(
                """SELECT m.* FROM memory_search_fts f JOIN memories m ON m.id=f.memory_id
                    WHERE memory_search_fts MATCH ? AND m.status='active'
                    ORDER BY bm25(memory_search_fts), m.importance DESC LIMIT ?""",
                (expression, limit),
            ).fetchall()
        else:
            rows = self._connection.execute(
                f"""SELECT m.*, COUNT(t.term) AS match_count FROM memories m
                    JOIN memory_search_terms t ON t.memory_id=m.id
                    WHERE m.status='active' AND t.term IN ({marks})
                    GROUP BY m.id ORDER BY match_count DESC, importance DESC LIMIT ?""",
                (*query_terms, limit),
            ).fetchall()
        result = []
        query_set = set(query_terms)
        for row in rows:
            item = self._enrich(row)
            matched = query_set.intersection(row["search_text"].split())
            item["matched_terms"] = tuple(sorted(matched))
            item["lexical_score"] = len(matched) / len(query_terms)
            item.pop("match_count", None)
            result.append(item)
        return result

    def candidates_for_extraction(self, messages, limit=20, max_chars=6000) -> list[dict]:
        query = " ".join(message["content"] for message in messages if message["role"] == "user")
        candidates = self.search_candidates(query[:24000], limit=limit)
        result = []
        used = 0
        for memory in candidates:
            if used + len(memory["content"]) > max_chars:
                continue
            result.append(memory)
            used += len(memory["content"])
        return result

    @staticmethod
    def _candidate_dict(candidate) -> dict:
        fields = ("content", "memory_type", "subject", "claim_key", "evidence_kind", "confidence",
                  "importance", "source_message_ids", "source_quotes", "event_time", "supersedes_id")
        if isinstance(candidate, dict):
            return {field: candidate.get(field) for field in fields}
        return {field: getattr(candidate, field, None) for field in fields}

    def _validate_candidate(self, candidate: dict, source_messages: dict[int, dict], source_authority=None) -> None:
        candidate["content"] = self._validate_content(candidate["content"])
        if candidate["memory_type"] not in {"semantic", "episodic"}:
            raise ValueError("无效的记忆类型。")
        if candidate["subject"] not in {"user", "agent", "other"}:
            raise ValueError("无效的记忆主体。")
        if candidate["evidence_kind"] not in {"statement", "observation", "inference"}:
            raise ValueError("无效的证据类型。")
        if not isinstance(candidate["claim_key"], str) or not candidate["claim_key"].strip() or len(candidate["claim_key"]) > 200:
            raise ValueError("无效的 claim_key。")
        for field in ("confidence", "importance"):
            value = candidate[field]
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or not 0 <= value <= 1:
                raise ValueError(f"无效的 {field}。")
        ids = candidate["source_message_ids"]
        quotes = candidate["source_quotes"]
        if not isinstance(ids, (list, tuple)) or not ids or not isinstance(quotes, (list, tuple)) or len(ids) != len(quotes):
            raise ValueError("记忆必须含有对应的来源消息和原文引用。")
        for message_id, quote in zip(ids, quotes):
            if isinstance(message_id, bool) or not isinstance(message_id, int) or message_id not in source_messages:
                raise ValueError("记忆来源只能使用当前批次中的真实消息。")
            if not isinstance(quote, str) or not quote.strip() or quote not in source_messages[message_id]["content"]:
                raise ValueError("记忆引用必须是来源消息中的原文。")
        if candidate["evidence_kind"] == "statement" and not all(
            source_messages[item]["role"] == "user" for item in ids
        ):
            raise ValueError("Agent 生成的内容不能被自动保存为直接事实。")
        if candidate["subject"] == "agent":
            if source_authority is None:
                raise ValueError("当前无工具审计来源，自动提取不能核实 Agent 经历。")
            source_authority.validate_agent_candidate(candidate, source_messages)
        if all(source_messages[item]["role"] == "assistant" for item in ids) and candidate["evidence_kind"] != "inference":
            raise ValueError("只有 assistant 输出支持的内容必须保留推测标记。")
        if candidate["evidence_kind"] == "inference":
            candidate["confidence"] = min(candidate["confidence"], 0.5)
        event_time = candidate.get("event_time")
        if event_time is not None:
            if not isinstance(event_time, str):
                raise ValueError("event_time 必须是 ISO 日期或时间。")
            try:
                parsed = datetime.fromisoformat(event_time.replace("Z", "+00:00"))
            except ValueError:
                raise ValueError("event_time 必须是 ISO 日期或时间。") from None
            if len(event_time) > 10:
                if parsed.tzinfo is None:
                    raise ValueError("event_time 时间必须含时区。")
                candidate["event_time"] = parsed.astimezone(timezone.utc).isoformat()

    @staticmethod
    def _time_order(timestamp: str, message_id: int = 0) -> tuple[float, int]:
        parsed = datetime.fromisoformat(timestamp.replace("Z", "+00:00"))
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=timezone.utc)
        return parsed.timestamp(), message_id

    def _candidate_evidence_time(self, candidate: dict, messages: dict[int, dict]) -> tuple[float, int]:
        sources = [messages[item] for item in candidate["source_message_ids"]]
        user_sources = [source for source in sources if source["role"] == "user"]
        return max(self._time_order(source["created_at"], source["id"])
                   for source in (user_sources or sources))

    def _memory_evidence_time(self, memory) -> tuple[float, int]:
        if memory["source_type"] in {"manual", "correction"}:
            return self._time_order(memory["updated_at"], 2**63 - 1)
        sources = list(self._connection.execute(
            """SELECT m.id, m.role, m.created_at FROM memory_sources s
                JOIN messages m ON m.id=s.message_id WHERE s.memory_id=?""", (memory["id"],)
        ))
        user_sources = [source for source in sources if source["role"] == "user"]
        if not sources:
            return self._time_order(memory["created_at"])
        return max(self._time_order(source["created_at"], source["id"])
                   for source in (user_sources or sources))

    def apply_extraction(self, messages, candidates, batch_key, *, source_authority=None) -> dict:
        if not isinstance(batch_key, str) or not batch_key or len(batch_key) > 200:
            raise ValueError("batch_key 必须是非空短字符串。")
        messages = list(messages)
        candidate_dicts = [self._candidate_dict(candidate) for candidate in candidates]
        if len(messages) > 200 or len(candidate_dicts) > 40:
            raise ValueError("提取批次过大。")
        result = {"created": 0, "deduplicated": 0, "updated": 0, "skipped": 0,
                  "processed_messages": 0, "already_processed": False, "memory_ids": []}
        with self._connection:
            self._connection.execute("BEGIN IMMEDIATE")
            if source_authority is not None:
                raise ValueError("External social batches are unavailable in the standalone edition.")
            if self._connection.execute(
                "SELECT 1 FROM memory_extraction_batches WHERE batch_key=?", (batch_key,)
            ).fetchone():
                result["already_processed"] = True
                return result
            if not messages or len(messages) % 2:
                raise ValueError("提取批次必须包含完整对话轮。")
            message_lookup = {}
            for index, message in enumerate(messages):
                stored = self._connection.execute("SELECT * FROM messages WHERE id=?", (message["id"],)).fetchone()
                if stored is None or any(stored[field] != message[field] for field in
                                         ("id", "conversation_id", "role", "content", "created_at")):
                    raise ValueError("提取期间原始消息已被修改或删除，请重新读取。")
                if message["id"] in message_lookup:
                    raise ValueError("提取批次包含重复来源消息。")
                message_lookup[message["id"]] = dict(stored)
                if index % 2 == 0:
                    if stored["role"] != "user":
                        raise ValueError("提取批次必须以用户消息开始每一轮。")
                else:
                    user = message_lookup[messages[index - 1]["id"]]
                    if stored["role"] != "assistant" or stored["conversation_id"] != user["conversation_id"] or stored["position"] != user["position"] + 1:
                        raise ValueError("来源消息不是完整相邻对话轮。")
            processed = [self._connection.execute(
                "SELECT 1 FROM memory_processed_messages WHERE message_id=?", (message_id,)
            ).fetchone() is not None for message_id in message_lookup]
            if any(processed):
                if all(processed):
                    result["already_processed"] = True
                    return result
                raise ValueError("提取批次含有已处理或已禁止提取的消息。")
            for candidate in candidate_dicts:
                self._validate_candidate(candidate, message_lookup, source_authority)
            candidate_dicts.sort(key=lambda item: self._candidate_evidence_time(item, message_lookup))
            # Snapshot pre-batch deletion boundaries. Tombstones produced by a
            # version change in this same batch must not hide its later, explicit
            # replacements, whose source timestamps precede consolidation time.
            deletion_boundaries = {}
            for candidate in candidate_dicts:
                fingerprints = (
                    _fingerprint(candidate["content"], candidate["subject"]),
                    _claim_fingerprint(candidate["claim_key"], candidate["subject"]),
                )
                boundaries = [self._connection.execute(
                    "SELECT created_at FROM memory_tombstones WHERE fingerprint=?", (fingerprint,)
                ).fetchone() for fingerprint in fingerprints]
                boundaries = [self._time_order(row[0], 2**63 - 1) for row in boundaries if row is not None]
                deletion_boundaries[id(candidate)] = max(boundaries) if boundaries else None
            # Existing update targets must have been relevant to this exact batch,
            # rather than accepting arbitrary IDs invented by the model.
            provided_ids = {item["id"] for item in self.candidates_for_extraction(messages)}
            self._connection.execute(
                "INSERT INTO memory_extraction_batches VALUES(?, ?, ?)",
                (batch_key, _utc_timestamp(), len(messages)),
            )
            batch_current = {}
            suppress_after_commit = set()
            superseded_ids = set()
            for candidate in candidate_dicts:
                candidate_time = self._candidate_evidence_time(candidate, message_lookup)
                boundary = deletion_boundaries[id(candidate)]
                if boundary is not None and (
                    candidate["evidence_kind"] != "statement" or candidate_time <= boundary
                ):
                    result["skipped"] += 1
                    suppress_after_commit.update(self._whole_turn_ids(candidate["source_message_ids"]))
                    continue
                same = self._connection.execute(
                    """SELECT * FROM memories WHERE subject=? AND memory_type=? AND normalized_content=?
                        ORDER BY CASE status WHEN 'active' THEN 0 ELSE 1 END, id DESC LIMIT 1""",
                    (candidate["subject"], candidate["memory_type"], normalize(candidate["content"])),
                ).fetchone()
                # A later explicit return to a former state is a new temporal
                # version, never a reactivation of its old, processed evidence.
                if same is not None and same["status"] != "active":
                    same = None
                claim = (candidate["subject"], candidate["claim_key"])
                peers = list(self._connection.execute(
                    """SELECT * FROM memories WHERE subject=? AND claim_key=?
                        AND memory_type='semantic' AND status='active' LIMIT 100""", claim
                )) if candidate["memory_type"] == "semantic" else []
                newer_current = any(
                    peer["normalized_content"] != normalize(candidate["content"])
                    and self._memory_evidence_time(peer) > candidate_time
                    and (peer["source_type"] in {"manual", "correction"}
                         or (peer["evidence_kind"] == "statement" and candidate["evidence_kind"] == "statement"))
                    for peer in peers
                )
                if newer_current:
                    # Historical backlog cannot undo a later manual correction
                    # or reintroduce its outdated raw messages through history.
                    result["skipped"] += 1
                    suppress_after_commit.update(self._whole_turn_ids(candidate["source_message_ids"]))
                    continue
                old_id = candidate.get("supersedes_id")
                implicit_batch_update = False
                if old_id is None and candidate["memory_type"] == "semantic" and candidate["evidence_kind"] == "statement" and claim in batch_current:
                    old_id = batch_current[claim]
                    implicit_batch_update = True
                if old_id is not None:
                    if isinstance(old_id, bool) or not isinstance(old_id, int) or (old_id not in provided_ids and not implicit_batch_update):
                        raise ValueError("更新目标必须是当前批次提供的候选记忆。")
                    old = self._connection.execute("SELECT * FROM memories WHERE id=?", (old_id,)).fetchone()
                    if old is not None and old["status"] == "superseded" and claim in batch_current:
                        # Several changes in one model response may all point to
                        # the same pre-batch version. Advance along this batch's
                        # own validated version chain instead of losing the batch.
                        old_id = batch_current[claim]
                        old = self._connection.execute("SELECT * FROM memories WHERE id=?", (old_id,)).fetchone()
                    if candidate["memory_type"] != "semantic" or candidate["evidence_kind"] != "statement" or old["status"] != "active" or old["subject"] != candidate["subject"] or old["memory_type"] != "semantic" or old["claim_key"] != candidate["claim_key"]:
                        raise ValueError("只有同一主体同一语义属性的明确用户陈述可以更新当前记忆。")
                    if self._memory_evidence_time(old) > candidate_time:
                        result["skipped"] += 1
                        suppress_after_commit.update(self._whole_turn_ids(candidate["source_message_ids"]))
                        continue
                if same is not None:
                    memory_id = same["id"]
                    result["deduplicated"] += 1
                    if same["source_type"] == "conversation":
                        # A real later user confirmation can strengthen the same
                        # content; assistant speculation never weakens or promotes
                        # a direct statement by itself.
                        promote = candidate["evidence_kind"] == "statement" and same["evidence_kind"] != "statement"
                        if promote or same["evidence_kind"] == candidate["evidence_kind"]:
                            self._connection.execute(
                                """UPDATE memories SET evidence_kind=?, confidence=?, importance=?,
                                    updated_at=? WHERE id=?""",
                                (candidate["evidence_kind"] if promote else same["evidence_kind"],
                                 candidate["confidence"] if promote else max(same["confidence"], candidate["confidence"]),
                                 max(same["importance"], candidate["importance"]), _utc_timestamp(), memory_id),
                            )
                else:
                    memory_id = self._insert(candidate, "conversation")
                    result["created"] += 1
                    if old_id is None:
                        # Preserve conflicting uncertain beliefs without allowing
                        # an inference to evict direct evidence.
                        peers = self._connection.execute(
                            """SELECT id FROM memories WHERE subject=? AND claim_key=?
                                AND memory_type='semantic' AND status='active' AND id!=? LIMIT 20""",
                            (candidate["subject"], candidate["claim_key"], memory_id),
                        ).fetchall() if candidate["memory_type"] == "semantic" else []
                        for peer in peers:
                            self._connection.execute(
                                "INSERT OR IGNORE INTO memory_relations VALUES(?, ?, 'contradicts', ?)",
                                (memory_id, peer["id"], _utc_timestamp()),
                            )
                if old_id is not None and old_id != memory_id:
                    self._connection.execute(
                        "UPDATE memories SET status='superseded', updated_at=? WHERE id=?",
                        (_utc_timestamp(), old_id),
                    )
                    self._index(old_id)
                    superseded_ids.add(old_id)
                    self._connection.execute(
                        "INSERT OR IGNORE INTO memory_relations VALUES(?, ?, 'supersedes', ?)",
                        (memory_id, old_id, _utc_timestamp()),
                    )
                    result["updated"] += 1
                for message_id, quote in zip(candidate["source_message_ids"], candidate["source_quotes"]):
                    self._connection.execute(
                        "INSERT OR IGNORE INTO memory_sources VALUES(?, ?, ?, ?)",
                        (memory_id, message_id, quote, _utc_timestamp()),
                    )
                if candidate["memory_type"] == "semantic" and candidate["evidence_kind"] == "statement":
                    batch_current[claim] = memory_id
                result["memory_ids"].append(memory_id)
            for message in messages:
                self._connection.execute(
                    "INSERT INTO memory_processed_messages VALUES(?, ?, 'processed', ?, ?)",
                    (message["id"], _message_hash(message), batch_key, _utc_timestamp()),
                )
            self._suppress(suppress_after_commit)
            if superseded_ids:
                protected = {memory_id for memory_id in result["memory_ids"] if self._connection.execute(
                    "SELECT 1 FROM memories WHERE id=? AND status='active' AND evidence_kind='statement'",
                    (memory_id,),
                ).fetchone()}
                self._invalidate_dependents(superseded_ids, protected_ids=protected, reason="corrected")
            result["processed_messages"] = len(messages)
        return result

    def close(self) -> None:
        self._connection.close()

    def __enter__(self) -> "MemoryStore":
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        self.close()
