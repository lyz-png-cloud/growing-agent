"""使用 SQLite 保存完整会话历史；不负责调用 API 或显示聊天内容。"""

import sqlite3
from datetime import datetime, timezone
from pathlib import Path


def _utc_timestamp() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="microseconds")


class ConversationStore:
    def __init__(self, db_path: str | Path):
        db_path = Path(db_path)
        db_path.parent.mkdir(parents=True, exist_ok=True)
        self._connection = sqlite3.connect(db_path)
        self._connection.execute("PRAGMA foreign_keys = ON")
        self._connection.executescript(
            """
            CREATE TABLE IF NOT EXISTS conversations (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS messages (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                conversation_id INTEGER NOT NULL,
                position INTEGER NOT NULL CHECK (position > 0),
                role TEXT NOT NULL,
                content TEXT NOT NULL,
                created_at TEXT NOT NULL,
                FOREIGN KEY (conversation_id) REFERENCES conversations(id),
                UNIQUE (conversation_id, position)
            );
            """
        )

    def get_or_create_latest_conversation(self) -> int:
        """恢复最后创建的会话，包括尚未发送消息的新会话。"""
        row = self._connection.execute(
            "SELECT id FROM conversations ORDER BY id DESC LIMIT 1"
        ).fetchone()
        if row is not None:
            return row[0]
        return self.create_conversation()

    def create_conversation(self) -> int:
        """创建新会话，保留所有旧会话和消息。"""
        timestamp = _utc_timestamp()
        with self._connection:
            cursor = self._connection.execute(
                "INSERT INTO conversations (created_at, updated_at) VALUES (?, ?)",
                (timestamp, timestamp),
            )
        return cursor.lastrowid

    def load_messages(
        self, conversation_id: int, limit: int | None = None
    ) -> list[dict]:
        """读取全部或最近 limit 条消息，并按聊天顺序返回。"""
        if limit is not None and limit < 0:
            raise ValueError("消息数量限制不能为负数。")
        if limit == 0:
            return []

        if limit is None:
            rows = self._connection.execute(
                """
                SELECT role, content FROM messages
                WHERE conversation_id = ? ORDER BY position ASC
                """,
                (conversation_id,),
            ).fetchall()
        else:
            # 先取最后 N 条，再还原成从旧到新的顺序。
            rows = self._connection.execute(
                """
                SELECT role, content FROM messages
                WHERE conversation_id = ? ORDER BY position DESC LIMIT ?
                """,
                (conversation_id, limit),
            ).fetchall()
            rows.reverse()

        return [{"role": role, "content": content} for role, content in rows]

    def save_turn(
        self, conversation_id: int, user_content: str, assistant_content: str,
        on_saved=None,
    ) -> None:
        """在同一事务中保存完整一轮；任意一步失败都会回滚。"""
        timestamp = _utc_timestamp()
        with self._connection:
            # 在读取序号前获取写锁，避免其他连接同时使用相同序号。
            self._connection.execute("BEGIN IMMEDIATE")
            last_position = self._connection.execute(
                """
                SELECT COALESCE(MAX(position), 0) FROM messages
                WHERE conversation_id = ?
                """,
                (conversation_id,),
            ).fetchone()[0]
            self._connection.executemany(
                """
                INSERT INTO messages
                    (conversation_id, position, role, content, created_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                [
                    (conversation_id, last_position + 1, "user", user_content, timestamp),
                    (
                        conversation_id,
                        last_position + 2,
                        "assistant",
                        assistant_content,
                        timestamp,
                    ),
                ],
            )
            self._connection.execute(
                "UPDATE conversations SET updated_at = ? WHERE id = ?",
                (timestamp, conversation_id),
            )
            if on_saved is not None:
                # Optional metadata participates in the same atomic transaction.
                # The hook must use this connection and must not commit itself.
                on_saved(self._connection)

    def load_context_messages(self, conversation_id: int, limit: int) -> list[dict]:
        """Read model-safe history, preserving raw history for audit/recovery."""
        from memory_store import filter_chat_messages

        return filter_chat_messages(self._connection, conversation_id, limit)

    def load_context_records(self, conversation_id: int, limit: int) -> list[dict]:
        """Keep actual history IDs for tracing indirect uses of memory."""
        from memory_store import filter_chat_messages

        return filter_chat_messages(self._connection, conversation_id, limit, include_ids=True)

    def close(self) -> None:
        self._connection.close()

    def __enter__(self) -> "ConversationStore":
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        self.close()
