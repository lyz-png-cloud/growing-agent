"""数据库测试只使用临时目录，不读取 .env，也不调用真实 API。"""

import sqlite3
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from datetime import datetime, timedelta
from pathlib import Path
from threading import Barrier

from conversation_store import ConversationStore


class ConversationStoreTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.db_path = Path(self.temp_dir.name) / "data" / "agent.db"
        self.store = ConversationStore(self.db_path)

    def tearDown(self):
        self.store.close()
        self.temp_dir.cleanup()

    def test_creates_database_and_reuses_latest_conversation(self):
        self.assertTrue(self.db_path.is_file())
        conversation_id = self.store.get_or_create_latest_conversation()
        self.assertEqual(
            self.store.get_or_create_latest_conversation(), conversation_id
        )
        self.assertEqual(self.store.load_messages(conversation_id), [])

    def test_saves_complete_turns_in_order_with_utc_timestamps(self):
        conversation_id = self.store.create_conversation()
        self.store.save_turn(conversation_id, "你好", "你好！")
        self.store.save_turn(conversation_id, "下一条", "下一条回复")
        self.assertEqual(
            self.store.load_messages(conversation_id),
            [
                {"role": "user", "content": "你好"},
                {"role": "assistant", "content": "你好！"},
                {"role": "user", "content": "下一条"},
                {"role": "assistant", "content": "下一条回复"},
            ],
        )
        with closing(sqlite3.connect(self.db_path)) as connection:
            rows = connection.execute(
                "SELECT position, created_at FROM messages ORDER BY position"
            ).fetchall()
            created_at, updated_at = connection.execute(
                "SELECT created_at, updated_at FROM conversations WHERE id = ?",
                (conversation_id,),
            ).fetchone()
        self.assertEqual([row[0] for row in rows], [1, 2, 3, 4])
        self.assertEqual(rows[0][1], rows[1][1])
        self.assertEqual(rows[2][1], rows[3][1])
        self.assertEqual(updated_at, rows[-1][1])
        self.assertGreaterEqual(
            datetime.fromisoformat(updated_at), datetime.fromisoformat(created_at)
        )
        for timestamp in [created_at, updated_at] + [row[1] for row in rows]:
            self.assertEqual(datetime.fromisoformat(timestamp).utcoffset(), timedelta(0))

    def test_restores_after_close_and_reopen(self):
        conversation_id = self.store.create_conversation()
        self.store.save_turn(conversation_id, "之前的问题", "之前的回复")
        expected = self.store.load_messages(conversation_id)
        self.store.close()
        self.store = ConversationStore(self.db_path)
        self.assertEqual(self.store.get_or_create_latest_conversation(), conversation_id)
        self.assertEqual(self.store.load_messages(conversation_id), expected)
        self.store.save_turn(conversation_id, "继续聊天", "继续回复")
        self.assertEqual(len(self.store.load_messages(conversation_id)), 4)

    def test_new_conversation_preserves_history_and_restores_when_empty(self):
        old_id = self.store.create_conversation()
        self.store.save_turn(old_id, "旧问题", "旧回复")
        old_messages = self.store.load_messages(old_id)
        new_id = self.store.create_conversation()
        self.assertGreater(new_id, old_id)
        self.assertEqual(self.store.load_messages(new_id), [])
        self.assertEqual(self.store.load_messages(old_id), old_messages)
        self.store.close()
        self.store = ConversationStore(self.db_path)
        self.assertEqual(self.store.get_or_create_latest_conversation(), new_id)
        self.assertEqual(self.store.load_messages(old_id), old_messages)

    def test_recent_message_limit_keeps_order_and_full_history(self):
        conversation_id = self.store.create_conversation()
        for number in range(3):
            self.store.save_turn(conversation_id, f"问题 {number}", f"回复 {number}")
        all_messages = self.store.load_messages(conversation_id)
        for limit in [0, 1, 2, 3, 6, 30]:
            with self.subTest(limit=limit):
                expected = all_messages[-limit:] if limit else []
                self.assertEqual(
                    self.store.load_messages(conversation_id, limit=limit), expected
                )
        self.assertEqual(len(self.store.load_messages(conversation_id)), 6)
        with self.assertRaises(ValueError):
            self.store.load_messages(conversation_id, limit=-1)

    def test_second_message_failure_rolls_back_entire_turn(self):
        conversation_id = self.store.create_conversation()
        self.store.save_turn(conversation_id, "已保存的问题", "已保存的回复")
        expected = self.store.load_messages(conversation_id)
        with closing(sqlite3.connect(self.db_path)) as connection:
            original_updated_at = connection.execute(
                "SELECT updated_at FROM conversations WHERE id = ?",
                (conversation_id,),
            ).fetchone()[0]
            connection.execute(
                """
                CREATE TRIGGER reject_assistant BEFORE INSERT ON messages
                WHEN NEW.role = 'assistant'
                BEGIN
                    SELECT RAISE(ABORT, 'simulated write failure');
                END
                """
            )

        with self.assertRaises(sqlite3.IntegrityError):
            self.store.save_turn(conversation_id, "不能留下的半轮问题", "失败回复")
        self.assertEqual(self.store.load_messages(conversation_id), expected)
        with closing(sqlite3.connect(self.db_path)) as connection:
            updated_at = connection.execute(
                "SELECT updated_at FROM conversations WHERE id = ?",
                (conversation_id,),
            ).fetchone()[0]
            self.assertEqual(updated_at, original_updated_at)
            connection.execute("DROP TRIGGER reject_assistant")
        self.store.save_turn(conversation_id, "重试问题", "重试成功")
        with closing(sqlite3.connect(self.db_path)) as connection:
            positions = connection.execute(
                "SELECT position FROM messages ORDER BY position"
            ).fetchall()
        self.assertEqual(positions, [(1,), (2,), (3,), (4,)])

    def test_foreign_key_rejects_unknown_conversation(self):
        with self.assertRaises(sqlite3.IntegrityError):
            self.store.save_turn(999, "问题", "回复")
        with closing(sqlite3.connect(self.db_path)) as connection:
            self.assertEqual(
                connection.execute("SELECT COUNT(*) FROM messages").fetchone()[0], 0
            )

    def test_two_connections_save_complete_turns_without_duplicate_positions(self):
        conversation_id = self.store.create_conversation()
        barrier = Barrier(2)

        def save_from_separate_connection(number):
            with ConversationStore(self.db_path) as store:
                barrier.wait(timeout=5)
                store.save_turn(conversation_id, f"问题 {number}", f"回复 {number}")

        with ThreadPoolExecutor(max_workers=2) as executor:
            list(executor.map(save_from_separate_connection, [1, 2]))

        messages = self.store.load_messages(conversation_id)
        self.assertEqual(len(messages), 4)
        for index in [0, 2]:
            self.assertEqual(messages[index]["role"], "user")
            self.assertEqual(messages[index + 1]["role"], "assistant")
            self.assertEqual(
                messages[index]["content"].split()[-1],
                messages[index + 1]["content"].split()[-1],
            )


if __name__ == "__main__":
    unittest.main()
