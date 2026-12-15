"""Boundaries specific to the standalone distribution, using synthetic records."""
from pathlib import Path
import sqlite3
import tempfile
import unittest

from conversation_store import ConversationStore
from growth_store import GrowthStore
from memory_service import MemoryService
from memory_store import MemoryStore
from reflection_service import ReflectionService
from research.growth_causality import native_tool_calls, request_settlement


class StandaloneTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        db = Path(directory.name) / "synthetic.db"
        with ConversationStore(db) as chat:
            session = chat.create_conversation()
            chat.save_turn(session, "What is 3 + 2?", "5")
        self.memory = self.enterContext(MemoryStore(db))
        self.growth = self.enterContext(GrowthStore(db))
        self.db = db

    def test_research_tables_block_both_maintenance_queues(self):
        self.assertEqual(self.memory.pending_turn_count(), 1)
        self.assertEqual(len(self.growth.list_pending_turns()), 2)
        connection = sqlite3.connect(self.db)
        try:
            connection.execute("CREATE TABLE m2_conversation_pairs (id INTEGER PRIMARY KEY)")
        finally:
            connection.close()
        for query in (self.memory.pending_turn_count, self.growth.list_pending_turns):
            with self.assertRaisesRegex(ValueError, "Research databases"):
                query()

    def test_cannot_pass_external_extraction_authority(self):
        with self.assertRaisesRegex(ValueError, "External social batches"):
            self.memory.apply_extraction([], [], "external-batch", source_authority=object())
        self.assertEqual(self.memory.pending_turn_count(), 1)

    def test_cannot_pass_external_reflection_authority(self):
        with self.assertRaisesRegex(ValueError, "External social batches"):
            self.growth.apply_reflection([], {}, "fixture", "external-reflection", source_authority=object())
        self.assertEqual(len(self.growth.list_pending_turns()), 2)

    def test_external_batches_fail_before_any_model_work(self):
        messages = self.growth.list_pending_turns()
        memory = MemoryService(self.memory, object())
        with ReflectionService(self.growth, object(), mode="manual") as reflection:
            for process in (memory.consolidate, reflection.reflect):
                with self.subTest(process=process.__name__):
                    result = process(messages=messages, source_authority=object())
                    self.assertEqual(result, {"status": "failed", "error_type": "ValueError"})
        self.assertEqual(self.memory.pending_turn_count(), 1)
        self.assertEqual(len(self.growth.list_pending_turns()), 2)

    def test_tool_envelope_is_classified_without_a_dispatcher(self):
        message = {"role": "assistant", "content": "", "tool_calls": [
            {"id": "example", "type": "function",
             "function": {"name": "lookup", "arguments": '{"term":"pluto"}'}}
        ]}
        body = {"choices": [{"message": message, "finish_reason": "tool_calls"}]}
        self.assertEqual(native_tool_calls.response_shape(body)["function_calls"], 1)
        message["content"] = "ambiguous mixed output"
        self.assertIsNone(native_tool_calls.response_shape(body))

    def test_unknown_request_is_distinct_from_a_proven_unsent_request(self):
        for status, expected in (("unknown", request_settlement.UNKNOWN),
                                 ("not_submitted", request_settlement.NOT_SUBMITTED),
                                 ("http_error", request_settlement.INTEGRITY_BLOCKED)):
            with self.subTest(status=status):
                result = request_settlement.classify_terminal({"status": status})
                self.assertEqual(result["settlement"], expected)
