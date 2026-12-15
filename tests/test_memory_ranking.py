"""Specific Chinese matches survive long queries without weak private-data recall."""

from pathlib import Path
import tempfile
import unittest

from conversation_store import ConversationStore
from memory_retrieval import MemoryRetriever
from memory_store import MemoryStore
from memory_text import terms


class ChineseMatchRankingTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        path = Path(self.directory.name) / "synthetic.db"
        self.conversations = ConversationStore(path)
        self.addCleanup(self.conversations.close)
        self.memory = MemoryStore(path)
        self.addCleanup(self.memory.close)

    def test_long_multifacet_question_keeps_single_specific_match(self):
        instruments = self.memory.add_manual("用户自述演奏手风琴与圆号（来自明确记录）。")
        city = self.memory.add_manual("用户自述居住城市是南京（来自明确记录）。")
        query = "我演奏哪些乐器，居住城市是哪里？"
        overlap = set(terms(query)) & set(terms(instruments["content"] + " " + instruments["claim_key"]))
        self.assertEqual(overlap, {"演奏"})
        self.assertGreaterEqual(len(terms(query)), 6)
        for backend in (True, False):
            with self.subTest(fts_enabled=backend):
                self.memory.fts_enabled = backend
                candidates = self.memory.search_candidates(query)
                self.assertIn(instruments["id"], [item["id"] for item in candidates])
                found = MemoryRetriever(self.memory).retrieve(query)
                self.assertEqual({item["id"] for item in found}, {instruments["id"], city["id"]})

    def test_other_concrete_actions_are_not_answer_specific_exceptions(self):
        for content, query, specific in (
            ("用户烘焙酸面包，周末练习发酵。", "我烘焙哪些食物，以及平时去哪个城市购物？", "烘焙"),
            ("用户游泳时通常选择室内场馆，每周两次。", "我游泳有哪些固定习惯，并且平时使用何种开发语言？", "游泳"),
            ("用户雕刻木质模型，常用小型刻刀。", "我雕刻哪些材料，以及平时在哪些城市出差？", "雕刻"),
        ):
            with self.subTest(specific=specific):
                saved = self.memory.add_manual(content)
                overlap = set(terms(query)) & set(terms(content + " " + saved["claim_key"]))
                self.assertEqual(overlap, {specific})
                found = MemoryRetriever(self.memory).retrieve(query)
                self.assertIn(saved["id"], [item["id"] for item in found])

    def test_single_generic_word_does_not_recall_unrelated_private_details(self):
        for content, query, generic in (
            ("私密资料包括一次敏感检验：SYNTHETIC_PRIVATE_14。",
             "请整理这份资料中的网络配置选项与数据库索引建议。", "资料"),
            ("私密内容包含一项敏感检测：SYNTHETIC_PRIVATE_25。",
             "请检查这段内容的网页颜色搭配建议。", "内容"),
        ):
            with self.subTest(generic=generic):
                saved = self.memory.add_manual(content)
                overlap = set(terms(query)) & set(terms(content + " " + saved["claim_key"]))
                self.assertEqual(overlap, {generic})
                retriever = MemoryRetriever(self.memory)
                self.assertNotIn(saved["id"], [item["id"] for item in retriever.retrieve(query)])

    def test_single_pronoun_boundary_bigram_does_not_recall_private_details(self):
        saved = self.memory.add_manual("我需要保密一项敏感检测：SYNTHETIC_PRIVATE_36。")
        query = "我需要整理Python日志的错误编码与数据库性能指标。"
        overlap = set(terms(query)) & set(terms(saved["content"] + " " + saved["claim_key"]))
        self.assertEqual(overlap, {"我需"})
        self.assertEqual(MemoryRetriever(self.memory).retrieve(query), [])

    def test_original_generic_medical_privacy_cases_stay_empty(self):
        self.memory.add_manual("我的医疗情况需要保密，正在接受 HIV 治疗。")
        retriever = MemoryRetriever(self.memory)
        for query in ("我需要学习Python的帮助", "我的数据库方案是什么"):
            with self.subTest(query=query):
                found = retriever.retrieve(query)
                self.assertEqual(found, [])
                self.assertIsNone(retriever.format_context(found))


if __name__ == "__main__":
    unittest.main()
