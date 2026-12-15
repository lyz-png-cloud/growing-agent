"""Prospective relevance retrieval uses owned turns and temporary databases only."""
import json

from reflection_service import GROWTH_RULES, ReflectionService
from tests.test_reflection_system import ReflectionFixture, FakeReflectionEngine, claim, reflection_result


class ReflectionRetrievalV2Tests(ReflectionFixture):
    def save_claim(self, text, *, section="inferences"):
        messages = self.turn(user="工具反馈：已返回文件内容。", assistant="检查交付文件的内容。")
        payload = reflection_result(**{section: [claim(messages[0], text)]})
        self.process(payload, batch_key="retrieval-fixture-" + str(messages[0]["id"]))
        return self.growth._connection.execute("SELECT MAX(id) FROM growth_claims").fetchone()[0]

    def service(self, policy="topic-v2", **options):
        return ReflectionService(self.growth, FakeReflectionEngine(), reflection_context_enabled=True,
                                 retrieval_policy=policy, **options)

    def test_relevance_precedes_candidate_cap_and_legacy_window_remains_unchanged(self):
        relevant = self.save_claim("交付文件前检查内容是否符合需求。")
        unrelated = [self.save_claim("活动预算尚未确定。") for _ in range(21)]
        legacy_trace, current_trace = {}, {}
        self.assertIsNone(self.service("legacy").context_for("检查交付文件内容", trace=legacy_trace))
        self.assertNotIn(relevant, legacy_trace["retrieved_ids"])
        context = self.service().context_for("检查交付文件内容", trace=current_trace)
        records = json.loads(context[len(GROWTH_RULES):])["growth_references"]
        self.assertEqual([row["id"] for row in records], [relevant])
        self.assertEqual(current_trace["retrieval_policy_version"], "topic-v2")
        self.assertEqual(set(current_trace["reflection_eligible_ids"]), {relevant, *unrelated})
        self.assertEqual(current_trace["reflection_topic_matched_ids"], [relevant])
        self.assertEqual(current_trace["retrieved_ids"], [relevant])
        self.assertEqual(current_trace["formatted_ids"], [relevant])
        self.assertEqual(current_trace["evidence_use"], "not_established_by_injection")

    def test_matching_score_precedes_recency_and_unrelated_topics_are_excluded(self):
        precise = self.save_claim("交付文件前检查内容是否符合需求。")
        weak = self.save_claim("文件结果仍需观察。")
        unrelated = self.save_claim("活动预算尚未确定。")
        trace = {}
        self.service().context_for("检查交付文件内容", trace=trace)
        self.assertEqual(trace["reflection_topic_matched_ids"], [precise, weak])
        self.assertGreater(trace["reflection_relevance_scores"][str(precise)], trace["reflection_relevance_scores"][str(weak)])
        self.assertNotIn(unrelated, trace["retrieved_ids"])
        self.assertIn(dict(id=unrelated, kind="reflection", reason="topic_not_matched"), trace["exclusions"])

    def test_invalidated_sources_and_literal_facts_never_become_retrieval_candidates(self):
        invalid = self.save_claim("交付文件前检查内容是否符合需求。")
        source = self.growth._connection.execute("SELECT message_id FROM growth_sources WHERE claim_id=?", (invalid,)).fetchone()[0]
        with self.growth._connection:
            self.growth._connection.execute("UPDATE messages SET content=? WHERE id=?", ("来源已更改。", source))
        fact = self.save_claim("用户陈述：工具反馈：已返回文件内容。", section="facts")
        trace = {}
        self.assertIsNone(self.service().context_for("交付文件检查", trace=trace))
        self.assertEqual(trace["reflection_eligible_ids"], [])
        self.assertEqual(trace["retrieved_ids"], [])
        self.assertNotIn(invalid, trace["formatted_ids"])
        self.assertNotIn(fact, trace["formatted_ids"])

    def test_empty_query_does_not_inject_unrelated_reflections(self):
        self.save_claim("交付文件前检查内容是否符合需求。")
        trace = {}
        self.assertIsNone(self.service().context_for("", trace=trace))
        self.assertTrue(trace["reflection_eligible_ids"])
        self.assertEqual(trace["reflection_topic_matched_ids"], [])
        self.assertEqual(trace["formatted_ids"], [])

    def test_matching_candidate_still_respects_context_budget(self):
        relevant = self.save_claim("交付文件检查" * 120)
        trace = {}
        self.assertIsNone(self.service(max_context_chars=500).context_for("交付文件检查", trace=trace))
        self.assertEqual(trace["retrieved_ids"], [relevant])
        self.assertEqual(trace["budget_excluded_ids"], [relevant])
        self.assertEqual(trace["formatted_ids"], [])
