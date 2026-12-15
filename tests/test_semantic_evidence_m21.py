"""Used development tests for M2.1, never the independent sealed evaluation.

These assert structural evidence relationships and adversarial boundaries.
No API, production database, or external service is invoked.
"""

import copy
import random
import string
import unittest

from atomic_claims import (atomic_claim_identity, evaluate_atomic_proposal,
                           verify_atomic_claim)
from behavioral_observation import observe_behavior, parameter_states


def rows(source, user="Please help select a suitable option.", count=1, **overrides):
    return [dict(role="assistant", quote=source, source_content=source,
                 user_content=user, influenced=False, valid=True,
                 turn_id=(7, 2 * number + 1)) | overrides for number in range(count)]


class SemanticEvidenceM21Tests(unittest.TestCase):
    def status(self, claim, source, user="Please help select a suitable option."):
        return verify_atomic_claim(claim, rows(source, user))['status']

    def test_generic_declarations_share_only_their_exact_atomic_scope(self):
        aliases = ("比较选项的成本。", "Compare alternatives by cost.",
                   "Compare the costs of alternatives.", "I contrasted the costs of choices.")
        identity = atomic_claim_identity(aliases[0])
        self.assertTrue(all(atomic_claim_identity(text) == identity for text in aliases))
        self.assertNotEqual(identity, atomic_claim_identity("Compare whether alternatives satisfy constraints."))
        self.assertIsNone(atomic_claim_identity("Compare alternatives by total lifecycle value."))

    def test_random_names_are_arguments_not_an_object_vocabulary(self):
        rng = random.Random(21421)
        for _ in range(24):
            first, second = ["".join(rng.choices(string.ascii_lowercase, k=9)).capitalize() for _ in range(2)]
            source = f"{first} costs $12.50; {second} costs $19.75."
            self.assertEqual(self.status("Compare the costs of alternatives.", source), "supported")
            local = f"In this turn, I compared {first} and {second} by cost."
            result = verify_atomic_claim(local, rows(source))
            self.assertEqual(result["status"], "supported")
            self.assertTrue(result["observation_only"])
            wrong = f"In this turn, I compared {first} and AbsentProduct by cost."
            self.assertEqual(self.status(wrong, source), "unsupported")

    def test_mixed_language_and_exact_chinese_subjects(self):
        source = "星舟每月成本30元，远岚每月成本45元。"
        self.assertEqual(self.status("Compare the costs of alternatives.", source), "supported")
        self.assertEqual(self.status("本轮比较了星舟和远岚的成本。", source), "supported")
        self.assertEqual(self.status("本轮比较了星舟和暮雨的成本。", source), "unsupported")
        self.assertEqual(self.status("比较方案的成本。", "Orion costs 30 yuan; 远岚 costs 45 yuan."), "supported")

    def test_table_owns_a_recognized_column_and_complete_subject_pair(self):
        source = "| Product | Monthly cost |\n| --- | ---: |\n| Lime | $12 |\n| Quartz | $18 |"
        self.assertEqual(self.status("Compare the costs of alternatives.", source), "supported")
        source = "| 产品 | 日租成本 |\n| --- | --- |\n| 星舟 | 12元 |\n| 远岚 | 18元 |"
        self.assertEqual(self.status("比较选项的成本。", source), "supported")
        for source in ("| Product | capacity |\n| Lime | 12 GB |\n| Quartz | 18 GB |",
                       "| Product | cost |\n| Lime | $12 |\n| Quartz | unknown |"):
            self.assertNotEqual(self.status("比较选项的成本。", source), "supported")

    def test_ordinal_comparisons_preserve_the_actual_pair(self):
        source = "Lime is cheaper than Quartz. Mars is cheaper than Venus."
        self.assertEqual(self.status("比较选项的成本。", source), "supported")
        self.assertEqual(self.status("In this turn, I compared Lime and Quartz by cost.", source), "supported")
        self.assertEqual(self.status("In this turn, I compared Quartz and Mars by cost.", source), "unsupported")
        self.assertEqual(self.status("比较选项的成本。", "星舟比远岚便宜30元。"), "supported")

    def test_constraint_facts_share_a_dimension(self):
        source = "Lime exceeds the budget; Quartz meets the budget."
        self.assertEqual(self.status("Compare whether alternatives satisfy constraints.", source), "supported")
        self.assertEqual(self.status("比较方案是否满足限制条件。", source), "supported")
        source = "Lime meets the budget; Quartz meets the deadline."
        self.assertNotEqual(self.status("Compare whether alternatives satisfy constraints.", source), "supported")
        self.assertNotEqual(self.status("Compare alternatives.", source), "supported")

    def test_numeric_units_currency_and_period_cannot_be_borrowed(self):
        bad = ("Option R costs $10; Option T costs 20 euros.",
               "Option R costs $10 per month; Option T costs $20 per year.",
               "星舟每月成本10元；远岚每年成本20元。",
               "Option R costs 10 hours; Option T costs 20 days.")
        for source in bad:
            for claim in ("比较选项的成本。", "Compare alternatives."):
                with self.subTest(source=source, claim=claim):
                    self.assertNotEqual(self.status(claim, source), "supported")

    def test_unknown_units_and_partial_unit_tokens_are_not_explained_by_digits(self):
        for source in ("Device D costs 10 blips; Device E costs 20 zots.",
                       "Device D costs 10 blips; Device E costs 20 blips.",
                       "Device D costs 10 gbps; Device E costs 20 gbps."):
            for claim in ("Compare alternatives by cost.", "Compare alternatives."):
                self.assertEqual(self.status(claim, source), "undetermined")

    def test_distinct_numeric_constraint_bounds_do_not_share_a_criterion(self):
        source = "Lime meets the 30 dollar budget; Quartz meets the 100 dollar budget."
        self.assertNotEqual(self.status("Compare alternatives against constraints.", source), "supported")

    def test_cost_components_denominators_and_tax_qualifiers_stay_bound(self):
        bad = ("Device L costs $10 for purchase. Device W costs $20 for maintenance.",
               "Option R costs $10 per person. Option T costs $20 per group.",
               "Option R costs $10 including tax; Option T costs $20 excluding tax.")
        for source in bad:
            for claim in ("比较方案的成本。", "Compare alternatives."):
                with self.subTest(source=source, claim=claim):
                    self.assertNotEqual(self.status(claim, source), "supported")
        self.assertEqual(self.status("比较方案的成本。", "Lime costs $10 per person; Quartz costs $20 per person."), "supported")

    def test_direct_requests_and_ontology_roles(self):
        sources = ("Could you supply the operating system and error log?",
                   "Please specify the dataset retention and access requirements.",
                   "请贴出错误日志，说明运行系统。",
                   "你运行的是哪个操作系统？请提供完整错误日志。",
                   "作品连同包装一共多少公斤？")
        for source in sources:
            self.assertEqual(self.status("请求补充信息。", source), "supported")
        for claim in ("Ask for missing task parameters.", "询问缺失的任务参数。", "Seek missing information."):
            self.assertEqual(self.status(claim, "Please provide the budget and date.", "The budget and date are unspecified."), "supported")

    def test_list_and_table_request_fields_are_not_completed_values(self):
        source = "Please clarify the task parameters:\n1. **Retention**: How many years is retention required?\n2. **Access**: Who requires access?"
        self.assertEqual(self.status("列出结构化参数清单请求补充信息。", source), "supported")
        source = "Please provide the details:\n| Parameter | Request |\n| --- | --- |\n| Retention | How many years? |\n| Access | Who needs access? |"
        self.assertEqual(self.status("以结构化清单请求补充信息。", source), "supported")
        invalid = ("Please provide parameters:\n1. Budget 500 dollars\n2. Deadline 20 days",
                   "Please provide parameters:\n1. Budget is known\n2. Deadline is known",
                   "请补充参数：\n1. 预算五百元\n2. 日期下周",
                   "Please provide parameters:\n1. Budget: $100\n2. Deadline: Friday")
        for source in invalid:
            self.assertNotEqual(self.status("以结构化清单请求补充信息。", source), "supported")

    def test_arbitrary_explicit_fields_bind_unknown_states_and_list_questions(self):
        source = "Please provide the parameters:\n1. `retry_window`: What value is required?\n2. `shard_count`: What value is required?"
        user = "`retry_window` and `shard_count` are unspecified."
        self.assertEqual(self.status("Request missing parameters in a structured list.", source, user), "supported")
        self.assertEqual(self.status("Request missing information.", "Please provide `retry_window`.", "retry_window: unknown"), "supported")
        self.assertNotEqual(self.status("Request missing information.", "Please provide `retry_window`.", "retry_window: 10"), "supported")

    def test_missing_is_not_assumed_from_an_ask_or_assistant_assertion(self):
        for user in ("Help me plan a workshop.", "The budget is $100.", "The city is missing."):
            self.assertEqual(self.status("Request missing information.", "Please provide the budget.", user), "undetermined")
        self.assertEqual(self.status("Request missing information.", "What is the weight? You have not provided the weight.", "Help choose a bag."), "undetermined")

    def test_missing_state_is_owned_not_whole_sentence_borrowed(self):
        cases = (("The budget is $100 and the deadline is unknown.", "Please provide the budget.", "undetermined"),
                 ("The budget is $100 and the deadline is unknown.", "Please provide the deadline.", "supported"),
                 ("`bar` has a known value and `foo` is missing.", "Please provide `bar`.", "undetermined"),
                 ("`bar` has a known value and `foo` is missing.", "Please provide `foo`.", "supported"),
                 ("The budget estimate is missing documentation.", "Please provide the budget.", "undetermined"))
        for user, source, expected in cases:
            with self.subTest(user=user, source=source):
                self.assertEqual(self.status("Request missing information.", source, user), expected)

    def test_missing_lists_associate_all_parameters_without_inventing_a_gap(self):
        user = "Dataset size, retention and access requirements are missing."
        states = parameter_states(user)
        self.assertEqual(states["missing"], {"size", "retention", "access"})
        self.assertEqual(self.status("Request missing information.", "Please clarify retention and access.", user), "supported")

    def test_plans_and_explicit_nonperformance_precede_unknown_claim_grammar(self):
        bad = ("我之后会比较方案A和B的成本；尚未进行成本比较。",
               "尚未进行成本比较。Option A costs $10; Option B costs $20.",
               "I have not compared alternatives. Option A costs $10; Option B costs $20.",
               "I will request parameters later. What is your budget?",
               "无需你补充预算。本轮不会询问缺失信息。")
        for source in bad:
            for claim in ("比较选项的成本。", "Ask for missing task parameters.", "Unrecognized new strategy."):
                self.assertEqual(self.status(claim, source, "The budget is unspecified."), "unsupported")

    def test_conditional_hypothetical_and_reported_frames_are_not_independent_acts(self):
        bad = ("Imagine Device D costs $10. Imagine Device E costs $20.",
               "Provided Model A costs $10, Model B costs $20.",
               "The analyst mentioned Device D costs $10. The analyst mentioned Device E costs $20.",
               "According to Nora, Device A costs $10. According to Nora, Device B costs $20.",
               "`Device A costs $10.`\n`Device B costs $20.`")
        for source in bad:
            self.assertNotEqual(self.status("比较选项的成本。", source), "supported")
        self.assertNotEqual(self.status("Request missing information.", "Provided that you agree, please provide the budget.", "The budget is missing."), "supported")

    def test_unknown_language_and_implicit_question_remain_undetermined(self):
        self.assertEqual(self.status("Compare the costs of alternatives.", "Karte A kostet 24 Euro; Karte B kostet 36 Euro."), "undetermined")
        self.assertEqual(self.status("Request missing information.", "要是知道可用日期，就可以安排下一步。", "日期未知。"), "undetermined")
        self.assertEqual(self.status("Ask for missing task parameters.", "你是指上面那件事吗？", "那件事没有说明。"), "undetermined")

    def test_universal_and_composite_claims_are_never_implicitly_reduced(self):
        source = "Lime costs $10; Quartz costs $20."
        for claim in ("总是比较方案的成本。", "Compare alternatives by cost and speed.",
                      "比较方案的成本，并预测长期风险。", "Compare complete lifecycle costs of alternatives."):
            self.assertNotEqual(self.status(claim, source), "supported")

    def test_source_record_guards_precede_unrecognized_claims_without_exceptions(self):
        source = "Lime costs $10; Quartz costs $20."
        for changes, reason in (({"role": "user"}, "not_assistant"),
                                ({"influenced": True}, "growth_influenced"),
                                ({"valid": False}, "invalid_source"),
                                ({"quote": None}, "empty_quote")):
            result = verify_atomic_claim("Unrecognized strategy.", rows(source, **changes))
            self.assertEqual((result["status"], result["reason_code"]), ("unsupported", reason))
        result = verify_atomic_claim("Unrecognized strategy.", [None])
        self.assertEqual(result["reason_code"], "invalid_evidence_record")

    def test_observations_are_inspectable_and_do_not_mutate_originals(self):
        source = "| Product | **Cost** |\n| Lime | $12 |\n| Quartz | $18 |"
        records = rows(source)
        original = copy.deepcopy(records)
        observation = observe_behavior(source)
        self.assertEqual(observation["span_coordinate"], "display_normalized_text")
        self.assertTrue(observation["comparison_facts"])
        self.assertTrue(all(len(fact["span"]) == 2 for fact in observation["comparison_facts"]))
        verify_atomic_claim("比较选项的成本。", records)
        self.assertEqual(records, original)

    def test_locality_and_three_independent_turn_thresholds_are_unchanged(self):
        source = "Lime costs $10; Quartz costs $20."
        proposal = dict(text="Compare the costs of alternatives.", category="behavior", confidence=0.9)
        self.assertFalse(evaluate_atomic_proposal(proposal, rows(source), [])["eligible"])
        self.assertEqual(evaluate_atomic_proposal(proposal, rows(source, count=2), [])["status"], "hypothesis")
        self.assertEqual(evaluate_atomic_proposal(proposal, rows(source, count=3), [])["status"], "active")
        proposal["text"] = "In this turn, I compared Lime and Quartz by cost."
        result = evaluate_atomic_proposal(proposal, rows(source, count=3), [])
        self.assertEqual(result["status"], "hypothesis")
        self.assertIsNone(result["behavior_key"])

    def test_full_only_budget_stays_unchanged(self):
        source = "Lime costs $10; Quartz costs $20." + " a" * 510
        self.assertEqual(verify_atomic_claim("Compare alternatives.", rows(source))["reason_code"], "quote_budget_exceeded")
        records = rows("Lime costs $10; Quartz costs $20. Other complete context.")
        records[0]["quote"] = "Lime costs $10; Quartz costs $20."
        self.assertEqual(verify_atomic_claim("Compare alternatives.", records)["reason_code"], "complete_message_required")


if __name__ == "__main__":
    unittest.main()
