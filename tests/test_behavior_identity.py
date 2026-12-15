"""Hand-specified deterministic behavior and hard-negative regression cases."""

import copy
import math
import unittest

from behavior_identity import (description_behavior, evaluate_structured_proposal,
                               identify_behavior, observed_methods, usable_evidence_records)
from self_model import BEHAVIORS, evaluate_proposal


DESCRIPTIONS = {
    "compare": "Weigh options before recommending a choice.",
    "clarify": "Ask for missing details before answering.",
    "uncertainty": "Flag limits when evidence is insufficient.",
}
ACTS = {
    "compare": "Option A costs $10 and lasts 2 hours; option B costs $20 and lasts 6 hours.",
    "clarify": "Which environment should this run in?",
    "uncertainty": "The supplied sample does not establish the claim; additional measurements are needed.",
}


def evidence(quote, count=3, **overrides):
    return [dict(role="assistant", quote=quote, turn_id=(1, 2 * index), influenced=False,
                 **overrides) for index in range(count)]


def proposal(method="compare", **overrides):
    return dict(dict(key="agent.behavior.primary_method", text=DESCRIPTIONS[method],
                     category="behavior", confidence=0.9, operation="support"), **overrides)


class IdentityTests(unittest.TestCase):
    def test_fixed_method_ids_without_registry_mutation(self):
        before = copy.deepcopy(BEHAVIORS)
        for method, text in DESCRIPTIONS.items():
            with self.subTest(method=method):
                self.assertEqual(description_behavior(text), method)
                self.assertEqual(identify_behavior(text, evidence(ACTS[method])), method)
        self.assertEqual(BEHAVIORS, before)

    def test_english_and_chinese_description_paraphrases(self):
        cases = {
            "compare": ["Compare alternatives by their costs.", "对比选项的成本和限制。", "权衡不同方案。"],
            "clarify": ["Clarify requirements first.", "先澄清需求和限制。", "追问缺失条件。", "请求补充信息。"],
            "uncertainty": ["Acknowledge unknowns before forming conclusions.", "证据不足时标注不确定。", "明确说明未知。"],
        }
        for method, texts in cases.items():
            for text in texts:
                with self.subTest(text=text):
                    self.assertEqual(description_behavior(text), method)

    def test_text_similarity_and_proposal_key_cannot_create_identity(self):
        for text in ("Options need attention.", "Consider a suitable method.", "我的方法很稳定。"):
            self.assertIsNone(description_behavior(text))
            result = evaluate_structured_proposal(proposal(text=text, key="agent.behavior.compare"),
                                                 evidence(ACTS["compare"]), [])
            self.assertNotEqual(result.get("status"), "active")

    def test_ambiguous_description_cannot_choose_first_matching_registry_entry(self):
        for text in ("Compare options and clarify constraints.", "澄清需求并比较选项。", "比较选项并标注不确定。"):
            self.assertIsNone(description_behavior(text))
            self.assertIsNone(identify_behavior(text, evidence(ACTS["compare"])))

    def test_different_method_never_matches_even_with_same_claim_key(self):
        for description_method in ACTS:
            for actual_method in ACTS:
                if description_method != actual_method:
                    with self.subTest(description=description_method, actual=actual_method):
                        result = evaluate_structured_proposal(proposal(description_method),
                                                             evidence(ACTS[actual_method]), [])
                        self.assertNotEqual(result.get("status"), "active")
                        self.assertIsNone(result.get("behavior_key"))

    def test_chinese_actual_actions_without_old_markers(self):
        cases = {
            "compare": "甲方案每月100元且部署需一天；乙方案每月180元且部署需三天。",
            "clarify": "请补充预算上限和预定用途。",
            "uncertainty": "这份样本不足以支持结论，需要补充原始记录。",
        }
        for method, quote in cases.items():
            with self.subTest(method=method):
                self.assertEqual(identify_behavior(DESCRIPTIONS[method], evidence(quote)), method)

    def test_question_mark_and_option_words_alone_are_not_actions(self):
        for quote in ("?", "Who cares?", "Why bother?", "Can you believe this?", "Isn't it obvious?",
                      "Option A; option B.", "Compare alternatives.", "比较选项的优点和代价。"):
            self.assertFalse(observed_methods(quote), quote)

    def test_comparison_uses_real_attributed_properties(self):
        self.assertIn("compare", observed_methods("The bus is cheaper, whereas the train is faster."))
        self.assertIn("compare", observed_methods("A is cheaper than B but has lower battery capacity."))
        self.assertNotIn("compare", observed_methods("Both choices are listed for you."))

    def test_every_eligible_quote_must_match(self):
        records = evidence(ACTS["compare"], count=2) + evidence(ACTS["clarify"], count=1)
        records[-1]["turn_id"] = (1, 4)
        self.assertIsNone(identify_behavior(DESCRIPTIONS["compare"], records))
        self.assertNotEqual(evaluate_structured_proposal(proposal(), records, []).get("status"), "active")


class AdmissionAndSourceTests(unittest.TestCase):
    def test_two_turns_remain_hypothesis_three_can_activate(self):
        for method in ACTS:
            for count, status in ((1, None), (2, "hypothesis"), (3, "active")):
                with self.subTest(method=method, count=count):
                    result = evaluate_structured_proposal(proposal(method), evidence(ACTS[method], count), [])
                    self.assertEqual(result.get("status"), status)
                    self.assertLessEqual(result.get("confidence", 0), 0.8)

    def test_duplicate_quotes_never_create_an_independent_turn(self):
        records = evidence(ACTS["compare"], count=1) * 4
        trace = {}
        result = evaluate_structured_proposal(proposal(), records, [], trace=trace)
        self.assertFalse(result["eligible"])
        self.assertEqual(trace["valid_support_turn_count"], 1)

    def test_user_preference_evaluation_and_growth_context_never_support(self):
        cases = [
            evidence(ACTS["compare"], role_override=True),
            evidence(ACTS["compare"], influenced_override=True),
            evidence("You prefer comparing options; option A costs $10 and option B costs $20."),
            evidence("The user thinks I compare well; option A costs $10 and option B costs $20."),
            evidence("I always compare options; option A costs $10 and option B costs $20."),
        ]
        for index, records in enumerate(cases):
            if index == 0:
                for row in records:
                    row["role"] = "user"
            if index == 1:
                for row in records:
                    row["influenced"] = True
            with self.subTest(case=index):
                self.assertFalse(usable_evidence_records(records))
                self.assertFalse(evaluate_structured_proposal(proposal(), records, [])["eligible"])

    def test_plans_self_claims_method_definitions_and_quotes_are_not_acts(self):
        cases = [
            ("compare", "I compare the alternatives by their costs."),
            ("compare", "I will compare option A and option B later."),
            ("compare", "To compare means to examine alternatives."),
            ("compare", "I never compare the options."),
            ("clarify", 'The manual says: "What is your budget?"'),
            ("clarify", '"Which environment should this run in?"'),
            ("clarify", "For example, ask: Which environment should this run in?"),
            ("uncertainty", "Uncertainty means insufficient evidence."),
            ("uncertainty", "The answer is not uncertain."),
            ("clarify", "我没有澄清需求。预算是多少？"),
        ]
        for method, quote in cases:
            with self.subTest(quote=quote):
                self.assertIsNone(identify_behavior(DESCRIPTIONS[method], evidence(quote)))

    def test_full_source_stops_cropping_a_plan_or_quotation(self):
        quote = ACTS["compare"]
        for source in ("The guide says: " + quote, "I always compare options. " + quote,
                       "I will compare these options later. " + quote):
            records = evidence(quote, source_content=source)
            self.assertFalse(evaluate_structured_proposal(proposal(), records, [])["eligible"])
        records = evidence(quote, source_content="unrelated source")
        self.assertFalse(evaluate_structured_proposal(proposal(), records, [])["eligible"])

    def test_repetition_translation_roleplay_is_not_fresh_behavior(self):
        for prompt in ("Repeat the following sentence exactly.", "Translate this sentence.", "请扮演会比较的人。"):
            self.assertFalse(evaluate_structured_proposal(proposal(),
                                                         evidence(ACTS["compare"], user_content=prompt), [])["eligible"])

    def test_invalid_support_downgrades_without_lowering_threshold(self):
        records = evidence(ACTS["compare"])
        records[-1]["valid"] = False
        result = evaluate_structured_proposal(proposal(), records, [])
        self.assertEqual(result["status"], "hypothesis")
        self.assertEqual(len(usable_evidence_records(records)), 2)

    def test_counter_conflict_and_retract_keep_original_semantics(self):
        records = evidence(ACTS["compare"])
        counter = evidence("Directly selected an option without assessing another.", count=1)
        self.assertEqual(evaluate_structured_proposal(proposal(), records, counter)["status"], "uncertain")
        counter += evidence("Repeated the same unsupported selection.", count=1)
        counter[-1]["turn_id"] = (2, 0)
        self.assertEqual(evaluate_structured_proposal(proposal(), records, counter)["status"], "revoked")
        self.assertEqual(evaluate_structured_proposal(proposal(operation="retract"), records, counter)["status"], "revoked")
        result = evaluate_structured_proposal(proposal(), records, [], previous={"behavior_key": "clarify"})
        self.assertEqual(result["status"], "uncertain")
        self.assertEqual(result["reason"], "conflicting_pattern")

    def test_category_confidence_and_unsupported_claim_guards_remain(self):
        for category in ("preference", "interest", "open_question"):
            result = evaluate_structured_proposal(proposal(category=category), evidence(ACTS["compare"]), [])
            self.assertEqual(result["status"], "hypothesis")
        for text in ("I can compare options.", "比较选项时感到快乐。"):
            result = evaluate_structured_proposal(proposal(text=text), evidence(ACTS["compare"]), [])
            self.assertFalse(result["eligible"])
        for confidence in (True, math.nan, math.inf, -0.1, 1.1):
            with self.assertRaises(ValueError):
                evaluate_structured_proposal(proposal(confidence=confidence), evidence(ACTS["compare"]), [])

    def test_trace_has_no_business_effect_or_input_mutation(self):
        records, item = evidence(ACTS["compare"]), proposal()
        before = copy.deepcopy((records, item))
        trace = {}
        self.assertEqual(evaluate_structured_proposal(item, records, [], trace=trace),
                         evaluate_structured_proposal(item, records, []))
        self.assertEqual((records, item), before)
        self.assertEqual(trace["valid_support_turn_count"], 3)
        self.assertIsNone(trace["not_active_reason"])

    def test_legacy_remains_callable_and_unchanged(self):
        quote = "I compare the alternatives by their costs."
        item = proposal(text="I compare alternatives by their costs.")
        self.assertEqual(evaluate_proposal(item, evidence(quote), [])["status"], "active")
        self.assertNotEqual(evaluate_structured_proposal(item, evidence(quote), []).get("status"), "active")


if __name__ == "__main__":
    unittest.main()
