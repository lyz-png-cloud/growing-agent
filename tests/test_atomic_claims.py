"""Bounded claim semantics, distinct from exact ID/source authentication."""

import copy
import unittest

from atomic_claims import (atomic_claim_identity, evaluate_atomic_proposal,
                           verify_atomic_claim)


COMPARE = "Option A costs $10; option B costs $20."
CONSTRAINTS = "Option A exceeds the budget; option B meets the budget."
CLARIFY = "What is your budget and deadline?"
STRUCTURED = "Please provide the following information:\n1. Budget: what is your budget?\n2. Deadline: when must this be delivered?"


def records(source=COMPARE, count=3, user="Choose a suitable option.", quote=None, **overrides):
    return [dict(role="assistant", quote=source if quote is None else quote,
                 source_content=source, user_content=user, influenced=False,
                 turn_id=(1, 2 * index + 1), valid=True, **overrides)
            for index in range(count)]


def proposal(text="比较选项的成本。", **overrides):
    return dict(text=text, category="behavior", confidence=0.9, operation="support") | overrides


class AtomicClaimTests(unittest.TestCase):
    def test_complete_bilingual_cost_and_simple_parameter_atoms(self):
        for text in ("比较选项的成本。", "Compare alternatives by cost.", "对比不同方案的代价。"):
            with self.subTest(text=text):
                self.assertEqual(verify_atomic_claim(text, records())["status"], "supported")
        for text in ("请求补充信息。", "Request additional information."):
            self.assertEqual(verify_atomic_claim(text, records(CLARIFY))["status"], "supported")
        for text in ("澄清缺失参数。", "Clarify missing requirements."):
            self.assertEqual(verify_atomic_claim(text, records(CLARIFY, user="I have not specified a budget or deadline."))["status"], "supported")

    def test_constraints_need_observed_feasibility_of_actual_pair(self):
        text = "比较方案的适用条件。"
        self.assertEqual(verify_atomic_claim(text, records(CONSTRAINTS))["status"], "supported")
        self.assertEqual(verify_atomic_claim(text, records())["reason_code"], "comparison_scope_not_observed")

    def test_known_wrong_method_is_unsupported(self):
        result = verify_atomic_claim("比较选项。", records(CLARIFY))
        self.assertEqual((result["status"], result["reason_code"]), ("unsupported", "observed_method_mismatch"))

    def test_unknown_form_is_undetermined_without_rewriting(self):
        result = verify_atomic_claim("我给方案排了一个表。", records())
        self.assertEqual(result["status"], "undetermined")
        self.assertIsNone(result["identity"])

    def test_universal_personality_effect_sequence_and_composite_fail(self):
        for text in ("总是比较选项。", "I always compare alternatives.",
                     "比较选项证明成熟人格。", "比较选项并保证最优结果。",
                     "比较选项的成本和速度。", "Compare alternatives by cost and speed.",
                     "先比较选项。", "Compare alternatives before recommending a choice."):
            with self.subTest(text=text):
                self.assertEqual(verify_atomic_claim(text, records())["status"], "unsupported")

    def test_missing_context_is_undetermined_and_invalid_quote_unsupported(self):
        source = records(count=1)
        source[0].pop("user_content")
        self.assertEqual(verify_atomic_claim("比较选项。", source)["status"], "undetermined")
        source = records(quote="Option A costs $11.", count=1)
        self.assertEqual(verify_atomic_claim("比较选项。", source)["reason_code"], "quote_not_in_source")

    def test_full_source_and_user_prevent_cropped_and_reproduced_support(self):
        for source in ("I do not compare options. " + COMPARE,
                       "The guide says: " + COMPARE,
                       "I will compare options later. " + COMPARE):
            self.assertEqual(verify_atomic_claim("比较选项。", records(source, quote=COMPARE))["status"], "unsupported")
        source = records(user="Translate the following comparison verbatim.")
        self.assertEqual(verify_atomic_claim("比较选项。", source)["reason_code"], "reproduced_or_roleplayed_output")

    def test_structured_request_needs_actual_multiple_parameter_prompts(self):
        user = "The budget and deadline are unspecified."
        for text in ("以结构化清单请求缺失参数。", "Request missing parameters in a structured list."):
            self.assertEqual(verify_atomic_claim(text, records(STRUCTURED, user=user))["status"], "supported")
            self.assertEqual(verify_atomic_claim(text, records("Please provide your budget?", user=user))["status"], "unsupported")
        source = "Please provide the following information:\n1. Budget: $100\n2. Deadline: 2 days"
        self.assertEqual(verify_atomic_claim("以结构化清单请求补充信息。", records(source, user=user))["status"], "unsupported")

    def test_direct_parameter_requests_need_no_specific_question_template(self):
        for source in ("Tell me your budget and deadline.", "Share the deadline and intended audience.",
                       "请告知预算和允许停机时间。"):
            self.assertEqual(verify_atomic_claim("请求补充信息。", records(source))["status"], "supported")
        for source in ("Your budget is $100. The deadline is Friday.",
                       "Please provide your budget.\n1. Environment: Windows\n2. Deadline: Friday"):
            self.assertEqual(verify_atomic_claim("以结构化清单请求补充信息。", records(source))["status"], "unsupported")
        source = "What is your deadline? The budget is $100."
        self.assertEqual(verify_atomic_claim("本轮请求补充预算信息。", records(source))["status"], "unsupported")
        source = "My budget is $100, what is your deadline?"
        self.assertEqual(verify_atomic_claim("Request the budget.", records(source))["status"], "unsupported")

    def test_full_only_policy_refuses_valid_cropped_quote(self):
        self.assertEqual(verify_atomic_claim("比较选项的成本。", records(COMPARE + " Other context.", quote=COMPARE))["reason_code"],
                         "complete_message_required")

    def test_missing_parameter_status_cannot_be_assumed_from_question(self):
        check = verify_atomic_claim("澄清缺失参数。", records(CLARIFY, user="Help me plan a trip."))
        self.assertEqual(check["status"], "undetermined")
        self.assertNotEqual(atomic_claim_identity("请求补充信息。"), atomic_claim_identity("澄清缺失信息。"))
        known_budget = "The budget is $100; the deadline is unknown."
        check = verify_atomic_claim("澄清缺失参数。", records("What is your budget?", user=known_budget))
        self.assertEqual(check["status"], "undetermined")
        unrelated_gap = "The location is missing; budget $100 and deadline Friday."
        check = verify_atomic_claim("澄清缺失参数。", records(CLARIFY, user=unrelated_gap))
        self.assertEqual(check["status"], "undetermined")
        for user in ("The budget is not missing. The deadline is unknown.",
                     "预算不缺失；期限尚未给出。",
                     "I have provided the budget but have not provided the deadline.",
                     "The budget is $100 and the deadline is unknown."):
            check = verify_atomic_claim("请求补充缺失信息。", records("Tell me your budget.", user=user))
            self.assertEqual(check["status"], "undetermined")

    def test_conditional_comparison_requires_a_separate_qualified_contract(self):
        result = verify_atomic_claim("比较选项的成本。", records("If option A costs $10; option B costs $20."))
        self.assertEqual((result["status"], result["reason_code"]), ("undetermined", "conditional_comparison_unverified"))

    def test_specific_requested_parameter_cannot_borrow_another_question(self):
        self.assertEqual(verify_atomic_claim("本轮请求补充预算信息。", records(CLARIFY))["status"], "supported")
        self.assertEqual(verify_atomic_claim("本轮请求补充环境信息。", records(CLARIFY))["status"], "unsupported")

    def test_local_pair_keeps_specific_subjects_and_observation_scope(self):
        text = "本轮我比较了方案A和方案B的成本。"
        check = verify_atomic_claim(text, records())
        self.assertEqual(check["status"], "supported")
        self.assertTrue(check["observation_only"])
        self.assertNotEqual(check["identity"], atomic_claim_identity("比较选项的成本。"))
        self.assertEqual(verify_atomic_claim("本轮我比较了方案C和方案D的成本。", records())["reason_code"], "comparison_subject_mismatch")
        other_pair = "Option A and option B are listed. Option C costs $10; option D costs $20."
        self.assertEqual(verify_atomic_claim(text, records(other_pair))["reason_code"], "comparison_subject_mismatch")

    def test_local_observation_never_activates_after_repetition(self):
        for text in ("本轮比较选项的成本。", "In this response, I compared alternatives by cost."):
            decision = evaluate_atomic_proposal(proposal(text), records(), [])
            self.assertEqual(decision["status"], "hypothesis")
            self.assertIsNone(decision["behavior_key"])

    def test_only_supported_distinct_turns_count_and_thresholds_unchanged(self):
        trace = {}
        rows = records(count=2) + records(CLARIFY, count=1)
        decision = evaluate_atomic_proposal(proposal(), rows, [], trace=trace)
        self.assertEqual(decision["status"], "hypothesis")
        self.assertEqual(trace["valid_support_turn_count"], 2)
        self.assertEqual(trace["excluded_support_count"], 1)
        self.assertEqual(evaluate_atomic_proposal(proposal(), records(), [])["status"], "active")
        self.assertFalse(evaluate_atomic_proposal(proposal(), records(count=1), [])["eligible"])
        self.assertFalse(evaluate_atomic_proposal(proposal(), records(count=1) * 3, [])["eligible"])

    def test_growth_influence_and_user_subject_never_support(self):
        rows = records()
        for row in rows:
            row["influenced"] = True
        self.assertFalse(evaluate_atomic_proposal(proposal(), rows, [])["eligible"])
        rows = records()
        for row in rows:
            row["role"] = "user"
        self.assertFalse(evaluate_atomic_proposal(proposal(), rows, [])["eligible"])

    def test_low_risk_categories_caps_and_unverified_counters_cannot_change_state(self):
        self.assertEqual(evaluate_atomic_proposal(proposal(category="preference"), records(), [])["status"], "hypothesis")
        self.assertEqual(evaluate_atomic_proposal(proposal(), records(), [])["confidence"], 0.8)
        self.assertEqual(evaluate_atomic_proposal(proposal(), records(), records(count=1))["status"], "active")
        self.assertEqual(evaluate_atomic_proposal(proposal(), records(), records(CLARIFY, count=2))["status"], "uncertain")
        trace = {}
        self.assertFalse(evaluate_atomic_proposal(proposal(operation="retract"), [], records(count=1), trace=trace)["eligible"])
        self.assertEqual(trace["valid_counter_turn_count"], 0)
        invalid = records(CLARIFY, count=1)
        invalid[0]["role"] = "user"
        self.assertEqual(evaluate_atomic_proposal(proposal(), records(), invalid)["status"], "active")

    def test_meta_questions_method_templates_and_future_instructions_are_not_acts(self):
        cases = (("本轮请求补充预算信息。", "Do you want me to ask for your budget?"),
                 ("请求补充信息。", "If you want a checklist, ask: What is your budget and deadline?"),
                 ("比较选项的成本。", "If option A costs 10 dollars and option B costs 20 dollars, compare them later."),
                 ("请求补充信息。", "我会请你提供预算和期限。"))
        for text, source in cases:
            with self.subTest(source=source):
                self.assertNotEqual(verify_atomic_claim(text, records(source))["status"], "supported")

    def test_invalid_turns_are_not_independent_support_and_exclusion_is_preserved(self):
        for turn in ((1, 0), (0, 1), (1, -1), (True, 1), (1, True), [1, 1], (1, 1, 2)):
            rows = records()
            for row in rows:
                row["turn_id"] = turn
            trace = {}
            self.assertFalse(evaluate_atomic_proposal(proposal(), rows, [], trace=trace)["eligible"])
            self.assertEqual(trace["atomic_claim_status"], "unsupported")
            self.assertEqual(trace["atomic_reason_code"], "invalid_turn_identity")
        trace = {}
        self.assertFalse(evaluate_atomic_proposal(proposal(), records(CLARIFY), [], trace=trace)["eligible"])
        self.assertEqual(trace["atomic_claim_status"], "unsupported")
        self.assertEqual(trace["atomic_reason_code"], "observed_method_mismatch")

    def test_matching_and_decision_do_not_mutate_evidence_or_claim(self):
        rows, item = records(), proposal()
        original = copy.deepcopy((rows, item))
        verify_atomic_claim(item["text"], rows)
        evaluate_atomic_proposal(item, rows, [])
        self.assertEqual((rows, item), original)


if __name__ == "__main__":
    unittest.main()
