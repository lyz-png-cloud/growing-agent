"""Pair-bound dimension evidence; labels are engineering regression fixtures."""

import unittest

from behavior_identity import evaluate_structured_proposal, identify_behavior, verified_claim_identity


def records(quote):
    return [dict(role="assistant", quote=quote, influenced=False, turn_id=(8, index * 2)) for index in range(3)]


class ConcreteClaimIdentityTests(unittest.TestCase):
    def assert_scoped(self, text, quote, accepted):
        self.assertEqual(verified_claim_identity(text, records(quote)) is not None, accepted)
        result = evaluate_structured_proposal(dict(text=text, category="behavior", confidence=0.8), records(quote), [])
        self.assertEqual(result.get("status") == "active", accepted)

    def test_unrelated_whole_quote_properties_cannot_support_scope(self):
        cases = [
            ("Compare alternatives by cost.", "Option A lasts 2 hours; option B lasts 6 hours. The total conference budget is $100."),
            ("Compare alternatives by cost and speed.", "Option A costs $10; option B costs $20. Our previous project ran faster."),
            ("Compare alternatives by cost.", "Option A costs $10 and lasts 2 hours; option B lasts 6 hours."),
            ("Compare alternatives by cost and speed.", "Option A costs $10. Our previous project ran faster; option B costs $20. Our old project ran slower."),
            ("Compare alternatives by cost and speed.", "Option A costs $10, our previous project ran faster; option B costs $20, our old project ran slower."),
            ("Compare alternatives by cost and speed.", "Option A costs $10 and our previous project ran faster; option B costs $20 and our old project ran slower."),
            ("Compare alternatives by cost and speed.", "Option A costs $10 and our previous project ran faster and is slower; option B costs $20 and our old project ran slower and is faster."),
            ("Compare alternatives by cost.", "Option A costs $10 and lasts 2 hours; option B lasts 6 hours. The total conference budget is $100."),
            ("Compare alternatives by cost.", "Option A costs $10 and lasts 2 hours; option B lasts 6 hours. The total conference budget is $100 and the price is $200."),
            ("Compare alternatives by cost.", "Option A costs $10 and is slower than option B; option B lasts 6 hours."),
        ]
        for text, quote in cases:
            with self.subTest(quote=quote):
                self.assert_scoped(text, quote, False)

    def test_scopes_cannot_borrow_a_different_alternative_pair(self):
        quote = "Option A costs $10; option B costs $20. Plan C is faster; plan D is slower."
        self.assert_scoped("Compare alternatives by cost and speed.", quote, False)

    def test_same_pair_actual_cost_and_speed_values_support_scope(self):
        self.assert_scoped("Compare alternatives by cost.", "Option A costs $10; option B costs $20.", True)
        self.assert_scoped("Compare alternatives by cost.", "Option A costs $10.50; option B costs $20.75.", True)
        self.assert_scoped("Compare alternatives by cost and speed.",
                           "Option A costs $10 and is slower; option B costs $20 and is faster.", True)
        self.assert_scoped("Compare alternatives by cost and duration.",
                           "Option A costs $10 and lasts 2 hours; option B costs $20 and lasts 6 hours.", True)

    def test_explicit_relative_fact_can_support_its_actual_dimension(self):
        self.assert_scoped("Compare alternatives by cost.", "方案 A 比方案 B 节省100元。", True)
        self.assert_scoped("Compare alternatives by cost.", "Option A is cheaper than option B and costs $10 less.", True)
        self.assert_scoped("Compare alternatives by cost and speed.",
                           "Option A costs $10 and is slower than option B; option B costs $20.", True)

    def test_constraints_require_checks_for_both_actual_alternatives(self):
        self.assert_scoped("Compare alternatives against task constraints.",
                           "Option A costs $10 and meets the deadline; option B costs $20 and exceeds the deadline.", True)
        self.assert_scoped("Compare alternatives against task constraints.",
                           "Option A costs $10; option B costs $20. The deadline is 4 hours.", False)
        self.assert_scoped("Compare alternatives against task constraints.",
                           "Option A costs $10 and meets the deadline; option B costs $20.", False)
        self.assert_scoped("Compare alternatives against task constraints.",
                           "设备 G 初始成本低但不可行，设备 H 成本更高且是唯一满足限制的合法选项。", True)

    def test_generic_unscoped_identity_is_unchanged(self):
        quote = "Option A lasts 2 hours; option B lasts 6 hours. The total conference budget is $100."
        self.assertEqual(identify_behavior("Compare alternatives.", records(quote)), "compare")
        self.assert_scoped("Compare alternatives.", quote, True)


if __name__ == "__main__":
    unittest.main()
