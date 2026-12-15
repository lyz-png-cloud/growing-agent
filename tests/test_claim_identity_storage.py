"""A measured method cannot establish arbitrary extra semantic assertions."""

import unittest

from behavior_identity import (consolidation_identity, evaluate_structured_proposal,
                               identify_behavior, verified_claim_identity)
from tests.test_behavior_identity import ACTS, evidence, proposal
from tests import test_evidence_consolidation as fixtures
from reflection_models import ReflectionError, validate_reflection_result


class ConcreteClaimUnitTests(unittest.TestCase):
    def test_complete_json_with_call18_invalid_kind_remains_rejected(self):
        with self.assertRaises(ReflectionError):
            validate_reflection_result(dict(kind='reflection', facts=[], inferences=[], uncertainties=[], proposals=[]), [], [], [])

    def test_observed_abstract_method_does_not_establish_richer_claim(self):
        for text in (
            "Compare alternatives and always calculate every break-even point first.",
            "Compare options by cost and guarantee the optimal decision.",
            "每次比较方案时先计算盈亏平衡点再过滤所有硬性限制。",
            "在多方案成本决策场景中，倾向于列出完整测算公式、量化差额，并在需要权衡时补充盈亏平衡点等敏感性分析。",
            "通过比较选项证明我具有稳定成熟人格。",
        ):
            with self.subTest(text=text):
                self.assertEqual(identify_behavior(text, evidence(ACTS['compare'])), 'compare')
                self.assertIsNone(consolidation_identity(text))
                trace = {}
                decision = evaluate_structured_proposal(proposal(text=text), evidence(ACTS['compare']), [], trace=trace)
                self.assertNotEqual(decision.get('status'), 'active')
                self.assertEqual(trace['claim_scope_status'], 'unverified_specific_claim')

    def test_same_method_different_dimensions_have_different_identity(self):
        self.assertNotEqual(consolidation_identity('Compare alternatives by cost.'),
                            consolidation_identity('Compare alternatives by cost and speed.'))
        self.assertEqual(consolidation_identity('Compare alternatives by cost.'),
                         consolidation_identity('比较不同方案的成本。'))
        self.assertIsNone(verified_claim_identity('Compare alternatives by cost and speed.', evidence(ACTS['compare'])))

    def test_cost_and_duration_do_not_prove_constraint_checking(self):
        for text in ('比较方案的成本和限制。', 'Weigh options against the task constraints.'):
            with self.subTest(text=text):
                decision = evaluate_structured_proposal(proposal(text=text), evidence(ACTS['compare']), [])
                self.assertNotEqual(decision.get('status'), 'active')
        records = evidence('Option A costs $10 and exceeds the budget; option B costs $5 and meets the budget.')
        self.assertIsNotNone(verified_claim_identity('比较方案的成本和限制。', records))


class ConcreteClaimStorageTests(fixtures.ReflectionFixture):
    set_mode = fixtures.ConsolidationTests.set_mode
    batch = fixtures.ConsolidationTests.batch

    def test_same_key_method_different_specific_dimensions_do_not_merge(self):
        self.set_mode('structured')
        self.batch(2, text='Compare alternatives by cost.')
        self.batch(1, text='Compare alternatives by cost and speed.',
                   act='Option A costs $10 and is slower; option B costs $20 and is faster.')
        state = self.growth.current_snapshot()[0]
        self.assertEqual(state['status'], 'hypothesis')
        self.assertEqual(len(state['source_message_ids']), 2)

    def test_three_method_observations_cannot_activate_unsupported_rich_claim(self):
        self.set_mode('structured')
        self.batch(3, text='比较方案时总是先计算盈亏平衡点。')
        self.assertEqual(self.growth.current_snapshot()[0]['status'], 'hypothesis')
        self.assertEqual(self.growth.context_claims(), [])
