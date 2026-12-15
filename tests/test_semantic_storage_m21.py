"""M2.1 structural observations retain the existing storage safety contract."""
from growth_store import GrowthStore
from reflection_service import ReflectionService
from tests.test_atomic_storage import AtomicFakeReflectionEngine
from tests.test_reflection_system import ReflectionFixture, proposal, reflection_result


SOURCE = "Nimbus-7 costs $12 per month; Cobalt-3 costs $24 per month."
KEY = "agent.behavior.m21_cost"


class M21SemanticStorageTests(ReflectionFixture):
    def setUp(self):
        super().setUp()
        self.growth.close()
        self.growth = GrowthStore(self.db_path, evidence_mode="atomic")
        self.addCleanup(self.growth.close)

    def reflect_turn(self, claim, source=SOURCE, user="Choose a suitable subscription."):
        self.turn(user=user, assistant=source)
        messages = self.growth.list_pending_turns()
        payload = reflection_result(proposals=[proposal(messages[1::2], key=KEY, text=claim)])
        result = ReflectionService(self.growth, AtomicFakeReflectionEngine(payload)).reflect()
        self.assertEqual(result["status"], "completed")

    def test_new_cost_structure_still_requires_three_distinct_turns(self):
        claim = "Compare the costs of alternatives."
        self.reflect_turn(claim)
        self.assertEqual(self.growth.current_snapshot(), [])
        self.reflect_turn(claim)
        self.assertEqual(self.growth.current_snapshot()[0]["status"], "hypothesis")
        self.reflect_turn(claim)
        state = self.growth.current_snapshot()[0]
        self.assertEqual(state["status"], "active")
        self.assertEqual(len(state["source_message_ids"]), 3)

    def test_named_local_observations_never_become_active(self):
        claim = "本轮我比较了Nimbus-7和Cobalt-3的成本。"
        for _ in range(3):
            self.reflect_turn(claim)
        state = self.growth.current_snapshot()[0]
        self.assertEqual(state["status"], "hypothesis")
        self.assertEqual(state["text"], claim)
        self.assertEqual(self.growth.context_claims(), [])

    def test_assistant_missing_declaration_cannot_manufacture_support(self):
        for _ in range(3):
            self.reflect_turn("Ask for missing task parameters.",
                              source="The weight is missing. How many kilograms is the package?",
                              user="Help me ship a parcel.")
        self.assertEqual(self.growth.current_snapshot(), [])

    def test_deadline_cannot_borrow_recovery_or_sampling_time(self):
        from atomic_claims import verify_atomic_claim
        from tests.test_semantic_evidence_m21 import rows
        for source in ("请告知允许停机时间。", "请提供采样时间。", "Please provide recovery time."):
            with self.subTest(source=source):
                self.assertNotEqual(verify_atomic_claim("本轮请求补充期限信息。", rows(source))["status"], "supported")

    def test_explicit_monetary_context_cannot_borrow_hours(self):
        from atomic_claims import verify_atomic_claim
        from tests.test_semantic_evidence_m21 import rows
        source = "Device L costs 10 hours. Device W costs 20 hours."
        claim = "Compare the costs of alternatives."
        self.assertEqual(verify_atomic_claim(claim, rows(source, user="Compare monetary costs."))["status"], "undetermined")
        self.assertEqual(verify_atomic_claim(claim, rows(source, user="Compare time costs."))["status"], "supported")
