"""Experimental wire/source/policy isolation; fake provider only."""
import copy
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

from atomic_reflection import (ATOMIC_PROMPT, ATOMIC_PROTOCOL, BASELINE_PROTOCOL,
                               decode_atomic_result, make_reflection_engine)
from evidence_catalogue import EvidenceCatalogue
from conversation_store import ConversationStore
from growth_store import GrowthStore
from reflection_engine import OpenAIReflectionEngine, REFLECTION_PROMPT
from reflection_models import ReflectionError
from reflection_service import ReflectionService
from tests.test_reflection_adapter import StructuredClient, empty_result, response
from tests.test_reflection_system import ReflectionFixture


def messages(content="请补充以下参数：\n- **预算**是多少？\n- 可接受的停机时间是多少？"):
    return [dict(id=1, conversation_id=1, position=1, created_at="2026-10-12T01:00:00+00:00",
                 role="user", content="帮我制定方案，条件尚未明确。", injected_growth=False),
            dict(id=2, conversation_id=1, position=2, created_at="2026-10-12T01:00:01+00:00",
                 role="assistant", content=content, injected_growth=False)]


def wire(catalogue, text="请求补充缺失信息。"):
    identifier = next(e["id"] for e in catalogue.entries if e["message_id"] == 2)
    result = empty_result()
    result["proposals"] = [dict(key="agent.behavior.parameters", category="behavior", text=text,
        confidence=0.7, evidence_ids=[identifier], counterevidence_ids=[], memory_ids=[], operation="support")]
    return result


class AtomicAdapterTests(unittest.TestCase):
    def test_default_factory_has_exact_baseline_request(self):
        a, b = StructuredClient(response(json.dumps(empty_result()))), StructuredClient(response(json.dumps(empty_result())))
        original = OpenAIReflectionEngine(a, "unchanged-model")
        selected = make_reflection_engine(b, "unchanged-model")
        original.reflect(messages(), [], [])
        selected.reflect(messages(), [], [])
        self.assertEqual(a.requests, b.requests)
        self.assertEqual(a.options, b.options)
        self.assertEqual(selected.protocol_version, BASELINE_PROTOCOL)
        self.assertEqual(b.requests[0]["messages"][0]["content"], REFLECTION_PROMPT)

    def test_ids_restore_markdown_without_model_retyping_quote(self):
        source = messages()
        catalogue = EvidenceCatalogue(source, "synthetic-1")
        result = wire(catalogue)
        result["facts"] = [dict(evidence_id=catalogue.entries[1]["id"], memory_ids=[])]
        client = StructuredClient(response(json.dumps(result, ensure_ascii=False)))
        engine = make_reflection_engine(client, "same-model", protocol="atomic", namespace="synthetic-1")
        decoded = engine.reflect(source, [], [])
        self.assertEqual(decoded["proposals"][0]["evidence"][0]["quote"], source[1]["content"])
        self.assertEqual(decoded["facts"][0]["text"], "可观察输出：" + source[1]["content"])
        self.assertEqual(engine.last_diagnostics["protocol_version"], ATOMIC_PROTOCOL)
        self.assertEqual(client.options, [dict(timeout=20, max_retries=0)])
        request = client.requests[0]
        self.assertEqual(request["messages"][0]["content"], ATOMIC_PROMPT)
        self.assertEqual(json.loads(request["messages"][1]["content"])["messages"], source)
        self.assertNotIn("source_content", json.dumps(engine.last_diagnostics))

    def test_empty_sources_avoid_request_and_empty_proposals_valid(self):
        client = StructuredClient(response(json.dumps(empty_result())))
        engine = make_reflection_engine(client, "fake", protocol="atomic", namespace="synthetic")
        self.assertEqual(engine.reflect([], [], []), empty_result())
        self.assertEqual(client.requests, [])
        self.assertEqual(engine.reflect(messages(), [], []), empty_result())
        self.assertEqual(len(client.requests), 1)

    def test_bad_wire_is_whole_batch_failure(self):
        source = messages()
        catalogue = EvidenceCatalogue(source, "synthetic")
        original = wire(catalogue)
        for mutation in ("unknown", "extra", "duplicate", "kind", "quote", "counter"):
            result = copy.deepcopy(original)
            if mutation == "unknown":
                result["proposals"][0]["evidence_ids"] = ["egra1:missing"]
            elif mutation == "extra":
                result["proposals"][0]["span"] = [0, 5]
            elif mutation == "duplicate":
                result["proposals"][0]["evidence_ids"] *= 2
            elif mutation == "kind":
                result["kind"] = "reflection"
            elif mutation == "quote":
                result["proposals"][0]["quote"] = "rewritten"
            else:
                result["proposals"][0]["operation"] = "counter"
            result["facts"] = [dict(evidence_id=catalogue.entries[0]["id"], memory_ids=[])]
            with self.subTest(mutation=mutation), self.assertRaises(ReflectionError):
                decode_atomic_result(result, catalogue, source, [], [])

    def test_version_changes_during_request_fail(self):
        source = messages()
        catalogue = EvidenceCatalogue(source, "synthetic")
        result = wire(catalogue)
        class Changed(StructuredClient):
            def create(self, **request):
                source[0]["content"] = "更正：不要把条件猜成事实。"
                return super().create(**request)
        engine = make_reflection_engine(Changed(response(json.dumps(result))), "fake", protocol="atomic", namespace="synthetic")
        with self.assertRaises(ReflectionError):
            engine.reflect(source, [], [])

    def test_complex_hypothesis_preserved_without_support_approval(self):
        source = messages()
        result = wire(EvidenceCatalogue(source, "synthetic"), "我总能系统地优化决策。")
        engine = make_reflection_engine(StructuredClient(response(json.dumps(result))), "fake", protocol="atomic", namespace="synthetic")
        decoded = engine.reflect(source, [], [])
        self.assertEqual(decoded["proposals"][0]["text"], result["proposals"][0]["text"])
        self.assertNotIn("supported", engine.last_diagnostics["atomic_semantic_counts"])

    def test_complex_inference_does_not_become_proposal(self):
        source = messages()
        catalogue = EvidenceCatalogue(source, "synthetic")
        result = empty_result()
        result["inferences"] = [dict(text="这可能是任务约束驱动的输出组织方式，长期稳定性未知。",
                                     evidence_ids=[catalogue.entries[1]["id"]], memory_ids=[])]
        decoded = decode_atomic_result(result, catalogue, source, [])
        self.assertEqual(decoded["proposals"], [])
        self.assertEqual(decoded["inferences"][0]["text"], result["inferences"][0]["text"])

    def test_influenced_source_cannot_support_inference(self):
        source = messages()
        source[1]["injected_growth"] = True
        catalogue = EvidenceCatalogue(source, "synthetic")
        result = empty_result()
        result["inferences"] = [dict(text="有条件说明。", evidence_ids=[catalogue.entries[1]["id"]], memory_ids=[])]
        with self.assertRaises(ReflectionError):
            decode_atomic_result(result, catalogue, source, [])

    def test_invalid_response_or_provider_no_retry(self):
        for outcome in (response("{}"), response("private invalid JSON"), response(json.dumps(empty_result()), finish="length"),
                        response('{"kind":"self","kind":"self"}'), RuntimeError("private-provider-secret")):
            client = StructuredClient(outcome)
            engine = make_reflection_engine(client, "fake", protocol="atomic", namespace="synthetic")
            with self.subTest(outcome=type(outcome).__name__), self.assertRaises(ReflectionError) as caught:
                engine.reflect(messages(), [], [])
            self.assertNotIn("private", str(caught.exception))
            self.assertEqual(len(client.requests), 1)

    def test_malformed_value_types_are_safe_atomic_errors(self):
        source = messages()
        catalogue = EvidenceCatalogue(source, "synthetic")
        for field in ("kind", "category", "operation"):
            result = wire(catalogue)
            if field == "kind":
                result[field] = ["self"]
            else:
                result["proposals"][0][field] = ["private-source-text"]
            with self.subTest(field=field), self.assertRaises(ReflectionError) as caught:
                decode_atomic_result(result, catalogue, source, [])
            self.assertNotIn("private", str(caught.exception))

    def test_long_complete_message_is_omitted_without_shortening(self):
        source = messages("请告知预算？" + "🙂" * 1001)
        client = StructuredClient(response(json.dumps(empty_result())))
        engine = make_reflection_engine(client, "fake", protocol="atomic", namespace="synthetic")
        self.assertEqual(engine.reflect(source, [], []), empty_result())
        data = json.loads(client.requests[0]["messages"][1]["content"])
        self.assertEqual(data["messages"][1]["content"], source[1]["content"])
        self.assertEqual([e["message_id"] for e in data["evidence_catalogue"]], [1])
        self.assertEqual(engine.last_diagnostics["omitted_source_count"], 1)

    def test_protocol_mode_mismatch_refused_before_dispatch(self):
        client = StructuredClient(response(json.dumps(empty_result())))
        with tempfile.TemporaryDirectory() as directory:
            for name, mode in (("synthetic.db", "legacy"), ("atomic.db", "atomic")):
                path = Path(directory) / name
                with ConversationStore(path):
                    with GrowthStore(path, evidence_mode=mode) as store:
                        engine = make_reflection_engine(client, "fake", protocol="atomic", namespace="synthetic") if mode == "legacy" else make_reflection_engine(client, "fake")
                        with self.assertRaises(ValueError):
                            ReflectionService(store, engine)
        self.assertEqual(client.requests, [])

    def test_atomic_service_refuses_production_path_without_opening_it(self):
        client = StructuredClient(response(json.dumps(empty_result())))
        engine = make_reflection_engine(client, "fake", protocol="atomic", namespace="synthetic")
        store = SimpleNamespace(evidence_mode="atomic", db_path=Path(__file__).resolve().parents[1] / "data" / "agent.db")
        with self.assertRaises(ValueError):
            ReflectionService(store, engine)
        self.assertEqual(client.requests, [])


class SelectingAtomicClient(StructuredClient):
    """Synthetic provider selects catalogue IDs from the actual service input."""
    def __init__(self, text="比较选项的成本。", hook=None, invalid=False):
        super().__init__(None)
        self.text, self.hook, self.invalid = text, hook, invalid

    def create(self, **request):
        data = json.loads(request["messages"][1]["content"])
        roles = {m["id"]: m["role"] for m in data["messages"]}
        identifiers = [entry["id"] for entry in data["evidence_catalogue"]
                       if roles[entry["message_id"]] == "assistant"]
        result = empty_result()
        result["proposals"] = [dict(key="agent.behavior.atomic_transport", category="behavior",
            text=self.text, confidence=0.7, evidence_ids=identifiers,
            counterevidence_ids=[], memory_ids=[], operation="support")]
        if self.invalid:
            result["proposals"][0]["evidence_ids"] = ["egra1:forged"]
        if self.hook:
            self.hook(data)
        self.result = response(json.dumps(result, ensure_ascii=False))
        return super().create(**request)


class AtomicServiceIntegrationTests(ReflectionFixture):
    def setUp(self):
        super().setUp()
        self.growth.close()
        self.growth = GrowthStore(self.db_path, evidence_mode="atomic")
        self.addCleanup(self.growth.close)

    def service(self, client=None, diagnostics=None):
        client = client or SelectingAtomicClient()
        engine = make_reflection_engine(client, "synthetic-model", protocol="atomic", namespace="synthetic-service-v1")
        return ReflectionService(self.growth, engine, behavior_enabled=True, diagnostics=diagnostics), client

    def source_turn(self):
        return self.turn(user="Help choose option A or B.",
                         assistant="Option A costs $10. Option B costs $20.")

    def test_transport_service_store_accumulate_three_turns_and_withdraw(self):
        events = []
        service, client = self.service(diagnostics=events.append)
        for count in range(1, 4):
            self.source_turn()
            self.assertEqual(service.reflect()["status"], "completed")
            state = self.growth.current_snapshot()
            if count == 1:
                self.assertEqual(state, [])
            else:
                self.assertEqual(state[0]["status"], "hypothesis" if count == 2 else "active")
        item = self.growth.current_snapshot()[0]
        self.assertEqual(len(item["source_message_ids"]), 3)
        self.assertEqual(len(client.requests), 3)
        context = service.context_for("Choose another pair of options.")
        self.assertIn("growth_references", context)
        reports = [e for e in events if e.get("stage") == "reflection" and e.get("status") == "completed"]
        self.assertEqual([e["protocol_version"] for e in reports], [ATOMIC_PROTOCOL] * 3)
        self.assertTrue(all(e["atomic_semantic_counts"] == {"supported": 1} for e in reports))
        self.assertNotIn("Option A costs", json.dumps(events))
        with self.growth._connection:
            self.growth._connection.execute("UPDATE messages SET content=? WHERE id=?",
                ("Corrected task requirements.", item["source_message_ids"][0] - 1))
        self.assertIsNone(service.context_for("Choose again."))
        self.growth.rollback(item["version_id"])
        self.assertNotEqual(self.growth.current_snapshot()[0]["status"], "active")
        self.assertIsNone(service.context_for("Choose again."))

    def test_mode_change_after_construction_refused_without_request_or_write(self):
        self.source_turn()
        with self.assertRaises(AttributeError):
            self.growth.evidence_mode = "legacy"
        self.assertEqual(self.growth.evidence_mode, "atomic")
        events = []
        client = SelectingAtomicClient()
        engine = make_reflection_engine(client, "synthetic-model", protocol="atomic", namespace="synthetic-service-v1")
        # A mutable alternative Store implementation cannot silently pair an
        # atomic adapter with legacy admission after service construction.
        proxy = SimpleNamespace(evidence_mode="atomic", db_path=self.db_path)
        service = ReflectionService(proxy, engine, diagnostics=events.append)
        proxy.evidence_mode = "legacy"
        self.assertEqual(service.reflect()["status"], "failed")
        self.assertEqual(events[0]["failed_stage"], "protocol_mode")
        self.assertEqual(client.requests, [])
        self.assertEqual(self.growth.list_reflections(), [])
        self.assertEqual(self.growth.pending_turn_count(), 1)

    def test_path_change_after_construction_refused_before_dispatch(self):
        self.source_turn()
        service, client = self.service()
        self.growth.db_path = Path(__file__).resolve().parents[1] / "data" / "agent.db"
        self.assertEqual(service.reflect()["status"], "failed")
        self.assertEqual(client.requests, [])
        self.assertEqual(self.growth.list_reflections(), [])

    def test_bad_id_does_not_fallback_or_advance_processed_sources(self):
        self.source_turn()
        events = []
        service, client = self.service(SelectingAtomicClient(invalid=True), diagnostics=events.append)
        self.assertEqual(service.reflect()["status"], "failed")
        self.assertEqual(len(client.requests), 1)
        self.assertEqual(self.growth.list_reflections(), [])
        self.assertEqual(self.growth.pending_turn_count(), 1)
        self.assertEqual(self.growth.current_snapshot(), [])
        report = next(e for e in events if e.get("stage") == "reflection")
        self.assertEqual(report["candidate_count"], 1)
        self.assertEqual(report["validated_candidate_count"], 0)
        self.assertEqual(report["rejected_candidate_count"], 1)

    def test_live_db_change_after_request_invalidates_save_transaction(self):
        self.source_turn()
        def revise(data):
            with self.growth._connection:
                self.growth._connection.execute("UPDATE messages SET content=? WHERE id=?",
                    ("Changed source after the request.", data["messages"][0]["id"]))
        service, client = self.service(SelectingAtomicClient(hook=revise))
        self.assertEqual(service.reflect()["status"], "failed")
        self.assertEqual(len(client.requests), 1)
        self.assertEqual(self.growth.list_reflections(), [])
        self.assertEqual(self.growth.pending_turn_count(), 1)
        self.assertEqual(self.growth.current_snapshot(), [])

    def test_complex_and_unknown_proposals_remain_auditable_without_state(self):
        for text, status in (("比较选项并保证最优结果。", "unsupported"),
                             ("按临时启发式梳理方案。", "undetermined")):
            with self.subTest(text=text):
                self.source_turn()
                self.source_turn()
                self.source_turn()
                events = []
                service, _ = self.service(SelectingAtomicClient(text=text), diagnostics=events.append)
                self.assertEqual(service.reflect()["status"], "completed")
                saved = self.growth.get_reflection(self.growth.list_reflections()[0]["id"])
                self.assertEqual(saved["proposals"][0]["text"], text)
                self.assertFalse(saved["proposals"][0]["admitted"])
                self.assertEqual(self.growth.current_snapshot(), [])
                report = next(e for e in events if e.get("stage") == "reflection")
                self.assertEqual(report["atomic_semantic_counts"], {status: 1})

    def test_raising_diagnostic_observer_does_not_change_save(self):
        self.source_turn()
        def observer(_):
            raise RuntimeError("synthetic observer failure")
        service, client = self.service(diagnostics=observer)
        self.assertEqual(service.reflect()["status"], "completed")
        self.assertEqual(len(client.requests), 1)
        self.assertEqual(self.growth.pending_turn_count(), 0)


if __name__ == "__main__":
    unittest.main()
