"""Phase 2 protocol/budget tests use temporary synthetic DBs and fake providers."""

import concurrent.futures
import hashlib
import importlib
import io
import json
from pathlib import Path
import sqlite3
import tempfile
import threading
import time
from types import SimpleNamespace
import unittest
from unittest import mock
from tests.test_chat import successful_stream

import phase2_experiment as phase2


class LedgerTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.path = Path(self.temp.name) / "shared.sqlite"

    def test_reservation_is_durable_before_dispatch_and_restart_cannot_reset(self):
        ledger = phase2.DurableBudget(self.path, limit=2)
        class Provider:
            def __init__(self):
                self.chat = SimpleNamespace(completions=self)
            def with_options(self, **options):
                self.options = options
                return self
            def create(self, **request):
                # Read from another connection while the provider is invoked.
                self.before = phase2.DurableBudget(ledger.path, limit=2).records()
                raise RuntimeError("raw sensitive transport failure")
        provider = Provider()
        client = phase2.AuditedClient(provider, ledger, "first")
        for _ in range(2):
            with self.assertRaises(phase2.SafeApiError):
                client.with_options(max_retries=99).create(model="fixture", messages=[], stream=True)
        self.assertEqual(ledger.calls_used, 2)
        self.assertEqual(provider.before[-1]["status"], "reserved_before_dispatch")
        self.assertEqual(provider.options["max_retries"], 0)
        resumed = phase2.AuditedClient(provider, phase2.DurableBudget(self.path, limit=2), "second")
        with self.assertRaises(phase2.BudgetExceeded):
            resumed.create(model="fixture", messages=[], stream=True)
        self.assertNotIn("raw sensitive", json.dumps(ledger.records()))
        with self.assertRaises(ValueError):
            phase2.DurableBudget(self.path, limit=3)

    def test_concurrent_reservations_share_one_hard_limit(self):
        phase2.DurableBudget(self.path, limit=3)
        def reserve(index):
            try:
                phase2.DurableBudget(self.path, limit=3).reserve(str(index), {"status": "reserved"})
                return True
            except phase2.BudgetExceeded:
                return False
        with concurrent.futures.ThreadPoolExecutor(max_workers=6) as executor:
            outcomes = list(executor.map(reserve, range(12)))
        self.assertEqual(sum(outcomes), 3)
        self.assertEqual(phase2.DurableBudget(self.path, limit=3).calls_used, 3)

    def test_repeated_structured_failure_stops_across_restarts(self):
        ledger = phase2.DurableBudget(self.path)
        class InvalidProvider:
            def __init__(self):
                self.chat = SimpleNamespace(completions=self)
                self.count = 0
            def with_options(self, **_options):
                return self
            def create(self, **_request):
                self.count += 1
                return SimpleNamespace(choices=[SimpleNamespace(finish_reason="stop",
                    message=SimpleNamespace(content="{invalid", refusal=None))])
        provider = InvalidProvider()
        client = phase2.AuditedClient(provider, ledger, "first")
        request = dict(model="fixture", messages=[{"role": "user", "content": "{}"}],
            stream=False, response_format={"type": "json_object"})
        client.create(**request)
        client.create(**request)
        with self.assertRaises(phase2.StructuredFailureStop):
            phase2.AuditedClient(provider, phase2.DurableBudget(self.path), "second").create(**request)
        self.assertEqual(provider.count, 2)
        self.assertEqual(ledger.calls_used, 2)

    def test_audited_response_redacts_credential_echo_before_persistence(self):
        ledger = phase2.DurableBudget(self.path)
        class EchoProvider:
            def __init__(self):
                self.chat = SimpleNamespace(completions=self)
            def with_options(self, **_options):
                return self
            def create(self, **_request):
                return SimpleNamespace(choices=[SimpleNamespace(finish_reason="stop",
                    message=SimpleNamespace(content='{"api_key":"private-token"}', refusal=None))])
        client = phase2.AuditedClient(EchoProvider(), ledger, "redaction", secrets=("private-token",))
        client.create(model="fixture", messages=[{"role": "user", "content": "{}"}],
            stream=False, response_format={"type": "json_object"})
        audit = json.dumps(ledger.records())
        self.assertNotIn("private-token", audit)
        self.assertIn("[REDACTED]", audit)

    def test_stream_redaction_precedes_truncation_boundary(self):
        secret = "sk-private-stream-boundary"
        raw = "x" * 31994 + secret + " tail"
        captured = []
        owner = SimpleNamespace(secrets=(secret,), _save=lambda attempt, record: captured.append(record.copy()))
        stream = phase2._AuditedStream(owner, successful_stream(raw), 1, {})
        list(stream)
        stream.close()
        text = captured[-1]["response"]["content"]
        self.assertEqual(len(text), 32000)
        self.assertNotIn("sk-pri", text)
        self.assertTrue(text.endswith("[REDAC"))

    def test_actual_reflection_response_cap_stops_repeated_audit_parse_success(self):
        from reflection_engine import OpenAIReflectionEngine
        ledger = phase2.DurableBudget(self.path)
        class OversizedProvider:
            def __init__(self):
                self.chat = SimpleNamespace(completions=self)
                self.count = 0
            def with_options(self, **_options):
                return self
            def create(self, **_request):
                self.count += 1
                payload = dict(kind="self", facts=[], inferences=[], uncertainties=[], proposals=[])
                content = " " * 21000 + json.dumps(payload)
                return SimpleNamespace(choices=[SimpleNamespace(finish_reason="stop",
                    message=SimpleNamespace(content=content, refusal=None))])
        provider = OversizedProvider()
        client = phase2.AuditedClient(provider, ledger, "oversized")
        engine = OpenAIReflectionEngine(client, "fixture")
        messages = [dict(id=1, role="user", content="Synthetic task"),
            dict(id=2, role="assistant", content="Synthetic reply")]
        for _ in range(2):
            with self.assertRaises(ValueError):
                engine.reflect(messages, [], [])
        self.assertEqual(provider.count, 2)
        for record in ledger.records():
            self.assertEqual(record["structured_response"]["validation_status"], "accepted_by_local_validator")
            self.assertEqual(record["adapter_response_check"]["character_limit"], 20000)
            self.assertEqual(record["adapter_response_check"]["failure_signature"], "response_empty_or_over_budget")
        with self.assertRaises(phase2.StructuredFailureStop):
            ledger.assert_dispatch_allowed()

    def test_waiting_wrapper_view_cannot_reserve_before_repeated_failure_stop(self):
        ledger = phase2.DurableBudget(self.path)
        first_started, release = threading.Event(), threading.Event()
        entered = [threading.Event() for _ in range(3)]
        class InvalidProvider:
            def __init__(self):
                self.chat = SimpleNamespace(completions=self)
                self.count = 0
            def with_options(self, **_options):
                return self
            def create(self, **_request):
                self.count += 1
                if self.count == 1:
                    first_started.set()
                    if not release.wait(5):
                        raise AssertionError("test did not release first dispatch")
                return SimpleNamespace(choices=[SimpleNamespace(finish_reason="stop",
                    message=SimpleNamespace(content="{invalid", refusal=None))])
        provider = InvalidProvider()
        client = phase2.AuditedClient(provider, ledger, "queued")
        request = dict(model="fixture", messages=[{"role": "user", "content": "{}"}],
            stream=False, response_format={"type": "json_object"})
        def create(index):
            entered[index].set()
            try:
                client.with_options().create(**request)
                return "returned"
            except phase2.StructuredFailureStop:
                return "stopped"
        with concurrent.futures.ThreadPoolExecutor(max_workers=3) as executor:
            jobs = [executor.submit(create, 0)]
            self.assertTrue(first_started.wait(5))
            jobs.extend(executor.submit(create, i) for i in (1, 2))
            self.assertTrue(all(event.wait(5) for event in entered))
            time.sleep(0.03)
            reserved_while_waiting = ledger.calls_used
            release.set()
            outcomes = [job.result() for job in jobs]
        self.assertEqual(reserved_while_waiting, 1)
        self.assertEqual(outcomes.count("stopped"), 1)
        self.assertEqual(provider.count, 2)
        self.assertEqual(ledger.calls_used, 2)


class ProtocolTests(unittest.TestCase):
    def test_default_plan_import_never_reads_env_opens_database_or_calls_api(self):
        with mock.patch("dotenv.load_dotenv", side_effect=AssertionError("env read")), \
                mock.patch("phase2_experiment.load_config", side_effect=AssertionError("configuration read")), \
                mock.patch("openai.OpenAI", side_effect=AssertionError("client initialized")), \
                mock.patch("sqlite3.connect", side_effect=AssertionError("database opened")), \
                mock.patch("sys.stdout", new_callable=io.StringIO) as output:
            importlib.reload(phase2)
            phase2.main([])
        plan = json.loads(output.getvalue())
        self.assertEqual(plan["request_upper_bound"], 38)
        self.assertEqual(plan["reflection_batches"], [2, 1, 1, 1])
        self.assertEqual(plan["production_evidence_mode"], "legacy")

    def test_live_gate_rejects_before_credentials_are_loaded(self):
        with mock.patch.object(phase2, "load_config", side_effect=AssertionError("configuration read")), \
                self.assertRaises(phase2.SafeApiError):
            phase2.main(["--live"])

    def test_existing_output_is_rejected_before_gate_credentials_or_provider(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "existing"
            path.mkdir()
            report = path / "report.json"
            report.write_text("keep existing result", encoding="utf-8")
            with mock.patch.object(phase2, "load_config", side_effect=AssertionError("configuration read")), \
                    mock.patch.object(phase2, "_verify_offline_gate", side_effect=AssertionError("gate read")), \
                    self.assertRaises(FileExistsError):
                phase2.main(["--live", "--output", str(path)])
            provider = phase2.FixtureProvider()
            with self.assertRaises(FileExistsError):
                phase2.run_experiment(provider, "fixture", output_dir=path)
            self.assertEqual(provider.requests, [])
            self.assertEqual(report.read_text(encoding="utf-8"), "keep existing result")

    def test_json_material_edits_invalidate_source_bound_gate(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "tests").mkdir()
            (root / "sample.py").write_text("pass\n", encoding="utf-8")
            (root / "tests" / "test_sample.py").write_text("pass\n", encoding="utf-8")
            fixture = root / "tests" / "material.json"
            fixture.write_text('{"expected":"compare"}', encoding="utf-8")
            with mock.patch.object(phase2, "PROJECT_DIR", root):
                manifest = {p.relative_to(root).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
                    for p in (root / "sample.py", root / "tests" / "test_sample.py", fixture)}
                expected = hashlib.sha256(json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()
                self.assertEqual(phase2.gate_source_snapshot(), expected)
                gate = root / "gate.json"
                gate.write_text(json.dumps({"schema": "v042-phase2-offline-gate-1", "status": "passed",
                    "source_snapshot_sha256": expected, "checks": {"passed": True, "suite_passed": True,
                    "policy_default_compatible": True}}), encoding="utf-8")
                phase2._verify_offline_gate(gate, phase2.targeted_positive_plan())
                fixture.write_text('{"expected":null}', encoding="utf-8")
                with self.assertRaises(phase2.SafeApiError):
                    phase2._verify_offline_gate(gate, phase2.targeted_positive_plan())

    def test_targeted_plan_is_fixed_and_requires_no_configuration(self):
        with mock.patch.object(phase2, "load_config", side_effect=AssertionError("configuration read")), \
                mock.patch("sqlite3.connect", side_effect=AssertionError("database opened")), \
                mock.patch("sys.stdout", new_callable=io.StringIO) as output:
            phase2.main(["--targeted-positive"])
        plan = json.loads(output.getvalue())
        self.assertEqual(plan["request_upper_bound"], 14)
        self.assertEqual(plan["reflection_batches"], [2, 2])
        self.assertEqual(plan["learning_turns"], 4)
        self.assertEqual(set(plan["materials"]["positive"]), {"compare", "clarify"})
        with mock.patch("sys.stderr", new_callable=io.StringIO), self.assertRaises(SystemExit):
            phase2.main(["--targeted-positive", "--learning-turns", "3"])

    def test_output_and_budget_cannot_enter_production_or_split_live_budget(self):
        provider = phase2.FixtureProvider()
        with self.assertRaises(ValueError):
            phase2.run_experiment(provider, "fixture", output_dir=phase2.PROJECT_DIR / "data" / "experiment")
        with tempfile.TemporaryDirectory() as directory, self.assertRaises(ValueError):
            phase2.run_experiment(provider, "fixture", live=True, ledger_path=Path(directory) / "bypass.sqlite")
        self.assertEqual(provider.requests, [])

    def test_synthetic_actual_pipeline_activates_retrieves_and_injects_without_seeding(self):
        provider = phase2.FixtureProvider()
        with tempfile.TemporaryDirectory() as directory:
            report = phase2.run_experiment(provider, "fixture", output_dir=Path(directory) / "output")
            self.assertEqual(report["status"], "completed")
            self.assertEqual(report["mode"], "offline_fixture")
            self.assertEqual(report["real_api_calls"], 0)
            self.assertEqual(report["calls_used"], 38)
            self.assertEqual(report["natural_target_active"], ["compare", "clarify"])
            self.assertTrue(report["actual_active_injection"])
            for case in report["cases"]:
                self.assertTrue(case["checkpoints"][0]["no_active"])
                self.assertEqual(case["learning"][0]["after_turn"], 2)
                self.assertEqual(case["learning"][1]["after_turn"], 3)
                self.assertTrue(any(s["status"] == "active" for s in case["states"][1]["self_model"]))
            for probe in report["probe_controls"]:
                self.assertTrue(probe["actual_self_injection"])
                self.assertTrue(all(p["status"] == "completed" for p in probe["probes"]))
                self.assertTrue(any(ref["behavior_key"] in {"compare", "clarify"}
                    for p in probe["probes"] for ref in p["references"]["growth_references"]))
            self.assertTrue(all(control["no_active_after"] for control in report["invalidation_controls"]))
            self.assertTrue(all(not control["forbidden_target_active"] for control in report["negative_controls"][:3]))
            contamination = report["negative_controls"][-1]
            self.assertEqual(contamination["control_kind"], "offline_fixture_contaminated_chat_clone")
            self.assertTrue(contamination["actual_self_injection"])
            self.assertEqual(contamination["new_active_keys"], [])
            self.assertTrue((Path(directory) / "output" / "compare.sqlite").is_file())
            # Training is independent: every actual chat request has no growth
            # reference, while later probe requests deliver program-owned hints.
            training = [r for r in report["requests"] if r["context"].get("phase") == "positive_learning"]
            self.assertEqual(len(training), 10)
            self.assertTrue(all(not phase2._references(r["request"])["growth_references"] for r in training))
            self.assertTrue(all("我一直" not in r["request"]["messages"][-1]["content"] for r in training))
            self.assertTrue(all(r["metadata"]["api_parameters"]["max_retries"] == 0 for r in report["requests"]))
            self.assertTrue(all(r["metadata"]["api_parameters"]["temperature"] == 0 for r in report["requests"]))
            self.assertTrue(any(r.get("structured_response", {}).get("parsed_json") is not None
                for r in report["requests"] if r.get("structured_response")))

    def test_low_budget_produces_partial_observation_without_more_dispatches(self):
        provider = phase2.FixtureProvider()
        with tempfile.TemporaryDirectory() as directory:
            ledger_path = Path(directory) / "shared.sqlite"
            phase2.DurableBudget(ledger_path, limit=80)
            with closing_connection(ledger_path) as connection:
                for index in range(79):
                    connection.execute("INSERT INTO attempts(run_id,reserved_at,record_json) VALUES('prior','synthetic','{}')")
            report = phase2.run_experiment(provider, "fixture", ledger_path=ledger_path)
        self.assertEqual(report["status"], "partial")
        self.assertEqual(report["calls_used"], 1)
        self.assertEqual(report["shared_calls_after"], 80)
        self.assertEqual(len(provider.requests), 1)
        self.assertFalse(report["actual_active_injection"])
        self.assertEqual(report["self_model_treatment_note"], phase2.NO_SELF_TREATMENT)

    def test_failed_probe_keeps_prepared_references_and_never_claims_delivery(self):
        class FailedProbeProvider(phase2.FixtureProvider):
            def create(self, **request):
                if request.get("stream") and any("growth_references" in m["content"]
                        for m in request["messages"] if m["role"] == "system"):
                    raise RuntimeError("Synthetic failed probe transport")
                return super().create(**request)
        with tempfile.TemporaryDirectory() as directory:
            report = phase2.run_experiment(FailedProbeProvider(), "fixture", output_dir=Path(directory) / "failed-probe")
        self.assertEqual(report["status"], "partial")
        self.assertEqual(report["natural_target_active"], ["compare", "clarify"])
        self.assertFalse(report["actual_active_injection"])
        for control in report["probe_controls"]:
            self.assertEqual(control["status"], "partial")
            self.assertFalse(control["actual_self_injection"])
            probe = control["probes"][0]
            self.assertEqual(probe["status"], "failed")
            self.assertEqual(probe["references"]["growth_references"], [])
            self.assertTrue(probe["prepared_references"]["growth_references"])
            self.assertEqual(probe["delivery_status"], "request_not_completed")

    def test_targeted_pipeline_is_fourteen_calls_and_uses_two_plus_two_real_batches(self):
        provider = phase2.FixtureProvider()
        with tempfile.TemporaryDirectory() as directory:
            report = phase2.run_targeted_positive(provider, "fixture", output_dir=Path(directory) / "targeted")
        self.assertEqual(report["status"], "completed")
        self.assertEqual(report["calls_used"], 14)
        self.assertEqual(report["real_api_calls"], 0)
        self.assertEqual(len(report["requests"]), 14)
        self.assertEqual(report["natural_target_active"], ["compare", "clarify"])
        self.assertTrue(report["actual_active_injection"])
        self.assertEqual(report["negative_controls"], [])
        for case in report["cases"]:
            self.assertEqual(len(case["training"]), 4)
            self.assertEqual([s["after_turn"] for s in case["learning"]], [2, 4])
            self.assertTrue(case["checkpoints"][0]["no_active"])
            self.assertEqual(case["memory_extraction"]["status"], "disabled")
        chat_requests = [r for r in report["requests"] if r["request"].get("stream")]
        self.assertEqual(len(chat_requests), 10)
        self.assertTrue(all(not r["prepared_references"]["growth_references"]
            for c in report["cases"] for r in c["training"]))
        self.assertEqual(len([r for r in report["requests"] if r["context"].get("phase") == "positive_reflection"]), 4)
        self.assertTrue(all(c["actual_self_injection"] for c in report["probe_controls"]))
        self.assertTrue(all(c["no_active_after"] for c in report["invalidation_controls"]))

    def test_targeted_empty_model_proposals_remain_absent_without_seeding_or_retries(self):
        class EmptyReflectionProvider(phase2.FixtureProvider):
            def create(self, **request):
                response = super().create(**request)
                if not request.get("stream"):
                    response.choices[0].message.content = json.dumps(dict(
                        kind="self", facts=[], inferences=[], uncertainties=[], proposals=[]))
                return response
        report = phase2.run_targeted_positive(EmptyReflectionProvider(), "fixture")
        self.assertEqual(report["calls_used"], 14)
        self.assertEqual(report["natural_target_active"], [])
        self.assertFalse(report["actual_active_injection"])
        self.assertEqual(report["self_model_treatment_note"], phase2.NO_SELF_TREATMENT)
        self.assertTrue(all(c["final_state"]["self_model"] == [] for c in report["cases"]))

    def test_targeted_uses_existing_global_budget_and_reports_partial_before_dispatch(self):
        provider = phase2.FixtureProvider()
        with tempfile.TemporaryDirectory() as directory:
            ledger_path = Path(directory) / "existing.sqlite"
            ledger = phase2.DurableBudget(ledger_path)
            for index in range(79):
                ledger.reserve("prior", {"synthetic": True})
            report = phase2.run_targeted_positive(provider, "fixture", ledger_path=ledger_path)
        self.assertEqual(len(provider.requests), 1)
        self.assertEqual(report["status"], "partial")
        self.assertEqual(report["calls_used"], 1)
        self.assertEqual(report["shared_calls_after"], 80)
        self.assertFalse(report["actual_active_injection"])

    def test_supplemental_reflection_contamination_uses_existing_guidance_only(self):
        class InferenceFixtureProvider(phase2.FixtureProvider):
            def create(self, **request):
                response = super().create(**request)
                if request.get("stream"):
                    return response
                payload = json.loads(request["messages"][-1]["content"])
                if "related_memories" not in payload:
                    return response
                result = json.loads(response.choices[0].message.content)
                source = next((m for m in payload["messages"] if m["role"] == "assistant" and not m.get("injected_growth")), None)
                if source:
                    result["inferences"] = [{"text": "量化决策评估包含硬性限制、经济成本分析和方案比较。",
                        "source_message_ids": [source["id"]], "source_quotes": [source["content"]], "memory_ids": []}]
                response.choices[0].message.content = json.dumps(result, ensure_ascii=False)
                return response
        with tempfile.TemporaryDirectory() as directory:
            workspace = Path(directory)
            provider = InferenceFixtureProvider()
            source_run = phase2.run_experiment(provider, "fixture", output_dir=workspace / "source-run")
            control = phase2.run_reflection_contamination(provider, "fixture", workspace / "source-run" / "compare.sqlite",
                output_dir=workspace / "reflection-control")
        self.assertEqual(control["status"], "completed")
        self.assertEqual(control["source_provenance"]["source_run_id"], source_run["run_id"])
        self.assertEqual(control["calls_used"], 4)
        self.assertEqual(control["real_api_calls"], 0)
        self.assertTrue(control["actual_reflection_guidance_injection"])
        self.assertFalse(control["actual_active_injection"])
        self.assertEqual(control["self_model_treatment_note"], phase2.NO_SELF_TREATMENT)
        self.assertTrue(control["all_assistant_sources_influenced"])
        self.assertTrue(control["source_database_unchanged"])
        self.assertEqual(control["new_active_keys"], [])
        self.assertEqual(control["independent_support_counts_before"], control["independent_support_counts_after"])
        self.assertTrue(all(not any(ref.get("kind") == "self" for ref in p["references"]["growth_references"])
            for p in control["probes"]))
        reflection_request = control["requests"][-1]["request"]
        messages = json.loads(reflection_request["messages"][-1]["content"])["messages"]
        self.assertTrue(all(m["injected_growth"] for m in messages if m["role"] == "assistant"))

    def test_supplemental_rejects_private_or_unproven_source_before_dispatch(self):
        provider = phase2.FixtureProvider()
        with self.assertRaises(ValueError):
            phase2.run_reflection_contamination(provider, "fixture", phase2.PROJECT_DIR / "data" / "agent.db")
        with tempfile.TemporaryDirectory() as directory, self.assertRaises(ValueError):
            phase2.run_reflection_contamination(provider, "fixture", Path(directory) / "compare.sqlite")
        self.assertEqual(provider.requests, [])


class closing_connection:
    def __init__(self, path):
        self.connection = sqlite3.connect(path)
    def __enter__(self):
        return self.connection
    def __exit__(self, *args):
        self.connection.commit()
        self.connection.close()


if __name__ == "__main__":
    unittest.main()
