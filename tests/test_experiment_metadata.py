"""Reproducibility, delivery semantics and failure evidence with fake APIs only."""

import copy
import hashlib
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

import api_validation
import behavior_evaluation as behavior
import experiment_metadata as metadata
from tests.test_api_validation import RecordingClient
from tests.test_behavior_harness import SyntheticProvider


def response(content, **fields):
    return SimpleNamespace(choices=[SimpleNamespace(finish_reason="stop",
        message=SimpleNamespace(content=content, refusal=None))], **fields)


def extraction_request():
    return {"model": "actual-request-alias", "stream": False,
            "response_format": {"type": "json_object"}, "messages": [{"role": "user", "content":
                json.dumps({"messages": [{"id": 1, "role": "user", "content": "synthetic fact"}],
                            "existing_memories": []})}]}


class ExperimentMetadataTests(unittest.TestCase):
    def test_current_snapshot_and_material_hashes_do_not_use_old_artifacts_or_sensitive_files(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "tests").mkdir()
            (root / "module.py").write_bytes(b"value=1\n")
            (root / "tests" / "test_module.py").write_text("pass\n", encoding="utf-8")
            (root / ".env").write_text("API_KEY=private-marker", encoding="utf-8")
            (root / "old-source-manifest.json").write_text('{"sha256":"old-hash"}', encoding="utf-8")
            first = metadata.new_run_metadata(root, {"prompt": "synthetic"})
            second = metadata.new_run_metadata(root, {"prompt": "synthetic"})
            self.assertNotEqual(first["run_id"], second["run_id"])
            self.assertEqual(first["source_snapshot"]["id"], second["source_snapshot"]["id"])
            self.assertEqual(set(first["source_snapshot"]["files"]), {"module.py", "tests/test_module.py"})
            self.assertEqual(first["source_snapshot"]["files"]["module.py"], hashlib.sha256(b"value=1\n").hexdigest())
            (root / "module.py").write_bytes(b"value=2\n")
            third = metadata.new_run_metadata(root, {"prompt": "synthetic changed"})
            self.assertNotEqual(first["source_snapshot"]["id"], third["source_snapshot"]["id"])
            self.assertNotEqual(first["test_materials_sha256"], third["test_materials_sha256"])
            self.assertNotIn("private-marker", json.dumps(first))

    def test_missing_usage_and_revision_are_null_and_returned_model_is_not_a_revision(self):
        client = api_validation.BudgetClient(RecordingClient(response=response('{"memories":[]}', model="provider-alias")))
        client.create(**extraction_request())
        event = client.events[0]
        self.assertEqual(event["model_request_alias"], "actual-request-alias")
        self.assertIsNone(event["token_usage"])
        self.assertEqual(event["token_usage_status"], "unavailable")
        self.assertIsNone(event["provider_model_revision"])
        self.assertEqual(event["provider_revision_status"], "unavailable")
        self.assertEqual(event["api_parameters"]["temperature"], 0)
        self.assertEqual(event["api_parameters"]["timeout"], 20)
        self.assertTrue(event["started_at"] and event["ended_at"])

    def test_explicit_usage_revision_and_fingerprint_are_separate(self):
        client = api_validation.BudgetClient(RecordingClient(response=response('{"memories":[]}',
            usage=SimpleNamespace(prompt_tokens=21, completion_tokens=8, total_tokens=29),
            model="alias", model_revision="explicit-provider-revision", system_fingerprint="backend-fingerprint")))
        client.create(**extraction_request())
        self.assertEqual(client.events[0]["token_usage"], {"prompt_tokens": 21, "completion_tokens": 8, "total_tokens": 29})
        self.assertEqual(client.events[0]["provider_model_revision"], "explicit-provider-revision")
        self.assertEqual(client.events[0]["provider_system_fingerprint"], "backend-fingerprint")

    def test_nested_budget_records_the_effective_provider_parameters(self):
        raw = RecordingClient(response=response('{"memories":[]}'))
        provider_budget = api_validation.BudgetClient(raw, temperature=0.6, max_output_tokens=512, timeout=7)
        outer = behavior.EvaluationClient(provider_budget, max_calls=1, temperature=0, max_output_tokens=1600, timeout=20)
        outer.create(**extraction_request())
        self.assertEqual(outer.events[0]["api_parameters"]["temperature"], raw.requests[0]["temperature"])
        self.assertEqual(outer.events[0]["api_parameters"]["max_tokens"], 512)
        self.assertEqual(outer.events[0]["api_parameters"]["timeout"], 7)

    def test_stream_terminal_usage_is_observed_without_requesting_extra_chunks_or_changing_parameters(self):
        class Stream:
            def __iter__(self):
                yield SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content="synthetic"))])
                yield SimpleNamespace(choices=[], usage=SimpleNamespace(prompt_tokens=4, completion_tokens=2, total_tokens=6),
                                      provider_model_revision="explicit-stream-revision")
            def close(self):
                pass
        raw = RecordingClient(response=Stream())
        client = api_validation.BudgetClient(raw)
        stream = client.create(model="alias", stream=True, messages=[])
        list(stream)
        stream.close()
        self.assertEqual(client.events[0]["token_usage"]["total_tokens"], 6)
        self.assertEqual(client.events[0]["provider_model_revision"], "explicit-stream-revision")
        self.assertNotIn("stream_options", raw.requests[0])
        self.assertEqual(len(raw.requests), 1)

    def test_invalid_structured_evidence_is_retained_and_credentials_are_redacted_before_parse(self):
        secret = "actual-private-key-marker"
        invalid = '{"api\\u005fkey":"escaped-private-marker","Authorization":"Bearer other-private-marker","nested": {"text":"' + secret + '"}, invalid'
        client = api_validation.BudgetClient(RecordingClient(response=response(invalid)), redaction_secrets=(secret,))
        client.create(**extraction_request())
        audit = client.structured_outputs[0]
        self.assertEqual(audit["call"], 1)
        self.assertEqual(audit["json_parse_status"], "invalid_or_missing")
        self.assertEqual(audit["parse_error_code"], "invalid_or_missing_json")
        serialized = json.dumps(audit)
        for marker in (secret, "escaped-private-marker", "other-private-marker"):
            self.assertNotIn(marker, serialized)
        self.assertIn("[REDACTED]", audit["content"])

    def test_known_credentials_are_redacted_from_property_names_and_escaped_malformed_strings(self):
        secret = "known-private-api-key"
        request = extraction_request()
        valid = metadata.structured_response_audit(1, response(json.dumps({secret: "synthetic"})), request, (secret,))
        self.assertNotIn(secret, json.dumps(valid))
        self.assertEqual(valid["parsed_json"], {"[REDACTED]": "[REDACTED]"})
        escaped_secret = "".join("\\u" + format(ord(char), "04x") for char in secret)
        malformed = '{"text":"' + escaped_secret + '", invalid'
        invalid = metadata.structured_response_audit(1, response(malformed), request, (secret,))
        self.assertEqual(invalid["json_parse_status"], "invalid_or_missing")
        self.assertNotIn(escaped_secret, invalid["content"])
        self.assertIn('"[REDACTED]"', invalid["content"])

    def test_wrong_quote_retains_safe_raw_response_and_exact_local_validation_reason(self):
        payload = {"memories": [{"content": "synthetic fact", "memory_type": "semantic", "subject": "user",
            "claim_key": "user.synthetic.fact", "evidence_kind": "statement", "confidence": 0.8,
            "importance": 0.8, "source_message_ids": [1], "source_quotes": ["wrong synthetic quote"]}]}
        content = json.dumps(payload)
        client = api_validation.BudgetClient(RecordingClient(response=response(content)))
        client.create(**extraction_request())
        audit = client.structured_outputs[0]
        self.assertEqual(audit["content"], content)
        self.assertEqual(audit["parsed_json"], payload)
        self.assertEqual(audit["validation_status"], "rejected")
        self.assertEqual(audit["validation_error_type"], "ExtractionError")
        self.assertEqual(audit["validation_error_code"], "invalid_source_quote")
        self.assertEqual(len(client.events), 1)

    def test_unclosed_and_partially_escaped_malformed_string_cannot_retain_known_credential(self):
        secret = "known-private-api-key"
        escaped_secret = "".join("\\u" + format(ord(char), "04x") for char in secret)
        # No closing string token, plus an incomplete escape after the key:
        # neither strict JSON parsing nor complete-token decoding is possible.
        content = '{"text":"' + escaped_secret + "\\u00"
        audit = metadata.structured_response_audit(1, response(content), extraction_request(), (secret,))
        self.assertEqual(audit["json_parse_status"], "invalid_or_missing")
        self.assertNotIn(escaped_secret, audit["content"])
        self.assertIn("[REDACTED]", audit["content"])

    def test_malformed_sensitive_container_suppresses_its_raw_suffix(self):
        content = '{"api_key": {"text": "unrecognized-private-key"}, malformed'
        audit = metadata.structured_response_audit(1, response(content), extraction_request())
        self.assertNotIn("unrecognized-private-key", json.dumps(audit))
        self.assertEqual(audit["json_parse_status"], "invalid_or_missing")

    def test_oversized_evidence_is_bounded_and_does_not_fabricate_parsed_json(self):
        content = json.dumps({"text": "x" * (metadata.AUDIT_CONTENT_LIMIT * 3)})
        provider_response = response(content)
        provider = RecordingClient(response=provider_response)
        client = api_validation.BudgetClient(provider)
        self.assertIs(client.create(**extraction_request()), provider_response)
        self.assertEqual(provider_response.choices[0].message.content, content)
        self.assertEqual(client.events[0]["status"], "returned")
        self.assertEqual(len(provider.requests), 1)
        audit = client.structured_outputs[0]
        self.assertLessEqual(len(audit["content"]), metadata.AUDIT_CONTENT_LIMIT)
        self.assertTrue(audit["truncated_for_audit"])
        self.assertIsNone(audit["parsed_json"])
        self.assertEqual(audit["json_parse_status"], "unavailable_audit_size_limit")
        self.assertEqual(audit["validation_status"], "not_run_audit_size_limit")

    def test_redaction_precedes_truncation_and_sanitized_evidence_remains_bounded(self):
        secret = "private-api-key-marker"
        prefix = '{"text":"' + "x" * (metadata.AUDIT_CONTENT_LIMIT - len('{"text":"') - 5)
        audit = metadata.structured_response_audit(1, response(prefix + secret + '"}'), extraction_request(), (secret,))
        self.assertNotIn(secret[:5], audit["content"][-20:])
        self.assertLessEqual(len(audit["content"]), metadata.AUDIT_CONTENT_LIMIT)
        self.assertIsNone(audit["parsed_json"])
        # A short credential can make redacted output exceed the original's
        # size. The size check applies after sanitization as well.
        content = json.dumps({"text": "k" * (metadata.AUDIT_CONTENT_LIMIT // 2)})
        audit = metadata.structured_response_audit(2, response(content), extraction_request(), ("k",))
        self.assertLess(len(content), metadata.AUDIT_CONTENT_LIMIT)
        self.assertLessEqual(len(audit["content"]), metadata.AUDIT_CONTENT_LIMIT)
        self.assertIsNone(audit["parsed_json"])
        self.assertEqual(audit["json_parse_status"], "unavailable_audit_size_limit")

    def test_raw_exception_is_not_saved_and_failed_request_has_closed_timestamps(self):
        client = api_validation.BudgetClient(RecordingClient(error=RuntimeError("Authorization: private-provider-body")))
        with self.assertRaises(api_validation.SafeApiError):
            client.create(**extraction_request())
        self.assertEqual(client.events[0]["failure_category"], "provider_or_transport_failure")
        self.assertTrue(client.events[0]["ended_at"])
        self.assertNotIn("private-provider-body", json.dumps(client.events))

    def test_no_delivery_note_is_independent_of_completion_and_behavioral_choice(self):
        report, cards = behavior.run_evaluation(SyntheticProvider(), "synthetic",
            scenarios=behavior.SCENARIOS[:1], conditions=behavior.CONDITIONS[1:2])
        self.assertEqual(report["status"], "completed")
        self.assertEqual(report["self_model_effect_note"], metadata.NO_SELF_TREATMENT)
        case = report["cases"][0]
        outcomes = case["stage_outcomes"]
        self.assertTrue(outcomes["learning_processing_completed"])
        self.assertGreater(outcomes["memory_saved_count"], 0)
        self.assertEqual(outcomes["reflection_saved_count"], 0)
        self.assertEqual(outcomes["reflection_claim_saved_count"], 0)
        self.assertEqual(outcomes["active_self_injected_reference_count"], 0)
        self.assertEqual(outcomes["predefined_behavioral_criterion_achieved_count"], 1)
        self.assertIsNone(outcomes["semantic_behavioral_achievement"])
        self.assertEqual(report["automatic_summary"][0]["self_model_effect_note"], metadata.NO_SELF_TREATMENT)
        self.assertEqual(report["structured_output_audit"][0]["validation_status"], "accepted_by_local_validator")
        self.assertTrue(case["growth_diagnostics"])
        self.assertTrue(all(event["experiment_context"]["condition"] == "B" for event in report["request_events"]))
        self.assertNotIn("condition", cards["scorecards"][0])

    def test_a_parse_failure_is_processing_failure_despite_completed_chat_requests(self):
        report, _ = behavior.run_evaluation(SyntheticProvider(malformed=True), "synthetic",
            scenarios=behavior.SCENARIOS[:1], conditions=behavior.CONDITIONS[1:2])
        case = report["cases"][0]
        self.assertEqual(case["status"], "learning_failed")
        self.assertEqual(case["stage_outcomes"]["request_completed_count"], case["calls_used"])
        self.assertFalse(case["stage_outcomes"]["learning_processing_completed"])
        self.assertEqual(case["stage_outcomes"]["memory_saved_count"], 0)
        self.assertEqual(report["structured_output_audit"][0]["validation_error_code"], "invalid_top_level")

    def test_empty_reflection_checkpoint_is_separate_from_produced_reflection_claims(self):
        class EmptyReflectionProvider(SyntheticProvider):
            def create(self, **request):
                result = super().create(**request)
                if not request["stream"] and "existing_memories" not in json.loads(request["messages"][1]["content"]):
                    result.choices[0].message.content = json.dumps({"kind": "metacognitive", "facts": [],
                        "inferences": [], "uncertainties": [], "proposals": []})
                return result
        report, _ = behavior.run_evaluation(EmptyReflectionProvider(), "synthetic",
            scenarios=behavior.SCENARIOS[:1], conditions=behavior.CONDITIONS[2:3])
        outcomes = report["cases"][0]["stage_outcomes"]
        self.assertTrue(outcomes["learning_processing_completed"])
        self.assertEqual(outcomes["reflection_saved_count"], 1)
        self.assertEqual(outcomes["reflection_claim_saved_count"], 0)
        self.assertEqual(outcomes["reflection_nonempty_batch_count"], 0)

    def test_degraded_delivery_does_not_imply_valid_results_received_self_treatment(self):
        report, _ = behavior.run_evaluation(SyntheticProvider(), "synthetic", repeats=2,
            scenarios=behavior.SCENARIOS[:1], conditions=behavior.CONDITIONS[3:4])
        cases = copy.deepcopy(report["cases"])
        for probe in cases[0]["probes"]:
            probe["references"]["growth_references"] = []
        cases[1]["status"] = "learning_failed"
        summary = behavior._aggregate(cases)[0]
        self.assertIsNone(summary["self_model_effect_note"])
        self.assertEqual(summary["eligible_self_injection_count"], 0)
        self.assertEqual(summary["eligible_self_model_effect_note"], metadata.NO_SELF_TREATMENT)

    def test_legacy_aggregation_is_read_only_and_does_not_fabricate_delivery_or_semantic_scores(self):
        report, _ = behavior.run_evaluation(SyntheticProvider(), "synthetic",
            scenarios=behavior.SCENARIOS[:1], conditions=behavior.CONDITIONS[1:2])
        legacy = copy.deepcopy(report["cases"])
        for case in legacy:
            case.pop("stage_outcomes")
            for probe in case["probes"]:
                for name in ("predefined_behavioral_achievement", "self_model_injected_ids", "predefined_behavioral_criteria"):
                    probe.pop(name)
        original = copy.deepcopy(legacy)
        summary = behavior._aggregate(legacy)[0]
        self.assertEqual(legacy, original)
        self.assertEqual(summary["completed_repeats"], 1)
        self.assertEqual(summary["self_model_effect_note"], metadata.NO_SELF_TREATMENT)
        self.assertIsNone(summary["stage_outcomes"][0]["request_completed_count"])
        self.assertIsNone(summary["stage_outcomes"][0]["semantic_behavioral_achievement"])

    def test_reused_client_run_audit_is_isolated_and_known_secret_cannot_escape_outer_wrapper(self):
        secret = "actual-private-key-marker"
        class SensitiveProvider(SyntheticProvider):
            def create(self, **request):
                result = super().create(**request)
                if not request["stream"]:
                    result.choices[0].message.content = '{"api_key":"' + secret + '"}'
                return result
        client = api_validation.BudgetClient(SensitiveProvider(), max_calls=30, redaction_secrets=(secret,))
        first, _ = behavior.run_evaluation(client, "synthetic", scenarios=behavior.SCENARIOS[:1], conditions=behavior.CONDITIONS[1:2])
        second, _ = behavior.run_evaluation(client, "synthetic", scenarios=behavior.SCENARIOS[:1], conditions=behavior.CONDITIONS[1:2])
        self.assertNotEqual(first["run_id"], second["run_id"])
        self.assertEqual(second["request_events"][0]["call"], 1)
        self.assertTrue(all(e["provider_call"] > first["calls_used"] for e in second["provider_events"]))
        self.assertNotIn(secret, json.dumps(second))

    def test_existing_artifact_is_rejected_before_credentials_or_requests_and_never_overwritten(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            artifact = path / "behavior-audit.json"
            artifact.write_text("historical-results", encoding="utf-8")
            with self.assertRaises(FileExistsError):
                behavior.save_report({}, {}, path)
            with mock.patch("api_validation.load_live_config", side_effect=AssertionError("credential access")), \
                    mock.patch("builtins.print"):
                self.assertEqual(behavior.main(["--live", "--output-dir", str(path)]), 1)
                self.assertEqual(api_validation.main(["--live", "--output", str(artifact)]), 1)
            self.assertEqual(artifact.read_text(encoding="utf-8"), "historical-results")
            self.assertFalse((path / "behavior-blind-scorecards.json").exists())


if __name__ == "__main__":
    unittest.main()
