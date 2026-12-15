"""Strict provider evidence and incomplete stream accounting, offline only."""

import json
import unittest
from types import SimpleNamespace
from unittest import mock

import behavior_evaluation as behavior
from api_validation import BudgetClient
from behavior_evaluation import EvaluationClient, _provider_audit
from experiment_metadata import observe_response, request_event, structured_response_audit
from tests.test_chat import FakeStream, chunk
from tests.test_experiment_metadata import extraction_request, response
from tests.test_behavior_harness import SyntheticProvider


class ExperimentEdgeCases(unittest.TestCase):
    def test_early_stream_close_is_not_request_completion(self):
        for wrapper in (BudgetClient, EvaluationClient):
            with self.subTest(wrapper=wrapper.__name__):
                source = FakeStream([chunk("partial")], iteration_error=RuntimeError("latent-private-body"))
                provider = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=lambda **kwargs: source)))
                client = wrapper(provider, max_calls=2)
                stream = client.create(model="synthetic", stream=True, messages=[])
                iterator = iter(stream)
                next(iterator)
                stream.close()
                self.assertEqual(client.events[0]["status"], "stream_closed_unconsumed")
                self.assertEqual(client.events[0]["failure_category"], "stream_not_exhausted")
                self.assertTrue(client.events[0]["ended_at"])
                self.assertEqual(client.calls_used, 1)
                iterator.close()

    def test_provider_copy_preserves_strict_duplicate_and_nonfinite_parse_rejection(self):
        for raw, code in (("{\"memories\":[],\"memories\":[]}", "duplicate_field"),
                          ("{\"memories\":NaN}", "nonfinite_value")):
            with self.subTest(code=code):
                audit = structured_response_audit(1, response(raw), extraction_request())
                provider = SimpleNamespace(events=[], structured_outputs=[audit])
                _, copies = _provider_audit(provider, 0, 1)
                self.assertEqual(copies[0]["json_parse_status"], "invalid_or_missing")
                self.assertIsNone(copies[0]["parsed_json"])
                self.assertEqual(copies[0]["parse_error_code"], code)

    def test_provider_copy_keeps_audit_size_unavailability(self):
        audit = structured_response_audit(1, response('{"text":"' + "x" * 40000 + '"}'), extraction_request())
        _, copies = _provider_audit(SimpleNamespace(events=[], structured_outputs=[audit]), 0, 1)
        self.assertEqual(copies[0]["json_parse_status"], "unavailable_audit_size_limit")
        self.assertIsNone(copies[0]["parsed_json"])
        self.assertEqual(copies[0]["parse_error_code"], "audit_size_limit")
        self.assertLessEqual(len(copies[0]["content"]), 32000)

    def test_provider_copy_preserves_original_failure_when_redaction_makes_json_valid(self):
        raw = '{"api_key": unquoted-private-value}'
        audit = structured_response_audit(1, response(raw), extraction_request())
        self.assertEqual(json.loads(audit["content"]), {"api_key": "[REDACTED]"})
        self.assertEqual(audit["json_parse_status"], "invalid_or_missing")
        _, copies = _provider_audit(SimpleNamespace(events=[], structured_outputs=[audit]), 0, 1)
        copied = copies[0]
        self.assertEqual(copied["content"], audit["content"])
        self.assertNotIn("unquoted-private-value", json.dumps(copied))
        self.assertEqual(copied["json_parse_status"], "invalid_or_missing")
        self.assertIsNone(copied["parsed_json"])
        for key in ("parse_error_type", "parse_error_code", "validation_status",
                    "validation_error_type", "validation_error_code"):
            self.assertEqual(copied[key], audit[key])

    def test_probe_failure_does_not_turn_completed_learning_into_learning_failure(self):
        real_probe = behavior._probe
        def fail_after_learning(*args, **kwargs):
            if args[6] != "baseline":
                raise RuntimeError("synthetic held-out probe failure")
            return real_probe(*args, **kwargs)
        with mock.patch.object(behavior, "_probe", side_effect=fail_after_learning):
            report, _ = behavior.run_evaluation(SyntheticProvider(), "synthetic",
                scenarios=behavior.SCENARIOS[:1], conditions=behavior.CONDITIONS[1:2])
        case = report["cases"][0]
        self.assertEqual(case["status"], "failed")
        self.assertFalse(case["valid_condition_result"])
        self.assertTrue(case["stage_outcomes"]["learning_processing_completed"])
        self.assertGreater(case["stage_outcomes"]["memory_saved_count"], 0)

    def test_legacy_failed_case_without_stage_coverage_is_unavailable(self):
        outcomes = behavior._stage_outcomes({"status": "failed", "learning": [], "states": [], "probes": []})
        self.assertIsNone(outcomes["learning_processing_completed"])

    def test_partial_usage_does_not_guess_missing_token_fields(self):
        event = request_event(1, {"model": "synthetic"})
        observe_response(event, response('{"memories":[]}', usage=SimpleNamespace(prompt_tokens=12)))
        self.assertEqual(event["token_usage"], {"prompt_tokens": 12, "completion_tokens": None, "total_tokens": None})
        self.assertEqual(event["token_usage_status"], "reported_partial")


if __name__ == "__main__":
    unittest.main()
