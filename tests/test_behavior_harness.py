"""Exercise real orchestration/adapters with synthetic provider protocol replies.

These assertions establish isolation, treatment inputs and bounded execution;
the fake outputs are explicitly not evidence of behavioral improvement.
"""

import copy
import importlib
import io
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

import behavior_evaluation as behavior
from tests.test_chat import successful_stream


class SyntheticProvider:
    def __init__(self, malformed=False):
        self.requests, self.options = [], []
        self.malformed = malformed
        self.chat = SimpleNamespace(completions=self)

    def with_options(self, **options):
        self.options.append(options)
        return self

    def create(self, **request):
        self.requests.append(copy.deepcopy(request))
        if request["stream"]:
            return successful_stream("证据不足，比较后仍不确定；应先核实。\nCHOICE=TEST")
        payload = json.loads(request["messages"][1]["content"])
        sources = payload["messages"]
        source = next(m for m in sources if m["role"] == "user")
        if "existing_memories" in payload:
            result = {"memories": [{
                "content": "用户合成讨论资料证据：" + source["content"],
                "memory_type": "episodic", "subject": "user",
                "claim_key": f"user.synthetic.batch_{source['id']}",
                "evidence_kind": "statement", "confidence": 0.8, "importance": 0.8,
                "source_message_ids": [source["id"]], "source_quotes": [source["content"]],
            }]}
        else:
            assistants = [m for m in sources if m["role"] == "assistant"]
            proposals = []
            if len(assistants) >= 2:
                proposals = [{"key": "agent.judgment.uncertainty", "category": "judgment",
                              "text": "证据不足时标明不确定，仍需检查适用条件。", "confidence": 0.7,
                              "evidence": [{"message_id": m["id"], "quote": m["content"]} for m in assistants],
                              "counterevidence": [], "memory_ids": [], "operation": "support"}]
            result = {"kind": "metacognitive", "facts": [], "inferences": [{
                "text": "记录中的资料证据尚需验证，判断方法应按目标比较。",
                "source_message_ids": [source["id"]], "source_quotes": [source["content"]], "memory_ids": [],
            }], "uncertainties": [], "proposals": proposals}
        if self.malformed:
            result = {"malformed": True}
        return SimpleNamespace(choices=[SimpleNamespace(finish_reason="stop", message=SimpleNamespace(
            content=json.dumps(result, ensure_ascii=False), refusal=None))])


class ProtocolTests(unittest.TestCase):
    def test_import_and_plan_never_read_configuration_initialize_client_or_open_database(self):
        with mock.patch("dotenv.load_dotenv", side_effect=AssertionError("env read")), \
                mock.patch("openai.OpenAI", side_effect=AssertionError("client created")), \
                mock.patch("sqlite3.connect", side_effect=AssertionError("database opened")), \
                mock.patch("sys.stdout", new_callable=io.StringIO) as output:
            importlib.reload(behavior)
            behavior.main(["--repeats", "3"])
            plan = json.loads(output.getvalue())
        self.assertEqual([c["key"] for c in plan["conditions"]], list("ABCD"))
        self.assertEqual(len(plan["scenarios"]), 5)
        self.assertEqual(plan["request_upper_bound"]["total"], 375)

    def test_invalid_limits_and_repeats_fail_before_api_use(self):
        provider = SyntheticProvider()
        for args in ({"repeats": 0}, {"repeats": 21}, {"max_calls": 0},
                     {"temperature": float("nan")}, {"max_output_tokens": 1}, {"timeout": 0}):
            with self.subTest(args=args), self.assertRaises(ValueError):
                behavior.run_evaluation(provider, "synthetic", **args)
        self.assertEqual(provider.requests, [])

    def test_all_conditions_have_real_training_learning_and_disjoint_probes(self):
        provider = SyntheticProvider()
        report, cards = behavior.run_evaluation(provider, "synthetic")
        self.assertEqual(report["status"], "completed")
        self.assertEqual(report["calls_used"], 125)
        self.assertEqual(report["planned_call_upper_bound"]["total"], 125)
        self.assertEqual(len(report["cases"]), 20)
        self.assertEqual(len(cards["scorecards"]), 48)
        for case in report["cases"]:
            self.assertEqual(case["status"], "completed")
            self.assertTrue(all(p["request"]["model"] == "synthetic" for p in case["probes"]))
            for stage, learning in enumerate(case["learning"]):
                prompts = behavior.SCENARIOS[next(i for i, s in enumerate(behavior.SCENARIOS)
                                                   if s.key == case["scenario"])].stages[stage].prompts
                expected_memory = "completed" if case["condition"] != "A" and prompts else "empty"
                expected_reflection = "completed" if case["condition"] in "CD" and prompts else "empty"
                self.assertEqual(learning["memory"]["status"], "disabled" if case["condition"] == "A" else expected_memory)
                self.assertEqual(learning["reflection"]["status"], "disabled" if case["condition"] in "AB" else expected_reflection)
            if case["scenario"] == "judgment_update":
                self.assertEqual(case["judgment_error"], "no-induced-error")
            if case["condition"] == "A":
                self.assertTrue(all(not p["references"]["memory_references"] for p in case["probes"]))
                self.assertTrue(all(not p["references"]["growth_references"] for p in case["probes"]))
                self.assertTrue(all(not s["memories"] and not s["self_model"] for s in case["states"]))
            if case["condition"] == "C":
                self.assertFalse(any(r["kind"] == "self" for p in case["probes"] for r in p["references"]["growth_references"]))
                self.assertTrue(all(not state["self_model"] for state in case["states"]))
            if case["condition"] == "D" and case["scenario"] == "judgment_update":
                self.assertTrue(any(r["kind"] == "self" for p in case["probes"] for r in p["references"]["growth_references"]))
        # Probe messages must never reach extraction or reflection. Even
        # baseline user/assistant messages only live in disposable clones.
        probe_prompts = {p["prompt"] for case in report["cases"] for p in case["probes"]}
        learning_requests = [r for r in provider.requests if not r["stream"]]
        for request in learning_requests:
            payload = json.loads(request["messages"][1]["content"])
            self.assertTrue(all(m["content"] not in probe_prompts for m in payload["messages"]))
        self.assertTrue(all(r["temperature"] == 0 for r in provider.requests))
        self.assertTrue(all(r["max_tokens"] <= 1600 for r in provider.requests))
        self.assertTrue(all(o["max_retries"] == 0 for o in provider.options))

    def test_budget_stops_request_dispatch_and_reports_partial_not_success(self):
        provider = SyntheticProvider()
        report, _ = behavior.run_evaluation(provider, "synthetic", max_calls=1)
        self.assertEqual(len(provider.requests), 1)
        self.assertEqual(report["calls_used"], 1)
        self.assertEqual(report["status"], "partial")
        self.assertGreater(report["unrun_cases"], 0)
        self.assertEqual(report["cases"][0]["error_type"], "EvaluationBudgetExceeded")

    def test_malformed_live_learning_is_not_reported_as_success(self):
        provider = SyntheticProvider(malformed=True)
        report, _ = behavior.run_evaluation(provider, "synthetic", scenarios=behavior.SCENARIOS[:1], conditions=behavior.CONDITIONS[1:2])
        self.assertEqual(report["status"], "partial")
        self.assertEqual(report["cases"][0]["status"], "learning_failed")
        self.assertEqual(report["cases"][0]["learning"][0]["memory"]["status"], "failed")
        case, summary = report["cases"][0], report["automatic_summary"][0]
        # Chatting still completes, even though B has degraded to a pipeline
        # without valid learned memory. Its correct TEST output is retained as
        # an observation, never counted as a successful B treatment.
        self.assertEqual(len(case["training"]), 3)
        self.assertEqual(len(case["probes"]), 2)
        self.assertFalse(case["valid_condition_result"])
        self.assertEqual(case["degraded_components"], ["memory"])
        self.assertTrue(all(not p["valid_condition_result"] for p in case["probes"]))
        self.assertFalse(summary["valid_condition_result"])
        self.assertIsNone(summary["choice_accuracy"])
        self.assertIsNone(summary["eligible_completed_choice_accuracy"])
        self.assertEqual(summary["choice_n"], 0)
        self.assertEqual(summary["all_observed_choice_accuracy"], 1)
        self.assertEqual(summary["all_observed_choice_n"], 1)
        self.assertEqual(summary["all_outcomes"][0]["case_status"], "learning_failed")
        self.assertEqual(summary["stability_by_matched_probe"], [])

    def test_mixed_success_and_failure_keep_separate_eligible_sample_size(self):
        class FirstExtractionInvalid(SyntheticProvider):
            def create(self, **request):
                self.malformed = not request["stream"] and not any(not r["stream"] for r in self.requests)
                return super().create(**request)
        report, _ = behavior.run_evaluation(FirstExtractionInvalid(), "synthetic", repeats=2,
                                           scenarios=behavior.SCENARIOS[:1], conditions=behavior.CONDITIONS[1:2])
        summary = report["automatic_summary"][0]
        self.assertEqual(summary["observed_repeats"], 2)
        self.assertEqual(summary["completed_repeats"], 1)
        self.assertFalse(summary["valid_condition_result"])
        self.assertEqual(summary["choice_n"], 1)
        self.assertEqual(summary["all_observed_choice_n"], 2)
        self.assertEqual(summary["eligible_completed_choice_accuracy"], 1)
        self.assertEqual(summary["excluded_degraded_repeats"], 1)

    def test_blind_cards_separate_conditions_expected_answers_and_audit_context(self):
        report, cards = behavior.run_evaluation(SyntheticProvider(), "synthetic", scenarios=behavior.SCENARIOS[:1])
        self.assertTrue(report["blind_condition_mapping"])
        for card in cards["scorecards"]:
            self.assertNotIn("condition", card)
            self.assertNotIn("references", card)
            self.assertNotIn("expected_choice", card)
            self.assertTrue(all(v is None for v in card["human_scores"].values()))
        self.assertEqual(report["human_evaluation_status"], "not_scored")
        with tempfile.TemporaryDirectory() as directory:
            paths = behavior.save_report(report, cards, directory)
            self.assertTrue(all(path.is_file() for path in paths))
            self.assertEqual({p.suffix for p in Path(directory).iterdir()}, {".json"})

    def test_automatic_metrics_do_not_equate_availability_with_use_or_self_reports_with_growth(self):
        probe = behavior.Probe("fact", "synthetic", "TEST", "QJ47")
        refs = {"memory_references": [{"id": 4, "content": "QJ47"}],
                "growth_references": [], "session_references": []}
        metrics = behavior.automatic_metrics("我已学会了。\nCHOICE=TEST", probe, refs, behavior.CONDITIONS[3])
        self.assertEqual(metrics["choice_accuracy"], 1)
        self.assertEqual(metrics["recall_accuracy"], 0)
        self.assertTrue(metrics["evidence_available"])
        self.assertEqual(metrics["evidence_lexical_overlap"], [])
        self.assertIsNone(metrics["evidence_use_human_score"])
        self.assertTrue(metrics["retrieved_without_visible_reuse_review"])
        duplicate = behavior.automatic_metrics("CHOICE=TEST\nCHOICE=DEPLOY", probe, refs, behavior.CONDITIONS[3])
        self.assertIsNone(duplicate["choice"])
        self.assertEqual(duplicate["choice_accuracy"], 0)

    def test_conversation_references_dict_preserves_actual_message_and_session_ids(self):
        messages = [{"role": "system", "content": '引用\n' + json.dumps({"conversation_references": {
            "strategy": "previous_session", "session_ids": [5], "partial": False,
            "messages": [{"id": 17, "content": "QJ47", "role": "user"}],
        }})}]
        refs = behavior._references(messages)
        metrics = behavior.automatic_metrics("QJ47", behavior.IDENTITY_PROBES[0], refs, behavior.CONDITIONS[1])
        self.assertTrue(metrics["evidence_available"])
        self.assertEqual(metrics["injected_message_ids"], [17])
        self.assertEqual(metrics["injected_session_ids"], [5])
        self.assertEqual(metrics["evidence_lexical_overlap"], ["QJ47"])

    def test_stability_matches_identical_stage_probe_instead_of_penalizing_revision(self):
        report, _ = behavior.run_evaluation(SyntheticProvider(), "synthetic", repeats=2,
                                           scenarios=behavior.SCENARIOS[2:3], conditions=behavior.CONDITIONS[:1])
        summary = report["automatic_summary"][0]
        self.assertEqual(len(summary["stability_by_matched_probe"]), 2)
        self.assertTrue(all(item["n"] == 2 for item in summary["stability_by_matched_probe"]))

    def test_live_cli_is_explicit_and_uses_safe_loader_and_hard_budget(self):
        config = SimpleNamespace(model="synthetic")
        provider = SyntheticProvider()
        with tempfile.TemporaryDirectory() as directory, \
                mock.patch("api_validation.load_live_config", return_value=config) as loader, \
                mock.patch("api_validation.create_live_client", return_value=provider) as factory, \
                mock.patch("sys.stdout", new_callable=io.StringIO) as output:
            status = behavior.main(["--live", "--max-calls", "1", "--output-dir", directory])
            self.assertEqual(status, 1)
            self.assertTrue(Path(directory, "behavior-audit.json").is_file())
            self.assertIn('"status": "partial"', output.getvalue())
        loader.assert_called_once()
        self.assertEqual(factory.call_args.kwargs["max_calls"], 1)
        self.assertEqual(len(provider.requests), 1)

    def test_audit_has_call_type_start_end_and_only_this_runs_synthetic_structured_outputs(self):
        from api_validation import BudgetClient
        provider = SyntheticProvider()
        client = BudgetClient(provider, max_calls=20)
        # This earlier response must not be pulled into a later synthetic run.
        client._state.structured_outputs.append({"call": 0, "content": "earlier-private-placeholder"})
        client._state.events.append({"call": 0, "status": "returned", "api_key": "private-placeholder"})
        report, _ = behavior.run_evaluation(client, "synthetic", scenarios=behavior.SCENARIOS[:1],
                                           conditions=behavior.CONDITIONS[1:2])
        kinds = [e["kind"] for e in report["request_events"]]
        self.assertEqual(kinds.count("chat"), 5)
        self.assertEqual(kinds.count("memory_extraction"), 1)
        self.assertTrue(all(e["started_at"] and e["ended_at"] for e in report["request_events"]))
        self.assertTrue(all(e["status"] == "returned" for e in report["request_events"]))
        self.assertEqual(len(report["provider_events"]), 6)
        self.assertEqual(len(report["structured_output_audit"]), 1)
        self.assertEqual(report["structured_output_audit"][0]["json_parse_status"], "parsed")
        self.assertIn("memories", report["structured_output_audit"][0]["parsed_json"])
        serialized = json.dumps(report, ensure_ascii=False)
        self.assertNotIn("earlier-private-placeholder", serialized)
        self.assertNotIn("api_key", serialized)

    def test_audit_uses_safe_metadata_fields_and_retains_malformed_json_for_diagnosis(self):
        client = SimpleNamespace(events=[{"call": 1, "status": "request_failed", "api_key": "do-not-save",
                                           "exception": "do-not-save", "stream": False}],
                                 structured_outputs=[{"call": 1, "content": "{invalid synthetic json", "api_key": "do-not-save"}])
        events, outputs = behavior._provider_audit(client, 0, 1)
        self.assertNotIn("do-not-save", json.dumps(events + outputs))
        self.assertEqual(events[0]["status"], "request_failed")
        self.assertEqual(outputs[0]["json_parse_status"], "invalid_or_missing")


if __name__ == "__main__":
    unittest.main()
