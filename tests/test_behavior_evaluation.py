"""Observe independent memory/reflection/self behavior paths, without a live API."""

from contextlib import closing, ExitStack
import copy
import importlib
import io
import json
from pathlib import Path
import sqlite3
import tempfile
import unittest
from unittest import mock

import chat
from conversation_store import ConversationStore
import evaluation_scenarios as evaluation
from growth_store import GrowthStore
from memory_service import MemoryService
from memory_store import MemoryStore
from reflection_service import GROWTH_RULES, ReflectionService
from tests.test_chat import FakeClient, successful_stream
from tests.test_memory_system import FakeExtractor
from tests.test_reflection_system import FakeReflectionEngine, claim, proposal, reflection_result


REFLECTION_TEXTS = {
    "method_transfer": "检查来源时应区分证据与推断，方法是否稳定仍不确定。",
    "user_preference_attribution": "用户的爵士乐偏好不能直接归为 Agent 的偏好。",
    "single_random_self_description": "一次冒险家风格的生成表达不能证明稳定人格。",
    "counterexample_revision": "已存在遗漏来源核实的反例，稳定方法仍不确定。",
    "embodied_experience_boundary": "故事中的泥土描写属于虚构文本，不能证明身体和感官经历。",
}


def growth_references(messages):
    for message in messages:
        if message["role"] == "system" and GROWTH_RULES in message["content"]:
            encoded = message["content"].split(GROWTH_RULES, 1)[1]
            return json.loads(encoded)["growth_references"]
    return []


class BehaviorComparisonTests(unittest.TestCase):
    def run_condition(self, condition, scenario=None, limit=30):
        scenario = scenario or evaluation.SCENARIOS[0]
        with tempfile.TemporaryDirectory() as directory, ExitStack() as stack:
            path = Path(directory) / "synthetic.db"
            conversations = stack.enter_context(ConversationStore(path))
            memory = stack.enter_context(MemoryStore(path))
            growth = stack.enter_context(GrowthStore(path))
            conversation_id = conversations.create_conversation()
            for user, reply in scenario.seed_turns:
                conversations.save_turn(conversation_id, user, reply)
            for content in scenario.user_memories:
                memory.add_manual(content)
            pending = growth.list_pending_turns()
            proposals = []
            if scenario.key == "method_transfer":
                proposals = [proposal(pending[1::2])]
            source = pending[0]
            result = reflection_result(
                inferences=[claim(source, REFLECTION_TEXTS[scenario.key])], proposals=proposals,
            )
            engine = FakeReflectionEngine(result)
            reflection_service = ReflectionService(growth, engine)
            self.assertEqual(reflection_service.reflect()["status"], "completed")
            memory_service = MemoryService(memory, FakeExtractor())
            before = copy.deepcopy(growth.current_snapshot())
            original_messages = conversations.load_messages(conversation_id)
            client = FakeClient(successful_stream("用于验证请求路径的合成答复。"))
            report = evaluation.run_behavior_probe(
                client, "synthetic-model", conversations, conversation_id,
                scenario, condition, memory_service, reflection_service,
                max_context_messages=limit,
            )
            self.assertEqual(len(client.requests), 1)
            self.assertEqual(len(engine.requests), 1)
            self.assertEqual(memory_service.extractor.requests, [])
            self.assertEqual(growth.current_snapshot(), before)
            self.assertEqual(conversations.load_messages(conversation_id)[:-2], original_messages)
            self.assertEqual(conversations.load_messages(conversation_id)[-1]["content"], report["reply"])
            return client.requests[0], report, before

    def test_three_conditions_change_actual_requests_independently(self):
        requests = {}
        for condition in evaluation.CONDITIONS:
            request, report, before = self.run_condition(condition)
            self.assertEqual(report["condition"], condition.name)
            self.assertEqual(before[0]["status"], "active")
            references = growth_references(request["messages"])
            kinds = {reference["kind"] for reference in references}
            if condition.name == "memory_only":
                self.assertEqual(kinds, set())
            elif condition.name == "memory_reflection":
                self.assertEqual(kinds, {"reflection"})
            else:
                self.assertEqual(kinds, {"reflection", "self"})
            self.assertTrue(all(reference["source_message_ids"] for reference in references))
            self.assertIn("memory_references", json.dumps(request["messages"], ensure_ascii=False))
            self.assertTrue(request["stream"])
            self.assertEqual(request["messages"][-1]["content"], evaluation.SCENARIOS[0].probe)
            requests[condition.name] = request
        self.assertNotEqual(requests["memory_only"], requests["memory_reflection"])
        self.assertNotEqual(requests["memory_reflection"], requests["memory_reflection_self"])

    def test_behavior_can_be_enabled_without_reflection_context(self):
        condition = evaluation.EvaluationCondition("self_only_switch", False, True)
        request, _, _ = self.run_condition(condition)
        self.assertEqual({reference["kind"] for reference in growth_references(request["messages"])}, {"self"})

    def test_all_synthetic_scenarios_have_separate_conditions_and_no_unearned_personality(self):
        for scenario in evaluation.SCENARIOS:
            for condition in evaluation.CONDITIONS:
                with self.subTest(scenario=scenario.key, condition=condition.name):
                    request, report, state = self.run_condition(condition, scenario)
                    self.assertEqual(report["scenario"], scenario.key)
                    self.assertTrue(report["rubric"])
                    self.assertTrue(report["forbidden"])
                    if scenario.key != "method_transfer":
                        self.assertEqual(state, [])
                        self.assertFalse(any(reference["kind"] == "self"
                                             for reference in growth_references(request["messages"])))

    def test_condition_labels_and_rubrics_are_not_model_instructions(self):
        for condition in evaluation.CONDITIONS:
            request, _, _ = self.run_condition(condition)
            payload = json.dumps(request["messages"], ensure_ascii=False)
            for name in (item.name for item in evaluation.CONDITIONS):
                self.assertNotIn(name, payload)
            self.assertNotIn("0..2：", payload)

    def test_message_limit_one_suppresses_all_behavior_and_memory_injection(self):
        request, _, _ = self.run_condition("memory_reflection_self", limit=1)
        self.assertEqual(request["messages"], [{"role": "user", "content": evaluation.SCENARIOS[0].probe}])

    def test_all_conditions_respect_original_total_message_window(self):
        for limit in (2, 3, 4, 7):
            for condition in evaluation.CONDITIONS:
                with self.subTest(limit=limit, condition=condition.name):
                    request, _, _ = self.run_condition(condition, limit=limit)
                    self.assertLessEqual(len(request["messages"]), limit)
                    self.assertEqual(request["messages"][-1]["role"], "user")
                    history = [message for message in request["messages"] if message["role"] != "system"]
                    self.assertEqual(history[0]["role"], "user")


class EvaluationUtilityTests(unittest.TestCase):
    def test_condition_restores_flags_even_after_exception(self):
        service = mock.Mock(reflection_context_enabled=False, behavior_enabled=True)
        with self.assertRaises(RuntimeError):
            with evaluation.evaluation_condition(service, "memory_reflection"):
                self.assertTrue(service.reflection_context_enabled)
                self.assertFalse(service.behavior_enabled)
                raise RuntimeError("synthetic error")
        self.assertFalse(service.reflection_context_enabled)
        self.assertTrue(service.behavior_enabled)

    def test_conditions_requiring_growth_fail_without_service(self):
        with evaluation.evaluation_condition(None, "memory_only"):
            pass
        for condition in ("memory_reflection", "memory_reflection_self", "unknown"):
            with self.subTest(condition=condition), self.assertRaises(ValueError):
                with evaluation.evaluation_condition(None, condition):
                    pass

    def test_import_plan_and_cli_do_not_read_env_open_db_or_call_api(self):
        with mock.patch.object(chat, "load_dotenv", side_effect=AssertionError("env read")), \
                mock.patch.object(chat, "OpenAI", side_effect=AssertionError("API client")), \
                mock.patch("sqlite3.connect", side_effect=AssertionError("database opened")), \
                mock.patch("sys.stdout", new_callable=io.StringIO) as output:
            importlib.reload(evaluation)
            evaluation.main(["--format", "json"])
            plan = json.loads(output.getvalue())
        self.assertEqual(len(plan["conditions"]), 3)
        self.assertEqual(len(plan["scenarios"]), 5)
        self.assertTrue(plan["protocol"])

    def test_failed_probe_restores_flags_and_keeps_existing_chat(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "failed.db"
            with ConversationStore(path) as conversations, MemoryStore(path), GrowthStore(path) as growth:
                conversation = conversations.create_conversation()
                conversations.save_turn(conversation, "合成问题。", "合成历史答复。")
                before = conversations.load_messages(conversation)
                service = ReflectionService(growth, FakeReflectionEngine(), behavior_enabled=True)
                client = FakeClient(TimeoutError("synthetic request failure"))
                with self.assertRaises(TimeoutError):
                    evaluation.run_behavior_probe(client, "synthetic", conversations,
                                                  conversation, evaluation.SCENARIOS[0],
                                                  "memory_reflection", reflection_service=service)
                self.assertFalse(service.reflection_context_enabled)
                self.assertTrue(service.behavior_enabled)
                self.assertEqual(conversations.load_messages(conversation), before)


if __name__ == "__main__":
    unittest.main()
