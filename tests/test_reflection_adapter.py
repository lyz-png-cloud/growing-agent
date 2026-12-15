"""Provider boundary, CLI and background lifecycle tests; no network or .env."""

import copy
from contextlib import closing
import json
import os
from pathlib import Path
import sqlite3
import tempfile
import threading
from types import SimpleNamespace
import unittest
from unittest import mock

import chat
from conversation_store import ConversationStore
from growth_store import GrowthStore
from reflection_engine import OpenAIReflectionEngine
from reflection_models import ReflectionError, validate_reflection_result
from reflection_service import ReflectionService
from tests.test_chat import FakeClient, successful_stream


def empty_result():
    return dict(kind="experience", facts=[], inferences=[], uncertainties=[], proposals=[])


def response(content, finish="stop", refusal=None):
    return SimpleNamespace(choices=[SimpleNamespace(finish_reason=finish,
        message=SimpleNamespace(content=content, refusal=refusal))])


class StructuredClient:
    def __init__(self, result):
        self.result, self.requests, self.options = result, [], []
        self.chat = SimpleNamespace(completions=self)

    def with_options(self, **options):
        self.options.append(options)
        return self

    def create(self, **request):
        self.requests.append(request)
        if isinstance(self.result, Exception):
            raise self.result
        return self.result


class AdapterTests(unittest.TestCase):
    def setUp(self):
        self.messages = [dict(id=1, role="user", content="请比较两个方案。"),
                         dict(id=2, role="assistant", content="方案甲代价较低，方案乙更灵活。")]

    def test_empty_meaningful_result_uses_one_bounded_request(self):
        client = StructuredClient(response(json.dumps(empty_result())))
        self.assertEqual(OpenAIReflectionEngine(client, "other-model").reflect(self.messages, [], []), empty_result())
        self.assertEqual(len(client.requests), 1)
        request = client.requests[0]
        self.assertEqual(request["model"], "other-model")
        self.assertFalse(request["stream"])
        self.assertEqual(request["response_format"], {"type": "json_object"})
        self.assertEqual(client.options, [{"timeout": 20, "max_retries": 0}])

    def test_no_events_avoids_api(self):
        client = StructuredClient(RuntimeError("should not request"))
        self.assertEqual(OpenAIReflectionEngine(client, "fake").reflect([], [], []), empty_result())
        self.assertEqual(client.requests, [])

    def test_invalid_provider_results_fail_without_private_text(self):
        examples = [response("not-json-private-content"), response("{}"),
                    response(json.dumps(empty_result()), finish="length"),
                    response(json.dumps(empty_result()), refusal="private-refusal"),
                    response('{"kind":"self","kind":"self","facts":[],"inferences":[],"uncertainties":[],"proposals":[]}'),
                    response('{"kind":"self","facts":[],"inferences":[],"uncertainties":[],"proposals":[],"value":NaN}'),
                    RuntimeError("synthetic-secret-key")]
        for example in examples:
            with self.subTest(example=type(example).__name__):
                with self.assertRaises(ReflectionError) as caught:
                    OpenAIReflectionEngine(StructuredClient(example), "fake").reflect(self.messages, [], [])
                self.assertNotIn("synthetic-secret-key", str(caught.exception))
                self.assertNotIn("private", str(caught.exception))

    def test_fact_must_identify_utterance_owner_not_model_claim_truth(self):
        result = empty_result()
        result["facts"] = [dict(text="用户陈述：请比较两个方案。", source_message_ids=[1],
                                source_quotes=["请比较两个方案。"], memory_ids=[])]
        validate_reflection_result(result, self.messages, [])
        for text in ("我喜欢比较。", "请比较两个方案。", "可观察输出：请比较两个方案。"):
            invalid = copy.deepcopy(result)
            invalid["facts"][0]["text"] = text
            with self.assertRaises(ReflectionError):
                validate_reflection_result(invalid, self.messages, [])

    def test_fact_cannot_add_wrapper_quotes_absent_from_source(self):
        quote = self.messages[0]["content"]
        valid = empty_result()
        valid["facts"] = [dict(text="用户陈述：" + quote, source_message_ids=[1],
                               source_quotes=[quote], memory_ids=[])]
        self.assertEqual(validate_reflection_result(valid, self.messages, []), valid)
        invalid = copy.deepcopy(valid)
        invalid["facts"][0]["text"] = "用户陈述：“" + quote + "”"
        client = StructuredClient(response(json.dumps(invalid, ensure_ascii=False)))
        with self.assertRaisesRegex(ReflectionError, "逐字引用"):
            OpenAIReflectionEngine(client, "fake").reflect(self.messages, [], [])
        self.assertEqual(len(client.requests), 1)

    def test_fact_preserves_markdown_from_its_exact_quote(self):
        quote = "先**比较选项**，再记录 `CHOICE=TEST`。"
        messages = [self.messages[0], dict(id=2, role="assistant", content=quote)]
        valid = empty_result()
        valid["facts"] = [dict(text="可观察输出：" + quote, source_message_ids=[2],
                               source_quotes=[quote], memory_ids=[])]
        self.assertEqual(validate_reflection_result(valid, messages, []), valid)
        invalid = copy.deepcopy(valid)
        invalid["facts"][0]["text"] = "可观察输出：" + quote.replace("**", "")
        client = StructuredClient(response(json.dumps(invalid, ensure_ascii=False)))
        with self.assertRaisesRegex(ReflectionError, "逐字引用"):
            OpenAIReflectionEngine(client, "fake").reflect(messages, [], [])
        self.assertEqual(len(client.requests), 1)

    def test_uncertainty_quotes_pair_one_to_one_with_correct_message_ids(self):
        messages = self.messages + [
            dict(id=3, role="user", content="第二个任务的限制仍未知。"),
            dict(id=4, role="assistant", content="请提供第二个任务的预算。")]
        valid = empty_result()
        valid["uncertainties"] = [dict(text="跨任务的方法稳定性尚待观察。",
            source_message_ids=[1, 2, 3, 4],
            source_quotes=[message["content"] for message in messages], memory_ids=[])]
        self.assertEqual(validate_reflection_result(valid, messages, []), valid)
        for quotes, reason in (
            ([messages[1]["content"], messages[3]["content"]], "真实经历引用"),
            ([message["content"] for message in reversed(messages)], "来源原文"),
        ):
            with self.subTest(reason=reason):
                invalid = copy.deepcopy(valid)
                invalid["uncertainties"][0]["source_quotes"] = quotes
                client = StructuredClient(response(json.dumps(invalid, ensure_ascii=False)))
                with self.assertRaisesRegex(ReflectionError, reason):
                    OpenAIReflectionEngine(client, "fake").reflect(messages, [], [])
                self.assertEqual(len(client.requests), 1)

    def test_budget_rejects_before_request(self):
        client = StructuredClient(response(json.dumps(empty_result())))
        with self.assertRaises(ReflectionError):
            OpenAIReflectionEngine(client, "fake").reflect([dict(id=1, role="user", content="a" * 28000)], [], [])
        self.assertEqual(client.requests, [])

    def test_constructor_rejects_nonfinite_timeout(self):
        for value in (float("nan"), float("inf"), 0, 61, True):
            with self.subTest(value=value), self.assertRaises(ValueError):
                OpenAIReflectionEngine(None, "fake", timeout=value)


class FakeEngine:
    model = "fake-reflection-model"

    def __init__(self, handler=None):
        self.requests = []
        self.handler = handler

    def reflect(self, messages, memories, self_state):
        self.requests.append((copy.deepcopy(messages), copy.deepcopy(memories), copy.deepcopy(self_state)))
        return self.handler(messages, memories, self_state) if self.handler else empty_result()


class ServiceLifecycleTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.path = Path(self.directory.name) / "agent.db"
        self.conversations = ConversationStore(self.path)
        self.addCleanup(self.conversations.close)
        self.growth = GrowthStore(self.path)
        self.addCleanup(self.growth.close)
        self.cid = self.conversations.create_conversation()

    def service(self, engine=None, **options):
        service = ReflectionService(self.growth, engine or FakeEngine(), **options)
        self.addCleanup(service.close)
        return service

    def turn(self):
        self.conversations.save_turn(self.cid, "合成请求", "合成答复")

    def test_modes_separate_manual_and_automatic_execution(self):
        self.turn()
        engine = FakeEngine()
        self.assertEqual(self.service(engine, mode="off").reflect()["status"], "disabled")
        manual = self.service(engine, mode="manual", auto_turns=1)
        self.assertEqual(manual.maybe_reflect()["status"], "deferred")
        self.assertEqual(engine.requests, [])
        self.assertEqual(manual.reflect()["status"], "completed")
        self.assertEqual(manual.reflect()["status"], "empty")
        self.assertEqual(len(engine.requests), 1)

    def test_failure_keeps_checkpoint_and_cools_down_then_manual_retry(self):
        self.turn()
        def fail(*_):
            raise RuntimeError("private-source-or-key")
        engine = FakeEngine(fail)
        service = self.service(engine, mode="auto", auto_turns=1)
        self.assertEqual(service.maybe_reflect(), {"status": "failed", "error_type": "RuntimeError"})
        self.assertEqual(service.maybe_reflect()["status"], "deferred")
        self.assertEqual(self.growth.pending_turn_count(), 1)
        self.assertEqual(len(self.conversations.load_messages(self.cid)), 2)
        self.assertEqual(self.growth.list_reflections(), [])
        engine.handler = None
        self.assertEqual(service.reflect()["status"], "completed")

    def test_background_owns_connection_has_no_queue_and_keeps_stream_chat_usable(self):
        self.turn()
        entered, release = threading.Event(), threading.Event()
        def block(*_):
            entered.set()
            if not release.wait(5):
                raise RuntimeError("test worker timeout")
            return empty_result()
        service = self.service(FakeEngine(block), mode="auto", auto_turns=1)
        self.addCleanup(release.set)
        self.assertEqual(service.schedule_auto()["status"], "scheduled")
        self.assertTrue(entered.wait(2))
        self.assertEqual(service.schedule_auto()["status"], "busy")
        self.assertEqual(service.reflect()["status"], "busy")
        client = FakeClient(successful_stream("仍然可以聊天"))
        chat.send_turn(client, "fake", self.conversations, self.cid, "第二次请求",
                       reflection_service=service)
        self.assertEqual(len(self.conversations.load_messages(self.cid)), 4)
        release.set()
        service._future.result(timeout=3)
        self.assertEqual(service.poll_completed()["status"], "completed")
        self.assertEqual(service.poll_completed()["status"], "deferred")
        self.assertEqual(len(service.engine.requests), 1)

    def test_malformed_fake_engine_is_revalidated_before_storage(self):
        self.turn()
        engine = FakeEngine(lambda *_: {"kind": "self"})
        service = self.service(engine)
        self.assertEqual(service.reflect()["status"], "failed")
        self.assertEqual(self.growth.list_reflections(), [])
        self.assertEqual(self.growth.pending_turn_count(), 1)

    def test_rollback_keeps_unresolved_same_key_behavior_conflict(self):
        from tests.test_reflection_system import proposal, reflection_result
        key = "agent.method.same-key"
        for number in range(3):
            self.conversations.save_turn(self.cid, f"比较请求{number}", "比较两个方案的优点和代价。")
        messages = self.growth.list_pending_turns()
        accepted = self.growth.apply_reflection(messages, reflection_result(proposals=[
            proposal(messages[1::2], key=key, text="通常先比较选项的优点和代价。")]), "fake", "original")
        for number in range(3):
            self.conversations.save_turn(self.cid, f"澄清请求{number}", "你的目标和限制是什么？")
        messages = self.growth.list_pending_turns()
        self.growth.apply_reflection(messages, reflection_result(proposals=[
            proposal(messages[1::2], key=key, text="通常先澄清需求和限制。")]), "fake", "conflicting")
        self.assertEqual(self.growth.current_snapshot()[0]["status"], "uncertain")
        self.growth.rollback(accepted["version_id"])
        self.assertEqual(self.growth.current_snapshot()[0]["status"], "uncertain")
        self.assertEqual(self.growth.context_claims(), [])

    def test_pending_experiences_cannot_override_later_management_correction(self):
        from tests.test_reflection_system import proposal, reflection_result
        key = "agent.method.corrected"
        for number in range(3):
            self.conversations.save_turn(self.cid, f"比较任务{number}", "比较方案的优点和代价。")
        messages = self.growth.list_pending_turns()
        payload = reflection_result(proposals=[proposal(messages[1::2], key=key,
                                                       text="通常先比较选项的优点和代价。")])
        self.growth.apply_reflection(messages, payload, "fake", "first")
        for number in range(3):
            self.conversations.save_turn(self.cid, f"待处理任务{number}", "比较方案的优点和代价。")
        pending = self.growth.list_pending_turns()
        self.growth.correct_self(key, "是否普遍适用比较方法仍需新证据。")
        outdated = reflection_result(proposals=[proposal(pending[1::2], key=key,
                                                         text="通常先比较选项的优点和代价。")])
        self.growth.apply_reflection(pending, outdated, "fake", "stale")
        item = self.growth.current_snapshot()[0]
        self.assertEqual(item["status"], "uncertain")
        self.assertEqual(item["confidence"], 0)
        self.assertEqual(item["text"], "是否普遍适用比较方法仍需新证据。")
        self.assertEqual(self.growth.context_claims(), [])


class ConfigurationAndCLITests(unittest.TestCase):
    def test_default_is_manual_with_independent_context_disabled(self):
        with mock.patch.dict(os.environ, {}, clear=True):
            config = chat.get_reflection_config()
        self.assertEqual(config["mode"], "manual")
        self.assertFalse(config["behavior_enabled"])
        self.assertFalse(config["reflection_context_enabled"])

    def test_invalid_environment_fails_safely(self):
        for key, value in [("REFLECTION_MODE", "aggressive"), ("REFLECTION_AUTO_TURNS", "0"),
                           ("REFLECTION_TIMEOUT_SECONDS", "nan"), ("SELF_MODEL_BEHAVIOR_ENABLED", "yes"),
                           ("REFLECTION_CONTEXT_ENABLED", "maybe"), ("REFLECTION_MAX_CONTEXT_CHARS", "499")]:
            with self.subTest(key=key), mock.patch.dict(os.environ, {key: value}, clear=True):
                with self.assertRaises(ValueError):
                    chat.get_reflection_config()

    def test_growth_cli_never_sends_commands_or_reads_real_env(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "agent.db"
            client = FakeClient()
            environment = {"API_KEY": "synthetic-test-key", "API_BASE_URL": "https://example.invalid",
                           "API_MODEL": "fake", "MEMORY_ENABLED": "false", "REFLECTION_MODE": "off"}
            inputs = ["/reflect", "/self", "/self --versions", "/self --diff 1 1", "/self --rollback 1",
                      "/growth", "/reflections", "/reflections 999", "/self --bad", "/exit"]
            with (mock.patch.object(chat, "DEFAULT_DB_PATH", path), mock.patch.object(chat, "load_dotenv") as env,
                 mock.patch.object(chat, "OpenAI", return_value=client), mock.patch.dict(os.environ, environment, clear=True),
                 mock.patch("builtins.input", side_effect=inputs), mock.patch("builtins.print") as printed):
                chat.main()
            self.assertEqual(client.requests, [])
            env.assert_called_once()
            output = "\n".join(str(call) for call in printed.call_args_list)
            self.assertNotIn("synthetic-test-key", output)
            self.assertNotIn("成长操作失败", output)
            with closing(sqlite3.connect(path)) as connection:
                self.assertEqual(connection.execute("SELECT COUNT(*) FROM messages").fetchone()[0], 0)

    def test_local_migration_report_preserves_data_without_copying_private_text(self):
        from migrate_v04 import migrate
        from memory_store import MemoryStore
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "agent.db"
            with ConversationStore(path) as conversations, MemoryStore(path):
                cid = conversations.create_conversation()
                conversations.save_turn(cid, "synthetic-private-source", "synthetic-private-reply")
            with mock.patch.object(chat, "load_dotenv", side_effect=AssertionError("env read")), \
                    mock.patch.object(chat, "OpenAI", side_effect=AssertionError("API")):
                report = migrate(path)
                again = migrate(path)
            self.assertTrue(report["existing_tables_preserved"])
            self.assertTrue(report["backup_existing_tables_preserved"])
            self.assertEqual(report["before"]["messages"]["rows"], 2)
            self.assertEqual(report["integrity_check"], "ok")
            self.assertEqual(report["foreign_key_errors"], 0)
            self.assertEqual(report["growth_table_rows"]["self_model_state"], 0)
            self.assertFalse(report["api_called"])
            self.assertFalse(report["env_read"])
            self.assertNotIn("synthetic-private", json.dumps(report))
            self.assertIsNone(again["migration_backup"])


if __name__ == "__main__":
    unittest.main()
