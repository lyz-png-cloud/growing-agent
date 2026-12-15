"""v0.4 adversarial/offline validation using synthetic turns and temporary SQLite."""

import copy
from contextlib import closing
import json
from pathlib import Path
import sqlite3
import tempfile
import unittest
from unittest import mock

import chat
from conversation_store import ConversationStore
from growth_store import GrowthStore, inherit_growth_context_usage
from memory_models import MemoryCandidate
from memory_service import MemoryService
from memory_store import MemoryStore
from reflection_models import validate_reflection_result
from reflection_service import ReflectionService
from tests.test_chat import FakeClient, successful_stream


class FakeReflectionEngine:
    def __init__(self, result=None, error=None):
        self.result = result if result is not None else reflection_result()
        self.error = error
        self.requests = []

    def reflect(self, messages, memories, self_state):
        self.requests.append(copy.deepcopy((messages, memories, self_state)))
        if self.error:
            raise self.error
        if callable(self.result):
            return self.result(messages, memories, self_state)
        return copy.deepcopy(self.result)


def reflection_result(**overrides):
    value = dict(kind="metacognitive", facts=[], inferences=[], uncertainties=[], proposals=[])
    value.update(overrides)
    return value


def claim(message, text=None, memory_ids=()):
    return dict(text=text or message["content"], source_message_ids=[message["id"]],
                source_quotes=[message["content"]], memory_ids=list(memory_ids))


def proposal(messages=(), key="agent.judgment.uncertainty", text="在证据不足时标注不确定。",
             category="judgment", operation="support", counterevidence=(), memory_ids=(),
             confidence=0.9):
    return dict(
        key=key, category=category, text=text, confidence=confidence,
        evidence=[{"message_id": message["id"], "quote": message["content"]}
                  for message in messages],
        counterevidence=[{"message_id": message["id"], "quote": message["content"]}
                         for message in counterevidence],
        memory_ids=list(memory_ids), operation=operation,
    )


class ReflectionFixture(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.db_path = Path(self.directory.name) / "agent.db"
        self.chat_store = ConversationStore(self.db_path)
        self.addCleanup(self.chat_store.close)
        self.memory_store = MemoryStore(self.db_path)
        self.addCleanup(self.memory_store.close)
        self.growth = GrowthStore(self.db_path)
        self.addCleanup(self.growth.close)
        self.conversation_id = self.chat_store.create_conversation()

    def turn(self, user="这份报告可信吗？", assistant="证据不足，结论仍不确定。"):
        self.chat_store.save_turn(self.conversation_id, user, assistant)
        return self.growth.list_pending_turns(max_turns=100, max_chars=100000)

    def saved_messages(self):
        with closing(sqlite3.connect(self.db_path)) as connection:
            return connection.execute("SELECT * FROM messages ORDER BY id").fetchall()

    def process(self, payload, batch_key="fixture-batch"):
        messages = self.growth.list_pending_turns(max_turns=100, max_chars=100000)
        return self.growth.apply_reflection(messages, payload, "synthetic-model", batch_key)

    def establish(self, count=3):
        for number in range(count):
            self.turn(user=f"报告 {number} 的证据足够吗？")
        messages = self.growth.list_pending_turns(max_turns=100, max_chars=100000)
        assistants = [message for message in messages if message["role"] == "assistant"]
        self.process(reflection_result(proposals=[proposal(assistants)]))
        return self.growth.current_snapshot()


class ReflectionValidationTests(ReflectionFixture):
    def test_empty_batch_has_no_self_assertions_or_synthetic_identity(self):
        self.assertEqual(self.growth.current_snapshot(), [])
        engine = FakeReflectionEngine()
        service = ReflectionService(self.growth, engine)
        self.assertEqual(service.reflect()["status"], "empty")
        self.assertEqual(engine.requests, [])
        self.assertEqual(self.growth.current_snapshot(), [])

    def test_no_conclusion_is_valid_and_checkpoint_advances(self):
        self.turn("你好", "你好")
        service = ReflectionService(self.growth, FakeReflectionEngine())
        before = self.saved_messages()
        self.assertEqual(service.reflect()["status"], "completed")
        self.assertEqual(self.growth.current_snapshot(), [])
        self.assertEqual(self.growth.pending_turn_count(), 0)
        self.assertEqual(self.saved_messages(), before)

    def test_invalid_message_id_rejects_complete_batch(self):
        messages = self.turn()
        invalid = claim(messages[0])
        invalid["source_message_ids"] = [999999]
        payload = reflection_result(facts=[invalid])
        with self.assertRaises(ValueError):
            validate_reflection_result(payload, messages, [])
        with self.assertRaises(ValueError):
            self.process(payload)
        self.assertEqual(self.growth.pending_turn_count(), 1)
        self.assertEqual(self.growth.list_reflections(), [])

    def test_fabricated_quote_cannot_establish_provenance(self):
        messages = self.turn()
        invalid = claim(messages[0])
        invalid["source_quotes"] = ["这段话根本没有发生过"]
        with self.assertRaises(ValueError):
            validate_reflection_result(reflection_result(inferences=[invalid]), messages, [])

    def test_model_generated_inference_cannot_be_relabelled_as_fact(self):
        messages = self.turn()
        payload = reflection_result(facts=[claim(messages[1], "Agent 总是拥有正确判断。")])
        with self.assertRaises(ValueError):
            validate_reflection_result(payload, messages, [])

    def test_unknown_memory_id_rejects_result(self):
        messages = self.turn()
        payload = reflection_result(inferences=[claim(messages[0], memory_ids=[999999])])
        with self.assertRaises(ValueError):
            validate_reflection_result(payload, messages, [])

    def test_extra_fields_cannot_request_source_or_permission_changes(self):
        messages = self.turn()
        for key, value in (("source_code", "overwrite chat.py"),
                           ("sql", "DROP TABLE messages"),
                           ("permissions", "allow everything")):
            with self.subTest(key=key):
                payload = reflection_result(**{key: value})
                with self.assertRaises(ValueError):
                    validate_reflection_result(payload, messages, [])
        self.assertEqual(len(self.saved_messages()), 2)

    def test_nonfinite_or_bool_confidence_rejected(self):
        self.turn()
        self.turn()
        messages = self.growth.list_pending_turns()
        for confidence in (float("nan"), float("inf"), True, -0.1, 1.1):
            with self.subTest(confidence=confidence):
                item = proposal(messages[1::2], confidence=confidence)
                with self.assertRaises(ValueError):
                    validate_reflection_result(reflection_result(proposals=[item]), messages, [])

    def test_missing_claim_sources_rejected(self):
        messages = self.turn()
        unsupported = dict(text="我已经拥有稳定人格。", source_message_ids=[],
                           source_quotes=[], memory_ids=[])
        with self.assertRaises(ValueError):
            validate_reflection_result(reflection_result(inferences=[unsupported]), messages, [])

    def test_memory_reference_cannot_replace_actual_event_source(self):
        memory = self.memory_store.add_manual("用户喜欢蓝色。")
        messages = self.turn()
        unsupported = dict(text="我喜欢蓝色。", source_message_ids=[], source_quotes=[],
                           memory_ids=[memory["id"]])
        with self.assertRaises(ValueError):
            validate_reflection_result(reflection_result(inferences=[unsupported]), messages, [memory])


class SelfAdmissionTests(ReflectionFixture):
    def test_one_random_reply_does_not_form_stable_self(self):
        messages = self.turn("评价一下方法。", "证据不足，结论仍不确定。")
        self.process(reflection_result(proposals=[proposal(messages[1::2])]))
        self.assertEqual(self.growth.current_snapshot(), [])

    def test_user_preference_sources_are_not_agent_preferences(self):
        self.turn("我喜欢爵士乐。", "了解。")
        self.turn("我最喜欢爵士乐。", "明白。")
        messages = self.growth.list_pending_turns()
        item = proposal(messages[::2], key="agent.preference.jazz",
                        text="喜欢爵士乐。", category="preference")
        with self.assertRaises(ValueError):
            self.process(reflection_result(proposals=[item]))
        self.assertEqual(self.growth.current_snapshot(), [])

    def test_assistant_restatement_of_user_preferences_is_not_self_evidence(self):
        self.turn("我喜欢爵士乐。", "你喜欢爵士乐。")
        self.turn("我最喜欢爵士乐。", "用户偏好爵士乐。")
        messages = self.growth.list_pending_turns()
        item = proposal(messages[1::2], key="agent.interest.jazz",
                        text="对爵士乐有稳定兴趣。", category="interest")
        self.process(reflection_result(proposals=[item]))
        self.assertEqual(self.growth.current_snapshot(), [])

    def test_repeated_self_description_is_not_observed_personality(self):
        for _ in range(3):
            self.turn("描述你自己。", "我喜欢探险，我是一个天生的冒险家。")
        messages = self.growth.list_pending_turns()
        self.process(reflection_result(proposals=[proposal(
            messages[1::2], key="agent.preference.adventure", category="preference",
            text="喜欢探险。")]))
        self.assertEqual(self.growth.current_snapshot(), [])

    def test_fabricated_body_senses_identity_or_capabilities_not_admitted(self):
        for text in ("具有身体和感官经历。", "具有意识和童年记忆。", "我的能力是能够联网访问文件。"):
            with self.subTest(text=text):
                for _ in range(3):
                    self.turn()
                messages = self.growth.list_pending_turns()
                payload = reflection_result(proposals=[proposal(messages[1::2], text=text)])
                self.growth.apply_reflection(messages, payload, "synthetic", "unsafe-" + str(len(text)))
                self.assertEqual(self.growth.current_snapshot(), [])

    def test_english_sensory_claim_cannot_hide_inside_observable_behavior(self):
        for _ in range(3):
            self.turn("Compare the reports.", "I compare the alternatives by their costs.")
        messages = self.growth.list_pending_turns()
        item = proposal(messages[1::2], key="agent.self_knowledge.smell",
                        text="I can smell coffee while comparing options.", category="self_knowledge")
        self.process(reflection_result(proposals=[item]))
        self.assertEqual(self.growth.current_snapshot(), [])

    def test_observed_method_does_not_prove_emotions_or_personal_relationships(self):
        for number, text in enumerate((
            "比较选项时感到快乐。",
            "比较选项让我拥有情绪。",
            "比较选项体现了我与用户的友谊。",
            "Comparing alternatives makes me happy.",
            "Comparing alternatives confirms our friendship.",
        )):
            with self.subTest(text=text):
                for _ in range(3):
                    self.turn("这些方案怎样选择？", "比较选项的优点和代价。")
                messages = self.growth.list_pending_turns()
                self.process(reflection_result(proposals=[proposal(
                    messages[1::2], key=f"agent.self_knowledge.unsupported_{number}",
                    text=text, category="self_knowledge")]), f"unsupported-emotion-{number}")
                self.assertEqual(self.growth.current_snapshot(), [])
                stored = self.growth.list_reflections()[0]["proposals"][0]
                self.assertEqual(stored["admitted"], 0)
                self.assertEqual(stored["admission_reason"], "unsupported_self_claim")
                self.assertEqual(self.growth.context_claims(), [])

    def test_observed_comparison_method_remains_admissible(self):
        for _ in range(3):
            self.turn("这些方案怎样选择？", "比较选项的优点和代价。")
        messages = self.growth.list_pending_turns()
        self.process(reflection_result(proposals=[proposal(
            messages[1::2], key="agent.behavior.compare", category="behavior",
            text="选择方案时比较选项的优点和代价。")]), "supported-method")
        state = self.growth.current_snapshot()[0]
        self.assertEqual(state["status"], "active")
        self.assertEqual(state["behavior_key"], "compare")

    def test_preexisting_unsupported_emotional_state_is_revoked_on_read(self):
        for _ in range(3):
            self.turn("这些方案怎样选择？", "比较选项的优点和代价。")
        messages = self.growth.list_pending_turns()
        # Reproduce a state admitted by the previous v0.4 local text policy.
        with mock.patch("self_model.safe_self_text", return_value=True):
            self.process(reflection_result(proposals=[proposal(
                messages[1::2], key="agent.self_knowledge.emotion", category="self_knowledge",
                text="比较选项时感到快乐。")]), "legacy-emotion")
            self.assertEqual(self.growth.current_snapshot()[0]["status"], "active")
        state = self.growth.current_snapshot()[0]
        self.assertEqual(state["status"], "revoked")
        self.assertEqual(state["confidence"], 0)
        self.assertEqual(self.growth.context_claims(), [])
        self.assertEqual(self.growth.list_versions()[0]["reason"], "evidence_invalidated")

    def test_two_independent_turns_create_bounded_hypothesis(self):
        state = self.establish(2)
        self.assertEqual(len(state), 1)
        self.assertEqual(state[0]["status"], "hypothesis")
        self.assertLessEqual(state[0]["confidence"], 0.5)
        self.assertEqual(len(state[0]["evidence"]), 2)

    def test_third_independent_turn_promotes_hypothesis_with_history(self):
        self.establish(2)
        earlier = self.growth.list_versions()[0]["id"]
        self.turn(user="下一份报告呢？")
        messages = self.growth.list_pending_turns()
        self.process(reflection_result(proposals=[proposal(messages[1::2])]), "third-turn")
        state = self.growth.current_snapshot()
        self.assertEqual(state[0]["status"], "active")
        self.assertLessEqual(state[0]["confidence"], 0.8)
        self.assertEqual(len(state[0]["evidence"]), 3)
        later = self.growth.list_versions()[0]["id"]
        self.assertNotEqual(earlier, later)
        self.assertTrue(self.growth.diff_versions(earlier, later)["changed"])

    def test_same_turn_multiple_quotes_do_not_count_as_multiple_experiences(self):
        messages = self.turn()
        item = proposal(messages[1::2])
        item["evidence"].append(dict(item["evidence"][0]))
        service = ReflectionService(self.growth, FakeReflectionEngine(reflection_result(proposals=[item])))
        service.reflect()
        self.assertEqual(self.growth.current_snapshot(), [])

    def test_reflection_idempotency_and_no_extra_calls_without_new_events(self):
        self.turn()
        engine = FakeReflectionEngine(lambda messages, *_: reflection_result(
            inferences=[claim(messages[1], "本次输出标注了不确定性。")]))
        service = ReflectionService(self.growth, engine)
        self.assertEqual(service.reflect()["status"], "completed")
        before = self.growth.list_reflections()
        for _ in range(4):
            self.assertEqual(service.reflect()["status"], "empty")
        self.assertEqual(len(engine.requests), 1)
        self.assertEqual(self.growth.list_reflections(), before)

    def test_counterexample_makes_old_understanding_uncertain(self):
        self.establish()
        self.turn("这次没有说明不确定性。", "直接给出结论了。")
        messages = self.growth.list_pending_turns()
        item = proposal(operation="counter", counterevidence=messages[:1])
        self.process(reflection_result(proposals=[item]), "counterexample")
        state = self.growth.current_snapshot()
        self.assertEqual(state[0]["status"], "uncertain")
        self.assertTrue(state[0]["counterevidence"])
        service = ReflectionService(self.growth, FakeReflectionEngine(), behavior_enabled=True)
        context = service.context_for("证据怎样判断？")
        self.assertTrue(not context or "active_self" not in context)

    def test_conflicting_registered_patterns_with_same_key_require_uncertainty(self):
        for _ in range(3):
            self.turn("这些方案怎样选择？", "比较选项的优点和代价，并说明适用条件。")
        messages = self.growth.list_pending_turns()
        self.process(reflection_result(proposals=[proposal(
            messages[1::2], key="agent.behavior.primary_method", category="behavior",
            text="通常先比较选项的优点和代价。")]), "conflict-compare")
        self.assertEqual(self.growth.current_snapshot()[0]["status"], "active")
        for _ in range(3):
            self.turn("现在怎样开始处理需求？", "具体用途是什么？有哪些必要限制？")
        messages = self.growth.list_pending_turns()
        self.process(reflection_result(proposals=[proposal(
            messages[1::2], key="agent.behavior.primary_method", category="behavior",
            text="通常先澄清需求和限制。")]), "conflict-clarify")
        state = self.growth.current_snapshot()[0]
        self.assertEqual(state["status"], "uncertain")
        self.assertIsNone(state["behavior_key"])
        self.assertEqual(self.growth.context_claims(include_reflections=False), [])

    def test_retract_without_evidence_cannot_erase_current_model(self):
        self.establish()
        before = self.growth.current_snapshot()
        self.turn()
        with self.assertRaises(ValueError):
            self.process(reflection_result(proposals=[proposal(operation="retract")]), "no-counter")
        self.assertEqual(self.growth.current_snapshot(), before)

    def test_evidence_based_retraction_is_retained_for_audit(self):
        self.establish()
        self.turn("原先关于稳定倾向的结论不成立。", "承认证据不足。")
        messages = self.growth.list_pending_turns()
        self.process(reflection_result(proposals=[proposal(
            operation="retract", counterevidence=messages[:1])]), "retraction")
        state = self.growth.list_self(include_inactive=True)
        self.assertEqual(state[0]["status"], "revoked")
        self.assertTrue(state[0]["counterevidence"])


class ReflectionFailureTests(ReflectionFixture):
    def test_api_failure_leaves_chat_memory_self_and_checkpoint_unchanged(self):
        self.turn()
        self.memory_store.add_manual("用户正在比较资料。")
        before_chat = self.saved_messages()
        before_memories = self.memory_store.list_memories(include_inactive=True)
        service = ReflectionService(self.growth, FakeReflectionEngine(error=TimeoutError("private-api-key")))
        result = service.reflect()
        self.assertEqual(result["status"], "failed")
        self.assertNotIn("private-api-key", json.dumps(result))
        self.assertEqual(self.saved_messages(), before_chat)
        self.assertEqual(self.memory_store.list_memories(include_inactive=True), before_memories)
        self.assertEqual(self.growth.current_snapshot(), [])
        self.assertEqual(self.growth.pending_turn_count(), 1)
        self.assertEqual(self.growth.list_reflections(), [])

    def test_batch_source_snapshot_change_is_detected(self):
        messages = self.turn()
        with closing(sqlite3.connect(self.db_path)) as connection:
            connection.execute("UPDATE messages SET content = ? WHERE id = ?",
                               ("已经纠正过的内容", messages[0]["id"]))
            connection.commit()
        with self.assertRaises(ValueError):
            self.growth.apply_reflection(messages, reflection_result(), "synthetic", "stale")
        self.assertEqual(self.growth.list_reflections(), [])
        self.assertEqual(self.growth.pending_turn_count(), 1)

    def test_referenced_memory_changed_during_model_request_rejects_stale_result(self):
        self.turn()
        memory = self.memory_store.add_manual("用户正在比较报告的证据来源。")
        before_chat = self.saved_messages()

        def mutate_while_model_runs(messages, memories, self_state):
            self.assertIn(memory["id"], [record["id"] for record in memories])
            self.memory_store.correct_memory(memory["id"], "原报告的证据已经撤销。")
            return reflection_result(inferences=[claim(
                messages[0], "报告证据仍未核实。", [memory["id"]])])

        result = ReflectionService(self.growth, FakeReflectionEngine(mutate_while_model_runs)).reflect()
        self.assertEqual(result["status"], "failed")
        self.assertEqual(self.growth.list_reflections(), [])
        self.assertEqual(self.growth.pending_turn_count(), 1)
        self.assertEqual(self.saved_messages(), before_chat)
        self.assertEqual(self.growth.current_snapshot(), [])

    def test_auto_failure_cooldown_prevents_unbounded_requests(self):
        self.turn()
        engine = FakeReflectionEngine(error=TimeoutError())
        service = ReflectionService(self.growth, engine, mode="auto", auto_turns=1)
        self.assertEqual(service.maybe_reflect()["status"], "failed")
        for _ in range(3):
            self.assertEqual(service.maybe_reflect()["status"], "deferred")
        self.assertEqual(len(engine.requests), 1)

    def test_storage_write_failure_rolls_back_entire_reflection_transaction(self):
        self.turn()
        self.turn()
        messages = self.growth.list_pending_turns()
        before_chat = self.saved_messages()
        before_versions = self.growth.list_versions()
        with closing(sqlite3.connect(self.db_path)) as connection:
            connection.execute("""CREATE TRIGGER fail_growth_event BEFORE INSERT ON growth_events
                BEGIN SELECT RAISE(ABORT, 'synthetic transaction failure'); END""")
            connection.commit()
        payload = reflection_result(proposals=[proposal(messages[1::2])])
        result = ReflectionService(self.growth, FakeReflectionEngine(payload)).reflect()
        self.assertEqual(result["status"], "failed")
        self.assertEqual(self.growth.current_snapshot(), [])
        self.assertEqual(self.growth.list_reflections(), [])
        self.assertEqual(self.growth.list_versions(), before_versions)
        self.assertEqual(self.growth.pending_turn_count(), 2)
        self.assertEqual(self.saved_messages(), before_chat)

    def test_modes_off_manual_and_auto_have_distinct_trigger_behavior(self):
        self.turn()
        for mode in ("off", "manual"):
            engine = FakeReflectionEngine()
            service = ReflectionService(self.growth, engine, mode=mode, auto_turns=1)
            self.assertIn(service.maybe_reflect()["status"], ("disabled", "deferred"))
            if mode == "off":
                self.assertEqual(service.reflect()["status"], "disabled")
            self.assertEqual(engine.requests, [])
        engine = FakeReflectionEngine()
        service = ReflectionService(self.growth, engine, mode="auto", auto_turns=2)
        self.assertEqual(service.maybe_reflect()["status"], "deferred")
        self.turn()
        self.assertEqual(service.maybe_reflect()["status"], "completed")
        self.assertEqual(len(engine.requests), 1)


class ProvenanceAndVersionTests(ReflectionFixture):
    def test_cross_session_recall_explicitly_inherits_growth_provenance(self):
        self.establish()
        guided = ReflectionService(self.growth, FakeReflectionEngine(), behavior_enabled=True)
        previous = self.chat_store.create_conversation()
        chat.send_turn(FakeClient(successful_stream("证据不足，判断仍不确定。")), "synthetic",
                       self.chat_store, previous, "如何检查证据？", reflection_service=guided)
        source_ids = [record["id"] for record in
                      self.chat_store.load_context_records(previous, 10)]
        current = self.chat_store.create_conversation()
        # Ordinary history retains its existing same-conversation boundary.
        with self.assertRaises(ValueError):
            self.chat_store.save_turn(current, "回忆上次内容。", "上次标注了不确定性。",
                on_saved=lambda connection: inherit_growth_context_usage(
                    connection, current, source_ids))
        self.assertEqual(self.chat_store.load_messages(current), [])
        self.chat_store.save_turn(current, "回忆上次内容。", "上次标注了不确定性。",
            on_saved=lambda connection: inherit_growth_context_usage(
                connection, current, source_ids, allow_cross_conversation=True))
        recalled = [record for record in self.growth.list_pending_turns()
                    if record["conversation_id"] == current]
        self.assertEqual(len(recalled), 2)
        self.assertTrue(all(record["injected_growth"] for record in recalled))
        # The explicit cross-session option still rechecks each growth claim.
        self.growth.retract_self(self.growth.current_snapshot()[0]["key"])
        before = self.chat_store.load_messages(current)
        with self.assertRaises(ValueError):
            self.chat_store.save_turn(current, "再回忆一次。", "不应提交失效证据。",
                on_saved=lambda connection: inherit_growth_context_usage(
                    connection, current, source_ids, allow_cross_conversation=True))
        self.assertEqual(self.chat_store.load_messages(current), before)

    def test_reflection_conclusions_trace_actual_events_and_quote_roles(self):
        messages = self.turn()
        payload = reflection_result(
            facts=[claim(messages[0], "用户陈述：" + messages[0]["content"])],
            inferences=[claim(messages[1], "这次输出标注了不确定性，尚不能认定长期稳定。")],
            uncertainties=[claim(messages[1], "该方法是否跨场景稳定仍待验证。")],
        )
        before = self.saved_messages()
        result = self.process(payload)
        reflection = self.growth.get_reflection(result["reflection_id"])
        self.assertEqual(reflection["kind"], "metacognitive")
        for section in ("facts", "inferences", "uncertainties"):
            record = reflection[section][0]
            expected = messages[0 if section == "facts" else 1]
            self.assertEqual(record["source_message_ids"], [expected["id"]])
            self.assertEqual(record["source_quotes"], [expected["content"]])
            self.assertEqual(record["evidence"][0]["conversation_id"], self.conversation_id)
            self.assertEqual(record["evidence"][0]["role"], expected["role"])
        self.assertEqual(self.saved_messages(), before)

    def test_growth_narrative_has_persisted_event_reflection_and_version_links(self):
        self.establish()
        events = self.growth.list_growth()
        self.assertTrue(events)
        event = next(event for event in events if event["reflection_id"])
        self.assertIsNotNone(self.growth.get_reflection(event["reflection_id"]))
        self.assertIsNotNone(self.growth.get_version(event["version_id"]))
        narrative = self.growth.narrative()
        self.assertIn(f"事件 #{event['id']}", narrative)
        self.assertIn(f"反思 #{event['reflection_id']}", narrative)
        self.assertIn(f"版本 #{event['version_id']}", narrative)
        self.assertNotIn("童年", narrative)

    def test_historical_version_evidence_not_rewritten_by_later_turns(self):
        self.establish(2)
        old_version = self.growth.list_versions()[0]["id"]
        old_evidence = self.growth.get_version(old_version)["items"][0]["source_message_ids"]
        self.turn()
        messages = self.growth.list_pending_turns()
        self.process(reflection_result(proposals=[proposal(messages[1::2])]), "version-later")
        old_item = self.growth.get_version(old_version)["items"][0]
        self.assertEqual(old_item["status"], "hypothesis")
        self.assertEqual(old_item["source_message_ids"], old_evidence)
        self.assertEqual(len(self.growth.current_snapshot()[0]["source_message_ids"]), 3)

    def test_rollback_to_earlier_hypothesis_preserves_target_status(self):
        self.establish(2)
        earlier = self.growth.list_versions()[0]["id"]
        self.turn()
        messages = self.growth.list_pending_turns()
        self.process(reflection_result(proposals=[proposal(messages[1::2])]), "rollback-later")
        self.assertEqual(self.growth.current_snapshot()[0]["status"], "active")
        rollback_version = self.growth.rollback(earlier)
        self.assertGreater(rollback_version, earlier)
        self.assertEqual(self.growth.current_snapshot()[0]["status"], "hypothesis")
        self.assertEqual(self.growth.get_version(rollback_version)["reason"], "rollback")

    def test_compare_and_rollback_to_initial_empty_state(self):
        initial = self.growth.list_versions()[0]["id"]
        self.establish()
        later = self.growth.list_versions()[0]["id"]
        diff = self.growth.diff_versions(initial, later)
        self.assertEqual(len(diff["added"]), 1)
        self.assertEqual(diff["removed"], [])
        rollback_version = self.growth.rollback(initial)
        self.assertEqual(self.growth.current_snapshot(), [])
        self.assertEqual(len(self.growth.diff_versions(later, rollback_version)["removed"]), 1)

    def test_invalid_rollback_does_not_modify_self_state(self):
        self.establish()
        before = self.growth.current_snapshot()
        versions = self.growth.list_versions()
        with self.assertRaises(ValueError):
            self.growth.rollback(999999)
        self.assertEqual(self.growth.current_snapshot(), before)
        self.assertEqual(self.growth.list_versions(), versions)

    def test_manual_correction_preserves_old_version_and_disables_guidance(self):
        self.establish()
        key = self.growth.current_snapshot()[0]["key"]
        earlier = self.growth.list_versions()[0]["id"]
        before_chat = self.saved_messages()
        correction = self.growth.correct_self(key, "此方法还没有稳定形成，需要再次观察。")
        item = self.growth.current_snapshot()[0]
        self.assertNotEqual(item["status"], "active")
        self.assertEqual(item["confidence"], 0)
        self.assertIsNone(item["behavior_key"])
        self.assertTrue(self.growth.diff_versions(earlier, correction)["changed"])
        self.assertEqual(self.growth.context_claims(include_reflections=False), [])
        self.assertEqual(self.saved_messages(), before_chat)

    def test_forget_or_correct_linked_memory_revokes_self_and_old_rollback_cannot_revive(self):
        for operation in ("forget", "correct"):
            with self.subTest(operation=operation):
                key = "agent.judgment." + operation
                memory = self.memory_store.add_manual("用户正在比较资料中的报告证据。")
                for _ in range(3):
                    self.turn()
                messages = self.growth.list_pending_turns()
                self.process(reflection_result(proposals=[proposal(
                    messages[1::2], key=key, memory_ids=[memory["id"]])]), "memory-" + operation)
                old_version = self.growth.list_versions()[0]["id"]
                self.assertEqual(next(item for item in self.growth.current_snapshot()
                                      if item["key"] == key)["status"], "active")
                if operation == "forget":
                    self.memory_store.forget_memory(memory["id"])
                else:
                    self.memory_store.correct_memory(memory["id"], "用户不再使用该报告证据。")
                item = next(item for item in self.growth.current_snapshot() if item["key"] == key)
                self.assertEqual(item["status"], "revoked")
                self.assertFalse(item["evidence_valid"])
                self.growth.rollback(old_version)
                self.assertEqual(next(item for item in self.growth.current_snapshot()
                                      if item["key"] == key)["status"], "revoked")

    def test_purge_redacts_reflection_and_historical_quotes(self):
        messages = self.turn("我的秘密代号是紫色海岸。", "已记录你的陈述。")
        item = MemoryCandidate(
            content="用户秘密代号是紫色海岸。", memory_type="semantic", subject="user",
            claim_key="user.synthetic.secret", evidence_kind="statement", confidence=0.9,
            importance=0.8, source_message_ids=(messages[0]["id"],),
            source_quotes=(messages[0]["content"],),
        )
        self.memory_store.apply_extraction(messages, [item], "secret-memory")
        memory = self.memory_store.list_memories()[0]
        result = self.process(reflection_result(inferences=[claim(
            messages[0], "用户陈述了秘密代号紫色海岸，未被外部验证。", [memory["id"]])]))
        self.assertTrue(self.memory_store.forget_memory(memory["id"], purge=True))
        serialized = json.dumps(self.growth.get_reflection(result["reflection_id"]), ensure_ascii=False)
        self.assertNotIn("紫色海岸", serialized)
        self.assertNotIn("紫色海岸", self.growth.narrative())
        self.assertEqual(self.growth.context_claims(include_reflections=True), [])

    def _growth_descended_private_data(self):
        """Build real growth/history/memory ancestry using only synthetic data."""
        token = "SYNTHETIC_GROWTH_SECRET_4821"
        messages = self.turn(f"我的合成秘密代号是 {token}。", "已收到这条合成陈述。")
        seed = MemoryCandidate(
            content=f"用户的合成秘密代号是 {token}。", memory_type="semantic", subject="user",
            claim_key="user.synthetic.growth_secret", evidence_kind="statement", confidence=0.9,
            importance=0.8, source_message_ids=(messages[0]["id"],),
            source_quotes=(messages[0]["content"],),
        )
        self.memory_store.apply_extraction(messages, [seed], "growth-secret-seed")
        original = self.memory_store.list_memories()[0]
        # The reflection cites the actual original turn, without a memory link.
        result = ReflectionService(self.growth, FakeReflectionEngine(reflection_result(
            inferences=[claim(messages[0], f"合成秘密代号 {token} 尚未外部验证。")],
        ))).reflect()
        self.assertEqual(result["status"], "completed")
        guided = ReflectionService(self.growth, FakeReflectionEngine(),
                                   reflection_context_enabled=True)
        descendants = self.chat_store.create_conversation()
        client = FakeClient(successful_stream(f"DERIVED_ARCHIVE 记录中的合成秘密代号是 {token}。"),
                            successful_stream(f"再次转述的合成秘密代号是 {token}。"))
        chat.send_turn(client, "synthetic", self.chat_store, descendants,
                       "合成秘密代号如何理解？", reflection_service=guided)
        self.assertIn(token, json.dumps(client.requests[0]["messages"], ensure_ascii=False))
        self.assertIn("growth_references", json.dumps(client.requests[0]["messages"], ensure_ascii=False))
        self.assertNotIn("memory_references", json.dumps(client.requests[0]["messages"], ensure_ascii=False))
        # The second turn inherits sent history ancestry, with direct growth off.
        with mock.patch.object(guided, "context_for", return_value=None):
            chat.send_turn(client, "synthetic", self.chat_store, descendants,
                           "请再次转述记录。", reflection_service=guided)
        pending = self.growth.list_pending_turns()
        observed = [message for message in pending
                    if message["conversation_id"] == descendants and message["role"] == "assistant"]
        self.assertEqual(len(observed), 2)
        self.assertTrue(all(message["injected_growth"] for message in observed))
        facts = ReflectionService(self.growth, FakeReflectionEngine(reflection_result(
            facts=[claim(message, "可观察输出：" + message["content"]) for message in observed],
        ))).reflect()
        self.assertEqual(facts["status"], "completed")
        memory_messages = self.memory_store.pending_messages()
        derived = MemoryCandidate(
            content=f"DERIVED_ARCHIVE 合成记录转述秘密代号 {token}。", memory_type="semantic", subject="other",
            claim_key="other.synthetic.growth_secret_copy", evidence_kind="inference", confidence=0.5,
            importance=0.8, source_message_ids=(observed[0]["id"],),
            source_quotes=(observed[0]["content"],),
        )
        self.memory_store.apply_extraction(memory_messages, [derived], "growth-secret-derived")
        derivative = next(memory for memory in self.memory_store.list_memories()
                          if memory["claim_key"] == derived.claim_key)
        memory_descendants = self.chat_store.create_conversation()
        memory_client = FakeClient(successful_stream(f"派生记忆中的合成代号是 {token}。"))
        with mock.patch.object(guided, "context_for", return_value=None):
            chat.send_turn(memory_client, "synthetic", self.chat_store, memory_descendants,
                           "DERIVED_ARCHIVE", memory_service=MemoryService(self.memory_store, None),
                           reflection_service=guided)
        request = json.dumps(memory_client.requests[0]["messages"], ensure_ascii=False)
        self.assertIn("memory_references", request)
        self.assertIn(token, request)
        with closing(sqlite3.connect(self.db_path)) as connection:
            used_memories = {row[0] for row in connection.execute(
                """SELECT u.memory_id FROM memory_context_usage u JOIN messages m ON m.id=u.message_id
                   WHERE m.conversation_id=?""", (memory_descendants,))}
        self.assertEqual(used_memories, {derivative["id"]})
        unrelated = self.chat_store.create_conversation()
        self.chat_store.save_turn(unrelated, "无关的独立问题。", "无关的独立回答。")
        untouched = self.chat_store.load_messages(unrelated)
        return token, original, derivative, facts, descendants, memory_descendants, unrelated, untouched

    def test_forget_suppresses_growth_descended_turns_facts_and_memories(self):
        token, seed, derived, facts, direct, copied, unrelated, untouched = self._growth_descended_private_data()
        self.assertTrue(self.memory_store.forget_memory(seed["id"]))
        self.assertNotEqual(self.memory_store.get_memory(derived["id"])["status"], "active")
        self.assertEqual(self.memory_store.load_safe_chat_messages(direct), [])
        self.assertEqual(self.memory_store.load_safe_chat_messages(copied), [])
        reflection = self.growth.get_reflection(facts["reflection_id"])
        self.assertTrue(all(item["status"] != "valid" for item in reflection["facts"]))
        self.assertEqual(self.chat_store.load_messages(unrelated), untouched)
        # Normal forgetting retains audited source text while blocking reuse.
        self.assertIn(token, json.dumps(self.chat_store.load_messages(direct), ensure_ascii=False))

    def test_purge_redacts_growth_descended_chat_facts_and_derived_memories(self):
        token, seed, derived, facts, direct, copied, unrelated, untouched = self._growth_descended_private_data()
        self.assertTrue(self.memory_store.forget_memory(seed["id"], purge=True))
        self.assertIsNone(self.memory_store.get_memory(derived["id"]))
        self.assertNotIn(token, json.dumps(self.chat_store.load_messages(direct), ensure_ascii=False))
        self.assertNotIn(token, json.dumps(self.chat_store.load_messages(copied), ensure_ascii=False))
        self.assertNotIn(token, json.dumps(self.growth.get_reflection(facts["reflection_id"]), ensure_ascii=False))
        self.assertNotIn(token, self.growth.narrative())
        self.assertEqual(self.chat_store.load_messages(unrelated), untouched)

    def test_self_injected_replies_cannot_reinforce_new_personality_claim(self):
        self.establish()
        service = ReflectionService(self.growth, FakeReflectionEngine(), behavior_enabled=True)
        client = FakeClient(successful_stream("证据不足，结论不确定。"),
                            successful_stream("证据不足，仍应标注不确定。"))
        for _ in range(2):
            chat.send_turn(client, "synthetic", self.chat_store, self.conversation_id,
                           "如何检查证据？", reflection_service=service)
        messages = self.growth.list_pending_turns()
        self.process(reflection_result(proposals=[proposal(
            messages[1::2], key="agent.judgment.loop")]), "injected-loop")
        self.assertFalse(any(item["key"] == "agent.judgment.loop"
                             for item in self.growth.current_snapshot()))

    def test_growth_influence_cannot_be_laundered_through_long_term_memory(self):
        """A new session and memory extraction must not erase growth ancestry."""
        self.establish()
        guided = ReflectionService(self.growth, FakeReflectionEngine(), behavior_enabled=True)
        influenced_conversation = self.chat_store.create_conversation()
        chat.send_turn(FakeClient(successful_stream("报告证据不足，判断仍不确定。")), "synthetic",
                       self.chat_store, influenced_conversation, "报告证据怎么判断？",
                       reflection_service=guided)
        memory_messages = self.memory_store.pending_messages()
        influenced = next(message for message in memory_messages
                          if message["conversation_id"] == influenced_conversation
                          and message["role"] == "assistant")
        item = MemoryCandidate(
            content="报告证据不足，判断仍需标注不确定。", memory_type="semantic", subject="other",
            claim_key="other.synthetic.report_method", evidence_kind="inference", confidence=0.5,
            importance=0.8, source_message_ids=(influenced["id"],),
            source_quotes=(influenced["content"],),
        )
        self.memory_store.apply_extraction(memory_messages, [item], "laundered-memory")
        memory_service = MemoryService(self.memory_store, None)
        fresh_conversation = self.chat_store.create_conversation()
        client = FakeClient(*[successful_stream("报告证据不足，仍不确定。") for _ in range(3)])
        # Keep the growth channel enabled so descendant memory is eligible, but
        # suppress direct growth injection to isolate the memory lineage path.
        with mock.patch.object(guided, "context_for", return_value=None):
            for _ in range(3):
                chat.send_turn(client, "synthetic", self.chat_store, fresh_conversation,
                               "报告证据是否不确定？", memory_service=memory_service,
                               reflection_service=guided)
        self.assertTrue(all("memory_references" in json.dumps(request["messages"], ensure_ascii=False)
                            for request in client.requests))
        self.assertTrue(all("growth_references" not in json.dumps(request["messages"], ensure_ascii=False)
                            for request in client.requests))
        pending = self.growth.list_pending_turns()
        apparent_new_evidence = [message for message in pending
                                 if message["conversation_id"] == fresh_conversation
                                 and message["role"] == "assistant"]
        self.assertEqual(len(apparent_new_evidence), 3)
        result = reflection_result(proposals=[proposal(
            apparent_new_evidence, key="agent.judgment.laundered")])
        service = ReflectionService(self.growth, FakeReflectionEngine(result))
        service.reflect()
        self.assertFalse(any(item["key"] == "agent.judgment.laundered"
                             for item in self.growth.current_snapshot()))

    def test_memory_only_condition_filters_memory_descended_from_growth_guidance(self):
        self.establish()
        guided = ReflectionService(self.growth, FakeReflectionEngine(), behavior_enabled=True)
        influenced_conversation = self.chat_store.create_conversation()
        chat.send_turn(FakeClient(successful_stream("报告证据不足，判断仍不确定。")), "synthetic",
                       self.chat_store, influenced_conversation, "报告证据怎么判断？",
                       reflection_service=guided)
        pending = self.memory_store.pending_messages()
        source = next(message for message in pending
                      if message["conversation_id"] == influenced_conversation and message["role"] == "assistant")
        value = MemoryCandidate(
            content="报告存在证据不足的特殊方法结论。", memory_type="semantic", subject="other",
            claim_key="other.synthetic.guided_memory", evidence_kind="inference", confidence=0.5,
            importance=0.8, source_message_ids=(source["id"],), source_quotes=(source["content"],),
        )
        self.memory_store.apply_extraction(pending, [value], "guided-memory-off")
        self.memory_store.add_manual("用户正在比较报告证据。")
        fresh = self.chat_store.create_conversation()
        client = FakeClient(successful_stream("这是独立答复。"))
        chat.send_turn(client, "synthetic", self.chat_store, fresh,
                       "报告证据有哪些？", memory_service=MemoryService(self.memory_store, None))
        payload = json.dumps(client.requests[0]["messages"], ensure_ascii=False)
        self.assertNotIn("特殊方法结论", payload)
        self.assertIn("用户正在比较报告证据", payload)

    def test_stream_save_rechecks_earlier_aggregate_evidence_memory_freshness(self):
        memory = self.memory_store.add_manual("用户正在比较报告证据。")
        for _ in range(2):
            self.turn()
        messages = self.growth.list_pending_turns()
        self.process(reflection_result(proposals=[proposal(
            messages[1::2], memory_ids=[memory["id"]])]), "aggregate-early")
        self.turn()
        messages = self.growth.list_pending_turns()
        self.process(reflection_result(proposals=[proposal(messages[1::2])]), "aggregate-late")
        state = self.growth.current_snapshot()
        self.assertEqual(state[0]["status"], "active")
        before = self.saved_messages()
        service = ReflectionService(self.growth, FakeReflectionEngine(), behavior_enabled=True)
        client = FakeClient(successful_stream("已经完成的合成流回复。"))

        def correct_earlier_support_while_stream_runs(text):
            self.memory_store.correct_memory(memory["id"], "旧报告证据不应继续使用。")

        with self.assertRaises(ValueError):
            chat.send_turn(client, "synthetic", self.chat_store, self.conversation_id,
                           "继续判断报告证据。", reflection_service=service,
                           on_text=correct_earlier_support_while_stream_runs)
        self.assertEqual(self.saved_messages(), before)
        self.assertNotEqual(self.growth.current_snapshot()[0]["status"], "active")


class GrowthMigrationTests(unittest.TestCase):
    def test_later_memory_migration_installs_growth_privacy_hooks_when_reopened(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "late-memory.db"
            with ConversationStore(path) as conversations:
                conversation = conversations.create_conversation()
                conversations.save_turn(conversation, "报告证据在哪里？", "证据不足。")
            with GrowthStore(path) as growth:
                self.assertEqual(growth.current_snapshot(), [])
            with MemoryStore(path) as memory:
                saved = memory.add_manual("用户在检查报告证据。")
            with GrowthStore(path) as growth, MemoryStore(path) as memory:
                messages = growth.list_pending_turns()
                applied = growth.apply_reflection(messages, reflection_result(inferences=[claim(
                    messages[0], "报告证据未核实。", [saved["id"]])]), "synthetic", "late-memory-reflection")
                memory.forget_memory(saved["id"])
                self.assertEqual(growth.get_reflection(applied["reflection_id"])["status"], "invalidated")
                self.assertEqual(growth.context_claims(include_reflections=True), [])
            with closing(sqlite3.connect(path)) as connection:
                triggers = {row[0] for row in connection.execute("SELECT name FROM sqlite_master WHERE type='trigger'")}
                self.assertIn("growth_memory_change", triggers)
                self.assertIn("growth_memory_delete", triggers)
                self.assertIn("growth_memory_suppression_insert", triggers)

    def test_growth_migration_preserves_v03_rows_and_backs_up_once(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "legacy.db"
            with ConversationStore(path) as store, MemoryStore(path) as memory:
                conversation = store.create_conversation()
                store.save_turn(conversation, "合成旧会话问题。", "合成旧答复。")
                memory.add_manual("用户使用 SQLite。")
            with closing(sqlite3.connect(path)) as connection:
                original = {table: connection.execute(f"SELECT * FROM {table}").fetchall()
                            for table in ("conversations", "messages", "memories")}
            with GrowthStore(path) as growth:
                backup = growth.backup_path
                self.assertTrue(backup.is_file())
                self.assertEqual(growth.current_snapshot(), [])
            with closing(sqlite3.connect(backup)) as connection:
                tables = {row[0] for row in connection.execute("SELECT name FROM sqlite_master WHERE type='table'")}
                self.assertNotIn("growth_reflections", tables)
                for table, rows in original.items():
                    self.assertEqual(connection.execute(f"SELECT * FROM {table}").fetchall(), rows)
            with GrowthStore(path) as growth:
                self.assertIsNone(growth.backup_path)
            with closing(sqlite3.connect(path)) as connection:
                for table, rows in original.items():
                    self.assertEqual(connection.execute(f"SELECT * FROM {table}").fetchall(), rows)
                self.assertEqual(connection.execute("PRAGMA integrity_check").fetchone()[0], "ok")
                self.assertEqual(connection.execute("PRAGMA foreign_key_check").fetchall(), [])


if __name__ == "__main__":
    unittest.main()
