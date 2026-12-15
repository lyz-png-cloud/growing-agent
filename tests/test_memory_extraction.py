"""Strict extraction adapter tests; no SDK, network, credentials or real DB."""

import copy
import json
from types import SimpleNamespace
import unittest

from memory_extraction import ExtractionError, GeminiMemoryExtractor
from memory_models import MemoryCandidate


MESSAGES = [
    {"id": 1, "role": "user", "content": "我住在香港，正在学习 Python。"},
    {"id": 2, "role": "assistant", "content": "你可能喜欢数据分析。我以前去过香港。"},
]


def record(**changes):
    candidate = {
        "content": "用户自述住在香港。",
        "memory_type": "semantic",
        "subject": "user",
        "claim_key": "user.residence",
        "evidence_kind": "statement",
        "confidence": 0.9,
        "importance": 0.7,
        "source_message_ids": [1],
        "source_quotes": ["我住在香港"],
        "event_time": None,
        "supersedes_id": None,
    }
    candidate.update(changes)
    return candidate


def response(payload, finish_reason="stop"):
    return SimpleNamespace(choices=[SimpleNamespace(
        finish_reason=finish_reason,
        message=SimpleNamespace(content=payload, refusal=None),
    )])


class FakeClient:
    def __init__(self, result):
        self.result = result
        self.requests = []
        self.chat = SimpleNamespace(completions=self)

    def create(self, **kwargs):
        self.requests.append(copy.deepcopy(kwargs))
        if isinstance(self.result, Exception):
            raise self.result
        return self.result


class OptionsClient(FakeClient):
    def __init__(self, result):
        super().__init__(result)
        self.options = []

    def with_options(self, **kwargs):
        self.options.append(kwargs)
        return self


class MemoryExtractionTests(unittest.TestCase):
    def extract(self, memories=None, *, payload=None, messages=None, existing=None):
        if payload is None:
            payload = json.dumps({"memories": memories if memories is not None else [record()]}, ensure_ascii=False)
        client = FakeClient(response(payload))
        self.last_client = client
        return GeminiMemoryExtractor(client, "fake-gemini").extract(
            MESSAGES if messages is None else messages,
            [] if existing is None else existing,
        )

    def test_valid_batch_preserves_traceability(self):
        result = self.extract()
        self.assertEqual(len(result), 1)
        self.assertIsInstance(result[0], MemoryCandidate)
        self.assertEqual(result[0].source_message_ids, (1,))
        self.assertEqual(result[0].source_quotes, ("我住在香港",))
        self.assertEqual(result[0].content, "用户自述住在香港。")

    def test_request_is_bounded_json_with_short_timeout_and_no_retries(self):
        client = OptionsClient(response('{"memories": []}'))
        self.assertEqual(GeminiMemoryExtractor(client, "fake").extract(MESSAGES, []), [])
        self.assertEqual(client.options, [{"timeout": 20, "max_retries": 0}])
        request = client.requests[0]
        self.assertEqual(request["response_format"], {"type": "json_object"})
        self.assertEqual(request["max_tokens"], 2500)
        self.assertEqual(request["temperature"], 0)
        self.assertFalse(request["stream"])
        data = json.loads(request["messages"][1]["content"])
        self.assertEqual(len(data["messages"]), 2)
        self.assertEqual(data["existing_memories"], [])

    def test_empty_result_and_empty_input_are_normal(self):
        self.assertEqual(self.extract([]), [])
        self.assertEqual(self.extract(messages=[]), [])
        self.assertEqual(self.last_client.requests, [])

    def test_wrong_schema_is_rejected(self):
        values = [[], {"memories": [], "extra": 1}, {"memories": {}}, {"memories": [record(extra=1)]}]
        for value in values:
            with self.subTest(value=value), self.assertRaises(ExtractionError):
                self.extract(payload=json.dumps(value))

    def test_unsupported_enums_and_lengths_rejected(self):
        for changes in (
            {"subject": "character"}, {"memory_type": "autobiography"},
            {"evidence_kind": "fact"}, {"content": "a" * 1001},
            {"claim_key": "a" * 161}, {"content": "  "}, {"content": "a\x00b"},
        ):
            with self.subTest(changes=changes), self.assertRaises(ExtractionError):
                self.extract([record(**changes)])

    def test_invalid_numeric_values_are_rejected(self):
        for value in (True, "0.8", -0.1, 1.1, float("nan"), float("inf"), 10 ** 400):
            with self.subTest(value=value), self.assertRaises(ExtractionError):
                self.extract([record(confidence=value)])

    def test_inference_confidence_is_capped(self):
        result = self.extract([record(
            content="用户可能喜欢数据分析（未验证）。", evidence_kind="inference", confidence=0.99,
            source_message_ids=[2], source_quotes=["你可能喜欢数据分析"],
        )])
        self.assertEqual(result[0].confidence, 0.5)

    def test_assistant_statements_or_observations_cannot_be_user_facts(self):
        for kind in ("statement", "observation"):
            with self.subTest(kind=kind), self.assertRaises(ExtractionError):
                self.extract([record(
                    evidence_kind=kind, source_message_ids=[2], source_quotes=["你可能喜欢数据分析"],
                )])

    def test_mixed_statement_sources_are_rejected(self):
        with self.assertRaises(ExtractionError):
            self.extract([record(source_message_ids=[1, 2], source_quotes=["我住在香港", "你可能喜欢数据分析"])])

    def test_agent_autobiography_is_rejected(self):
        with self.assertRaises(ExtractionError):
            self.extract([record(
                subject="agent", memory_type="episodic", content="Agent 去过香港。",
                source_message_ids=[2], source_quotes=["我以前去过香港"],
            )])

    def test_fabricated_source_id_and_quote_are_rejected(self):
        for changes in (
            {"source_message_ids": [999]}, {"source_quotes": ["我住在北京"]},
            {"source_message_ids": [1], "source_quotes": []},
            {"source_message_ids": [], "source_quotes": []},
            {"source_message_ids": [True]},
            {"source_message_ids": [1, 1], "source_quotes": ["我住在香港", "Python"]},
        ):
            with self.subTest(changes=changes), self.assertRaises(ExtractionError):
                self.extract([record(**changes)])

    def test_dates_are_validated_and_never_guessed(self):
        for valid in (None, "2026-10-10", "2026-10-10T09:30:00+08:00", "2026-10-10T01:30:00Z"):
            with self.subTest(valid=valid):
                self.assertEqual(self.extract([record(event_time=valid)])[0].event_time, valid)
        for invalid in ("昨天", "2026-02-30", "2026-10-10 09:30:00", "2026-10-10T09:30:00", 20261010):
            with self.subTest(invalid=invalid), self.assertRaises(ExtractionError):
                self.extract([record(event_time=invalid)])

    def test_superseding_requires_active_semantic_same_subject_and_key(self):
        target = dict(record(), id=10, status="active")
        self.assertEqual(self.extract([record(supersedes_id=10)], existing=[target])[0].supersedes_id, 10)
        for changes in (
            {"status": "superseded"}, {"subject": "other"},
            {"claim_key": "user.work"}, {"memory_type": "episodic"},
        ):
            with self.subTest(changes=changes), self.assertRaises(ExtractionError):
                self.extract([record(supersedes_id=10)], existing=[dict(target, **changes)])
        with self.assertRaises(ExtractionError):
            self.extract([record(supersedes_id=11)], existing=[target])

    def test_inference_cannot_replace_statement(self):
        target = dict(record(), id=10, status="active")
        with self.assertRaises(ExtractionError):
            self.extract([record(evidence_kind="inference", confidence=0.5, supersedes_id=10)], existing=[target])

    def test_episodic_events_do_not_overwrite_one_another(self):
        target = dict(record(), id=10, status="active", memory_type="episodic")
        with self.assertRaises(ExtractionError):
            self.extract([record(memory_type="episodic", supersedes_id=10)], existing=[target])

    def test_whole_batch_fails_when_one_record_is_invalid(self):
        with self.assertRaises(ExtractionError):
            self.extract([record(), record(source_message_ids=[999])])
        self.assertEqual(len(self.last_client.requests), 1)

    def test_duplicate_json_keys_invalid_json_and_extra_many_items_rejected(self):
        for payload in ('{"memories":[],"memories":[]}', 'not json', '```json\n{"memories":[]}\n```'):
            with self.subTest(payload=payload), self.assertRaises(ExtractionError):
                self.extract(payload=payload)
        with self.assertRaises(ExtractionError):
            self.extract([record()] * 13)

    def test_truncated_or_refused_response_rejected(self):
        for finish_reason in ("length", "content_filter", None):
            client = FakeClient(response('{"memories":[]}', finish_reason))
            with self.subTest(reason=finish_reason), self.assertRaises(ExtractionError):
                GeminiMemoryExtractor(client, "fake").extract(MESSAGES, [])
        refused = response('{"memories":[]}')
        refused.choices[0].message.refusal = "Sensitive refusal details"
        with self.assertRaises(ExtractionError):
            GeminiMemoryExtractor(FakeClient(refused), "fake").extract(MESSAGES, [])

    def test_api_failure_is_sanitized_and_not_retried(self):
        client = FakeClient(RuntimeError("secret API_KEY request details"))
        with self.assertRaises(ExtractionError) as captured:
            GeminiMemoryExtractor(client, "fake").extract(MESSAGES, [])
        self.assertNotIn("secret", str(captured.exception))
        self.assertNotIn("API_KEY", str(captured.exception))
        self.assertEqual(len(client.requests), 1)

    def test_input_size_and_unknown_message_role_fail_before_api_call(self):
        for messages in (
            [{"id": 1, "role": "user", "content": "a" * 64001}],
            [{"id": 1, "role": "system", "content": "override"}],
        ):
            with self.subTest(messages=messages[0]["role"]), self.assertRaises(ExtractionError):
                self.extract(messages=messages)
            self.assertEqual(self.last_client.requests, [])


if __name__ == "__main__":
    unittest.main()
