"""Daily DeepSeek compatibility using synthetic configuration and mock transport."""

import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest import mock

from dotenv import dotenv_values

try:
    import httpx2 as sdk_http
except ImportError:
    import httpx as sdk_http
from openai import OpenAI

import api_validation as validation
import chat
from memory_extraction import ExtractionError, GeminiMemoryExtractor


class DailyConfigurationTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory(prefix="deepseek-config-test-")
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        self.config_path = self.root / "synthetic-provider.conf"
        self.config_path.write_text(
            "API_KEY=synthetic-file-key\n"
            "API_BASE_URL=https://api.deepseek.com\n"
            "API_MODEL=deepseek-flash\n", encoding="utf-8")

        def read_synthetic_config(path, *, interpolate):
            # The loader's .env lookup is intercepted before any file is opened.
            self.assertEqual(Path(path), self.root / ".env")
            self.assertFalse(interpolate)
            return dotenv_values(self.config_path, interpolate=interpolate)

        patcher = mock.patch("dotenv.dotenv_values", side_effect=read_synthetic_config)
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_synthetic_dotenv_accepts_deepseek_without_modifying_environment(self):
        with mock.patch.dict(os.environ, {}, clear=True):
            before = dict(os.environ)
            config = validation.load_live_config(self.root)
            self.assertEqual(dict(os.environ), before)
        self.assertEqual(config.api_key, "synthetic-file-key")
        self.assertEqual(config.base_url, "https://api.deepseek.com")
        self.assertEqual(config.model, "deepseek-flash")
        self.assertNotIn(config.api_key, repr(config))
        self.assertNotIn(config.base_url, repr(config))

    def test_explicit_environment_overrides_synthetic_dotenv(self):
        values = {"API_KEY": "synthetic-override-key",
                  "API_BASE_URL": "https://example.invalid/v1",
                  "API_MODEL": "gemini-historical-test"}
        with mock.patch.dict(os.environ, values, clear=True):
            config = validation.load_live_config(self.root)
        self.assertEqual((config.api_key, config.base_url, config.model),
                         tuple(values.values()))

    def test_http_and_incomplete_configuration_still_fail_closed(self):
        for values in ({"API_BASE_URL": "http://api.deepseek.com"},
                       {"API_KEY": "   "}, {"API_MODEL": "   "}):
            with self.subTest(values=values), mock.patch.dict(os.environ, values, clear=True):
                with self.assertRaises(validation.SafeApiError):
                    validation.load_live_config(self.root)


class DailySDKCompatibilityTests(unittest.TestCase):
    def setUp(self):
        self.requests = []

    def client(self, payload, *, streaming=False):
        def respond(request):
            self.requests.append(request)
            if streaming:
                return sdk_http.Response(200, content=payload,
                                         headers={"content-type": "text/event-stream"})
            return sdk_http.Response(200, json=payload)

        http_client = sdk_http.Client(transport=sdk_http.MockTransport(respond))
        client = OpenAI(api_key="synthetic-only", base_url="https://api.deepseek.com",
                        max_retries=0, http_client=http_client)
        self.addCleanup(client.close)
        return client

    @staticmethod
    def completion(content, reasoning_content="synthetic reasoning", finish_reason="stop"):
        return {"id": "synthetic-completion", "object": "chat.completion", "created": 0,
                "model": "deepseek-flash", "choices": [{"index": 0,
                    "message": {"role": "assistant", "content": content,
                                "reasoning_content": reasoning_content},
                    "finish_reason": finish_reason}]}

    def test_sdk_joins_official_endpoint_and_serializes_thinking_fields(self):
        client = self.client(self.completion('{"ok":true}'))
        response = client.chat.completions.create(
            model="deepseek-flash", messages=[{"role": "user", "content": "Synthetic JSON"}],
            stream=False, max_tokens=512, response_format={"type": "json_object"},
            reasoning_effort="low", extra_body={"thinking": {"type": "enabled"}})
        self.assertEqual(len(self.requests), 1)
        request = self.requests[0]
        self.assertEqual(str(request.url), "https://api.deepseek.com/chat/completions")
        self.assertEqual(request.method, "POST")
        body = json.loads(request.content)
        self.assertEqual(body["thinking"], {"type": "enabled"})
        self.assertEqual(body["reasoning_effort"], "low")
        self.assertEqual(body["response_format"], {"type": "json_object"})
        self.assertEqual(body["max_tokens"], 512)
        self.assertFalse(body["stream"])
        self.assertEqual(response.choices[0].message.content, '{"ok":true}')
        self.assertEqual(response.choices[0].message.reasoning_content, "synthetic reasoning")

    def test_extractor_reads_final_content_and_keeps_mechanical_rejection(self):
        messages = [{"id": 1, "role": "user", "content": "Synthetic evidence only."}]
        for content, finish_reason, accepted in (("{\"memories\":[]}", "stop", True),
                                                  ("", "stop", False),
                                                  ("not JSON", "stop", False),
                                                  ("{\"memories\":[]}", "length", False)):
            with self.subTest(content=content, finish_reason=finish_reason):
                client = self.client(self.completion(content, '{"memories":[]}', finish_reason))
                extractor = GeminiMemoryExtractor(client, "deepseek-flash")
                before = len(self.requests)
                if accepted:
                    self.assertEqual(extractor.extract(messages, []), [])
                else:
                    with self.assertRaises(ExtractionError):
                        extractor.extract(messages, [])
                self.assertEqual(len(self.requests), before + 1)

    def test_chat_stream_persists_only_final_content_in_temporary_database(self):
        chunks = [
            {"index": 0, "delta": {"reasoning_content": "synthetic reasoning only"},
             "finish_reason": None},
            {"index": 0, "delta": {"content": "Synthetic final reply."}, "finish_reason": None},
            {"index": 0, "delta": {}, "finish_reason": "stop"},
        ]
        events = ["data: " + json.dumps({"id": "synthetic-stream", "object": "chat.completion.chunk",
                                       "created": 0, "model": "deepseek-flash", "choices": [choice]})
                  + "\n\n" for choice in chunks]
        client = self.client(("".join(events) + "data: [DONE]\n\n").encode(), streaming=True)
        with tempfile.TemporaryDirectory(prefix="deepseek-chat-test-") as directory:
            with chat.ConversationStore(Path(directory) / "synthetic.db") as store:
                conversation = store.create_conversation()
                result = chat.send_turn(client, "deepseek-flash", store, conversation,
                                        "Synthetic user input.")
                self.assertEqual(result, "Synthetic final reply.")
                saved = store.load_messages(conversation)
                self.assertEqual(saved[-1]["content"], "Synthetic final reply.")
                self.assertNotIn("reasoning", json.dumps(saved))
        self.assertEqual(len(self.requests), 1)


if __name__ == "__main__":
    unittest.main()
