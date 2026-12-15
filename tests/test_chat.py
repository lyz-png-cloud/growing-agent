"""Chat tests use fake API streams and temporary databases; no API is called."""

import copy
from contextlib import closing
import importlib
import os
from pathlib import Path
import sqlite3
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

import chat


def chunk(content=None, finish_reason=None, index=0):
    """Build only the fields our OpenAI-compatible streaming code reads."""
    choice = SimpleNamespace(
        index=index,
        delta=SimpleNamespace(content=content),
        finish_reason=finish_reason,
    )
    return SimpleNamespace(choices=[choice])


class FakeStream:
    def __init__(self, chunks, iteration_error=None, close_error=None):
        self.chunks = chunks
        self.iteration_error = iteration_error
        self.close_error = close_error
        self.close_calls = 0

    def __iter__(self):
        yield from self.chunks
        if self.iteration_error is not None:
            raise self.iteration_error

    def close(self):
        self.close_calls += 1
        if self.close_error is not None:
            raise self.close_error


class FakeClient:
    def __init__(self, *results):
        self.results = list(results)
        self.requests = []
        self.chat = SimpleNamespace(completions=self)

    def create(self, **kwargs):
        self.requests.append(copy.deepcopy(kwargs))
        result = self.results.pop(0)
        if isinstance(result, BaseException):
            raise result
        return result


def successful_stream(text="Saved reply"):
    return FakeStream([chunk(text), chunk(finish_reason="stop")])


class SendTurnTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp_dir.cleanup)
        self.store = chat.ConversationStore(Path(self.temp_dir.name) / "agent.db")
        self.addCleanup(self.store.close)
        self.conversation_id = self.store.get_or_create_latest_conversation()

    def messages(self):
        return self.store.load_messages(self.conversation_id)

    def send(self, client, text="Hello", **kwargs):
        return chat.send_turn(
            client, "fake-model", self.store, self.conversation_id, text, **kwargs
        )

    def test_success_streams_text_and_saves_both_messages(self):
        stream = FakeStream([
            SimpleNamespace(choices=[]),
            chunk("Hello, "),
            chunk(None),
            chunk(42),
            chunk("world!"),
            chunk(finish_reason="stop"),
        ])
        client = FakeClient(stream)
        displayed = []
        original_save = self.store.save_turn

        def save_after_close(*args, **kwargs):
            self.assertEqual(stream.close_calls, 1)
            return original_save(*args, **kwargs)

        with mock.patch.object(self.store, "save_turn", side_effect=save_after_close):
            reply = self.send(client, on_text=displayed.append)

        self.assertEqual(reply, "Hello, world!")
        self.assertEqual(displayed, ["Hello, ", "world!"])
        self.assertEqual(self.messages(), [
            {"role": "user", "content": "Hello"},
            {"role": "assistant", "content": "Hello, world!"},
        ])
        self.assertEqual(client.requests[0], {
            "model": "fake-model",
            "messages": [{"role": "user", "content": "Hello"}],
            "stream": True,
        })

    def test_only_primary_choice_is_saved_or_displayed(self):
        ignored_choices = SimpleNamespace(choices=[
            chunk("wrong", index=1).choices[0],
            chunk("also wrong", index=0).choices[0],
        ])
        stream = FakeStream([
            ignored_choices,
            chunk("Right"),
            chunk(finish_reason="stop"),
        ])
        displayed = []
        self.assertEqual(self.send(FakeClient(stream), on_text=displayed.append), "Right")
        self.assertEqual(displayed, ["Right"])
        self.assertEqual(self.messages()[-1]["content"], "Right")

    def test_initial_request_failure_does_not_save(self):
        client = FakeClient(RuntimeError("synthetic request failure"))
        with self.assertRaisesRegex(RuntimeError, "synthetic request failure"):
            self.send(client)
        self.assertEqual(self.messages(), [])

    def test_iteration_failure_after_text_does_not_save_and_closes(self):
        stream = FakeStream(
            [chunk("Partial")], iteration_error=RuntimeError("stream disconnected")
        )
        displayed = []
        with self.assertRaisesRegex(RuntimeError, "stream disconnected"):
            self.send(FakeClient(stream), on_text=displayed.append)
        self.assertEqual(displayed, ["Partial"])
        self.assertEqual(self.messages(), [])
        self.assertEqual(stream.close_calls, 1)

    def test_iteration_failure_even_after_stop_does_not_save(self):
        stream = FakeStream(
            [chunk("Reply"), chunk(finish_reason="stop")],
            iteration_error=RuntimeError("late stream failure"),
        )
        with self.assertRaisesRegex(RuntimeError, "late stream failure"):
            self.send(FakeClient(stream))
        self.assertEqual(self.messages(), [])
        self.assertEqual(stream.close_calls, 1)

    def test_silent_stream_end_without_stop_does_not_save(self):
        stream = FakeStream([chunk("Incomplete")])
        with self.assertRaises(chat.IncompleteReplyError):
            self.send(FakeClient(stream))
        self.assertEqual(self.messages(), [])
        self.assertEqual(stream.close_calls, 1)

    def test_unsuccessful_finish_reasons_do_not_save(self):
        for finish_reason in ("length", "content_filter"):
            with self.subTest(finish_reason=finish_reason):
                stream = FakeStream([chunk("Partial"), chunk(finish_reason=finish_reason)])
                with self.assertRaises(chat.IncompleteReplyError):
                    self.send(FakeClient(stream))
                self.assertEqual(self.messages(), [])
                self.assertEqual(stream.close_calls, 1)

    def test_empty_reply_does_not_save(self):
        stream = FakeStream([chunk(None), chunk(""), chunk(finish_reason="stop")])
        with self.assertRaises(chat.IncompleteReplyError):
            self.send(FakeClient(stream))
        self.assertEqual(self.messages(), [])
        self.assertEqual(stream.close_calls, 1)

    def test_close_failure_does_not_save(self):
        stream = FakeStream(
            [chunk("Complete"), chunk(finish_reason="stop")],
            close_error=RuntimeError("close failed"),
        )
        with self.assertRaisesRegex(RuntimeError, "close failed"):
            self.send(FakeClient(stream))
        self.assertEqual(self.messages(), [])
        self.assertEqual(stream.close_calls, 1)

    def test_keyboard_interrupt_does_not_save_and_closes(self):
        stream = FakeStream([chunk("Partial")], iteration_error=KeyboardInterrupt())
        with self.assertRaises(KeyboardInterrupt):
            self.send(FakeClient(stream))
        self.assertEqual(self.messages(), [])
        self.assertEqual(stream.close_calls, 1)

    def test_output_callback_failure_does_not_save_and_closes(self):
        stream = successful_stream()
        output = mock.Mock(side_effect=RuntimeError("output failed"))
        with self.assertRaisesRegex(RuntimeError, "output failed"):
            self.send(FakeClient(stream), on_text=output)
        self.assertEqual(self.messages(), [])
        self.assertEqual(stream.close_calls, 1)

    def test_default_context_limit_preserves_full_database_history(self):
        for number in range(20):
            self.store.save_turn(self.conversation_id, f"user-{number}", f"reply-{number}")
        client = FakeClient(successful_stream())
        self.send(client, "New question")
        sent_messages = client.requests[0]["messages"]
        self.assertEqual(len(sent_messages), 29)
        self.assertEqual(sent_messages[0], {"role": "user", "content": "user-6"})
        self.assertEqual(sent_messages[-2], {"role": "assistant", "content": "reply-19"})
        self.assertEqual(sent_messages[-1], {"role": "user", "content": "New question"})
        self.assertEqual(len(self.messages()), 42)
        self.assertEqual(self.messages()[0]["content"], "user-0")

    def test_custom_context_limits_include_current_input(self):
        for number in range(3):
            self.store.save_turn(self.conversation_id, f"user-{number}", f"reply-{number}")
        expected_lengths = {1: 1, 3: 3, 4: 3, 5: 5}
        for limit, expected_length in expected_lengths.items():
            with self.subTest(limit=limit):
                client = FakeClient(successful_stream())
                self.send(client, f"question-{limit}", max_context_messages=limit)
                sent = client.requests[0]["messages"]
                self.assertEqual(len(sent), expected_length)
                self.assertLessEqual(len(sent), limit)
                self.assertEqual(sent[0]["role"], "user")
                self.assertEqual(sent[-1]["content"], f"question-{limit}")

    def test_failed_input_is_absent_from_next_request(self):
        self.store.save_turn(self.conversation_id, "Earlier", "Earlier reply")
        failed_stream = FakeStream([chunk("Partial")])
        client = FakeClient(failed_stream, successful_stream("Second reply"))
        with self.assertRaises(chat.IncompleteReplyError):
            self.send(client, "Failed input")
        self.send(client, "Retry input")
        self.assertEqual(client.requests[1]["messages"], [
            {"role": "user", "content": "Earlier"},
            {"role": "assistant", "content": "Earlier reply"},
            {"role": "user", "content": "Retry input"},
        ])
        self.assertEqual(len(self.messages()), 4)


class ConfigurationTests(unittest.TestCase):
    def test_context_limit_defaults_to_thirty(self):
        with mock.patch.dict(os.environ, {}, clear=True):
            self.assertEqual(chat.get_context_limit(), 30)

    def test_context_limit_accepts_positive_integer(self):
        for value in ("1", "7", " 12 "):
            with self.subTest(value=value), mock.patch.dict(
                os.environ, {"MAX_CONTEXT_MESSAGES": value}, clear=True
            ):
                self.assertEqual(chat.get_context_limit(), int(value))

    def test_context_limit_rejects_invalid_values(self):
        for value in ("", "0", "-1", "3.5", "many"):
            with self.subTest(value=value), mock.patch.dict(
                os.environ, {"MAX_CONTEXT_MESSAGES": value}, clear=True
            ):
                with self.assertRaises(ValueError):
                    chat.get_context_limit()

    def test_import_does_not_load_env_initialize_api_or_prompt(self):
        with mock.patch("dotenv.load_dotenv") as load_env, mock.patch(
            "openai.OpenAI"
        ) as api, mock.patch("builtins.input") as prompt, mock.patch.dict(
            os.environ, {}, clear=True
        ):
            importlib.reload(chat)
        load_env.assert_not_called()
        api.assert_not_called()
        prompt.assert_not_called()


class MainTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp_dir.cleanup)
        self.db_path = Path(self.temp_dir.name) / "agent.db"

    def run_main(self, client, inputs, **extra_env):
        environment = {
            "API_KEY": "synthetic-test-key",
            "API_BASE_URL": "https://example.invalid/v1",
            "API_MODEL": "fake-model",
        }
        environment.update(extra_env)
        with mock.patch.object(chat, "DEFAULT_DB_PATH", self.db_path), mock.patch.object(
            chat, "load_dotenv"
        ), mock.patch.object(chat, "OpenAI", return_value=client), mock.patch.dict(
            os.environ, environment, clear=True
        ), mock.patch("builtins.input", side_effect=inputs), mock.patch("builtins.print") as printed:
            chat.main()
        return printed.call_args_list

    def test_startup_restores_latest_conversation_and_continues_it(self):
        with chat.ConversationStore(self.db_path) as store:
            old_id = store.create_conversation()
            store.save_turn(old_id, "Old conversation", "Old answer")
            latest_id = store.create_conversation()
            store.save_turn(latest_id, "Latest question", "Latest answer")
        client = FakeClient(successful_stream("Continued answer"))
        self.run_main(client, ["Continue", "/exit"])
        self.assertEqual(client.requests[0]["messages"], [
            {"role": "user", "content": "Latest question"},
            {"role": "assistant", "content": "Latest answer"},
            {"role": "user", "content": "Continue"},
        ])
        with chat.ConversationStore(self.db_path) as store:
            self.assertEqual(store.get_or_create_latest_conversation(), latest_id)
            self.assertEqual(len(store.load_messages(latest_id)), 4)
            self.assertEqual(len(store.load_messages(old_id)), 2)

    def test_reset_and_new_create_conversations_without_deleting_history(self):
        client = FakeClient(
            successful_stream("First answer"),
            successful_stream("Second answer"),
            successful_stream("Third answer"),
        )
        self.run_main(client, ["First", "/reset", "Second", "/new", "Third", "/exit"])
        self.assertEqual([request["messages"] for request in client.requests], [
            [{"role": "user", "content": "First"}],
            [{"role": "user", "content": "Second"}],
            [{"role": "user", "content": "Third"}],
        ])
        with closing(sqlite3.connect(self.db_path)) as connection:
            self.assertEqual(connection.execute("SELECT COUNT(*) FROM conversations").fetchone()[0], 3)
            self.assertEqual(connection.execute("SELECT COUNT(*) FROM messages").fetchone()[0], 6)
        with chat.ConversationStore(self.db_path) as store:
            latest_id = store.get_or_create_latest_conversation()
            self.assertEqual(store.load_messages(latest_id), [
                {"role": "user", "content": "Third"},
                {"role": "assistant", "content": "Third answer"},
            ])

    def test_request_failure_keeps_cli_usable_and_retry_context_clean(self):
        client = FakeClient(RuntimeError("synthetic failure"), successful_stream("Retry answer"))
        self.run_main(client, ["Failed input", "Retry", "/exit"])
        self.assertEqual(client.requests[1]["messages"], [{"role": "user", "content": "Retry"}])
        with chat.ConversationStore(self.db_path) as store:
            latest_id = store.get_or_create_latest_conversation()
            self.assertEqual(store.load_messages(latest_id), [
                {"role": "user", "content": "Retry"},
                {"role": "assistant", "content": "Retry answer"},
            ])

    def test_main_applies_configured_context_limit(self):
        with chat.ConversationStore(self.db_path) as store:
            conversation_id = store.get_or_create_latest_conversation()
            store.save_turn(conversation_id, "Earlier", "Earlier reply")
        client = FakeClient(successful_stream())
        self.run_main(client, ["Current", "/exit"], MAX_CONTEXT_MESSAGES="1")
        self.assertEqual(client.requests[0]["messages"], [{"role": "user", "content": "Current"}])

    def test_request_error_message_does_not_echo_api_key(self):
        client = FakeClient(RuntimeError("API failure involving synthetic-test-key"))
        printed = self.run_main(client, ["Hello", "/exit"])
        output = "\n".join(" ".join(str(arg) for arg in call.args) for call in printed)
        self.assertIn("RuntimeError", output)
        self.assertNotIn("synthetic-test-key", output)


if __name__ == "__main__":
    unittest.main()
