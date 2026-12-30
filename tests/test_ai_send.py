import os
import sys
import types
import unittest
from unittest.mock import MagicMock, patch

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from telegram import constants as tg_constants
from telegram.error import BadRequest, NetworkError

if "config.auth" not in sys.modules:
    _auth = types.ModuleType("config.auth")
    _auth.token = "test-token"
    _auth.admin_ids = []
    _auth.group_id = 0
    _auth.debug = True
    _auth.claude_key = ""
    _auth.openai_key = ""
    sys.modules["config.auth"] = _auth

import utils
from ai.base import GenAIResponse
import commands.ai as ai_commands


def _make_sent_message(text: str = "ok") -> MagicMock:
    msg = MagicMock()
    msg.message_id = 100
    msg.date = 1700000000
    msg.from_user.id = 1
    msg.from_user.username = "ofisalitabot"
    msg.text = text
    msg.reply_to_message = None
    return msg


def _make_update_and_context(text: str) -> tuple[MagicMock, MagicMock]:
    update = MagicMock()
    update.message.text = text
    update.message.caption = None
    update.message.chat_id = 42
    update.message.message_id = 7
    update.message.reply_to_message = None

    context = MagicMock()
    context.bot = MagicMock()
    return update, context


def _make_ai_response(message: str) -> GenAIResponse:
    return GenAIResponse(
        id="resp_1",
        response={},
        datetime=1700000000,
        message=message,
        model="claude-sonnet-5-5",
        usage={"input": 10, "output": 20},
    )


class TestTrySendAndSplitMessage(unittest.TestCase):
    def test_try_msg_raises_telegram_error_instead_of_unbound_local_error(self):
        bot = MagicMock()
        bot.send_message.side_effect = NetworkError("Connection reset")

        with self.assertRaises(NetworkError):
            utils.try_msg(bot, attempts=2, chat_id=42, text="hola")

        self.assertEqual(bot.send_message.call_count, 2)

    def test_try_msg_does_not_retry_bad_request(self):
        bot = MagicMock()
        bot.send_message.side_effect = BadRequest(
            "Can't parse entities: can't find end of the entity starting at byte offset 4"
        )

        with self.assertRaises(BadRequest):
            utils.try_msg(
                bot, attempts=2, chat_id=42, parse_mode="Markdown", text="I II II I_"
            )

        self.assertEqual(bot.send_message.call_count, 1)

    def test_try_msg_retries_transient_error_and_succeeds(self):
        bot = MagicMock()
        sent = _make_sent_message("hola")
        bot.send_message.side_effect = [NetworkError("idle timeout"), sent]

        with patch.object(utils.data.Messages, "add") as mock_add:
            utils.try_msg(bot, attempts=2, chat_id=42, text="hola")

        self.assertEqual(bot.send_message.call_count, 2)
        mock_add.assert_called_once()

    def test_send_long_message_preserves_all_chars_without_newlines(self):
        bot = MagicMock()
        sent_texts = []

        def fake_send(**kwargs):
            sent_texts.append(kwargs["text"])
            return _make_sent_message(kwargs["text"])

        bot.send_message.side_effect = fake_send
        payload = "a" * (tg_constants.MAX_MESSAGE_LENGTH + 50)

        with patch.object(utils.data.Messages, "add"):
            utils.send_long_message(bot, chat_id=42, text=payload)

        self.assertEqual(len(sent_texts), 2)
        self.assertTrue(all(len(c) <= tg_constants.MAX_MESSAGE_LENGTH for c in sent_texts))
        self.assertEqual("".join(sent_texts), payload)


class TestAICommandReplyResilience(unittest.TestCase):
    def _run_ai_command(self, handler, command_text: str, ai_reply: str, send_side_effect):
        update, context = _make_update_and_context(command_text)
        context.bot.send_message.side_effect = send_side_effect
        fake_client = MagicMock()
        fake_client.generate.return_value = _make_ai_response(ai_reply)

        with patch.object(ai_commands, "ai_client", return_value=fake_client), patch.object(
            utils.data.Messages, "add"
        ):
            handler(update, context)

        return context.bot.send_message.call_args_list

    def test_reply_ai_falls_back_to_plain_text_on_markdown_parse_error(self):
        reply_text = "This meme is Loss: I II II I_"

        def send_side_effect(**kwargs):
            if kwargs.get("parse_mode") == "Markdown":
                raise BadRequest(
                    "Can't parse entities: can't find end of the entity starting at byte offset 27"
                )
            return _make_sent_message(kwargs["text"])

        calls = self._run_ai_command(
            ai_commands.reply_ai,
            "/gpt explain this meme I II II I_",
            reply_text,
            send_side_effect,
        )

        self.assertEqual(len(calls), 2)
        self.assertEqual(calls[0].kwargs.get("parse_mode"), "Markdown")
        self.assertNotIn("parse_mode", calls[1].kwargs)
        self.assertEqual(calls[1].kwargs["text"], reply_text)

    def test_reply_ai_splits_long_response_and_falls_back_per_chunk(self):
        lines = [f"{i}. Thing number {i}" for i in range(1, 500)]
        # Inject an unclosed underscore in the middle so only one chunk fails Markdown parsing.
        lines[250] = "251. broken_markdown_token"
        reply_text = "\n".join(lines)
        self.assertGreater(len(reply_text), tg_constants.MAX_MESSAGE_LENGTH)

        delivered = []

        def send_side_effect(**kwargs):
            text = kwargs["text"]
            if len(text) > tg_constants.MAX_MESSAGE_LENGTH:
                raise BadRequest("Message is too long")
            if kwargs.get("parse_mode") == "Markdown" and "broken_markdown_token" in text:
                raise BadRequest(
                    "Can't parse entities: can't find end of the entity starting at byte offset 4"
                )
            delivered.append((text, kwargs.get("parse_mode")))
            return _make_sent_message(text)

        self._run_ai_command(
            ai_commands.reply_ai,
            "/gpt name 500 things",
            reply_text,
            send_side_effect,
        )

        self.assertGreaterEqual(len(delivered), 2)
        self.assertTrue(
            all(len(text) <= tg_constants.MAX_MESSAGE_LENGTH for text, _ in delivered)
        )
        self.assertEqual("\n".join(text for text, _ in delivered), reply_text)
        # Only the chunk containing the broken markdown fell back to plain text; no chunk duplicated.
        plain_chunks = [text for text, mode in delivered if mode is None]
        markdown_chunks = [text for text, mode in delivered if mode == "Markdown"]
        self.assertEqual(len(plain_chunks), 1)
        self.assertGreaterEqual(len(markdown_chunks), 1)

    def test_reply_fill_and_desigliar_fall_back_on_markdown_parse_error(self):
        for handler, cmd_text, reply_text in [
            (ai_commands.reply_fill, "/gb foo _ bar", "foo bad_markdown bar"),
            (ai_commands.desigliar, "/desigliar abc", "a_b c"),
        ]:
            with self.subTest(handler=handler.__name__):
                def send_side_effect(**kwargs):
                    if kwargs.get("parse_mode") == "Markdown":
                        raise BadRequest(
                            "Can't parse entities: can't find end of the entity starting at byte offset 4"
                        )
                    return _make_sent_message(kwargs["text"])

                calls = self._run_ai_command(handler, cmd_text, reply_text, send_side_effect)
                self.assertEqual(len(calls), 2)
                self.assertNotIn("parse_mode", calls[1].kwargs)
                self.assertEqual(calls[1].kwargs["text"], reply_text)

    def test_reply_ai_propagates_non_parse_bad_request(self):
        def send_side_effect(**kwargs):
            if kwargs.get("parse_mode") == "HTML":
                return _make_sent_message(kwargs["text"])
            raise BadRequest("Chat not found")

        with self.assertRaises(BadRequest):
            self._run_ai_command(
                ai_commands.reply_ai, "/gpt hola", "respuesta", send_side_effect
            )


if __name__ == "__main__":
    unittest.main()
