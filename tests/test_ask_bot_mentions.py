"""Other bots can @mention BananaBot and get an answer — when the admin allows it."""
from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from bananabot import bot_chat_state
from bananabot import answer
from bananabot.cogs import ask

BOT_ID = 1000


def _cog() -> ask.AskCog:
    me = SimpleNamespace(id=BOT_ID, display_name="BananaBot")
    return ask.AskCog(SimpleNamespace(user=me))


def _message(*, author_id: int, is_bot: bool, mentions_us: bool = True) -> SimpleNamespace:
    me = SimpleNamespace(id=BOT_ID)
    return SimpleNamespace(
        author=SimpleNamespace(id=author_id, bot=is_bot, display_name=f"user{author_id}"),
        guild=object(),
        channel=SimpleNamespace(id=5),
        mentions=[me] if mentions_us else [],
        content=f"<@{BOT_ID}> hello" if mentions_us else "hello",
        attachments=[],
        reference=None,
        reply=AsyncMock(),
    )


@pytest.fixture
def answered(monkeypatch):
    """Stub everything past the gate; the returned mock records each answer."""
    run = AsyncMock()
    monkeypatch.setattr(answer, "run_managed_request", run)
    monkeypatch.setattr(ask, "check_rate_limit", AsyncMock(return_value=(True, 0)))
    monkeypatch.setattr(answer, "message_body", lambda m, *_: m.text)
    monkeypatch.setattr(answer, "attachment_blobs", AsyncMock(return_value=[]))
    monkeypatch.setattr(answer, "auto_recall_note", AsyncMock(return_value=""))
    monkeypatch.setattr(answer, "build_conversation", AsyncMock(return_value=[]))
    monkeypatch.setattr(answer, "get_all_tools", lambda **_: [])
    monkeypatch.setattr(
        answer, "resolve_persona", lambda **_: SimpleNamespace(system_prompt="", id="default")
    )
    monkeypatch.setattr(answer, "system_block", lambda prompt, *_: prompt)
    saved = bot_chat_state.is_bot_replies_enabled()
    yield run
    bot_chat_state.set_bot_replies_enabled(saved)


async def test_another_bot_mentioning_us_gets_an_answer(answered):
    bot_chat_state.set_bot_replies_enabled(True)
    await _cog().on_message(_message(author_id=2000, is_bot=True))
    answered.assert_awaited_once()


async def test_bots_are_ignored_when_the_switch_is_off(answered):
    bot_chat_state.set_bot_replies_enabled(False)
    await _cog().on_message(_message(author_id=2000, is_bot=True))
    answered.assert_not_awaited()


async def test_people_are_answered_with_the_switch_off(answered):
    bot_chat_state.set_bot_replies_enabled(False)
    await _cog().on_message(_message(author_id=3000, is_bot=False))
    answered.assert_awaited_once()


async def test_a_bot_that_does_not_mention_us_is_not_answered(answered):
    bot_chat_state.set_bot_replies_enabled(True)
    await _cog().on_message(_message(author_id=2000, is_bot=True, mentions_us=False))
    answered.assert_not_awaited()


async def test_never_answers_its_own_messages(answered):
    bot_chat_state.set_bot_replies_enabled(True)
    await _cog().on_message(_message(author_id=BOT_ID, is_bot=True))
    answered.assert_not_awaited()


async def test_a_rate_limited_bot_gets_no_notice(answered, monkeypatch):
    """The notice would ping it back and keep two bots talking in a loop."""
    bot_chat_state.set_bot_replies_enabled(True)
    monkeypatch.setattr(ask, "check_rate_limit", AsyncMock(return_value=(False, 30)))
    msg = _message(author_id=2000, is_bot=True)
    await _cog().on_message(msg)
    msg.reply.assert_not_awaited()
    answered.assert_not_awaited()
