"""core.handle_message: the shared gates, on an adapter that has only the basics."""
from __future__ import annotations

from datetime import datetime, timezone
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from bananabot.pipeline import core
from bananabot.settings import flags
from bananabot.interfaces.adapter import Limits
from bananabot.platform.discord.adapter import DiscordAdapter
from bananabot.platform.discord.convert import to_message
from bananabot.interfaces.messages import Conversation, Message, User

ME = User("fake:1", "bot", True)
DM = Conversation("fake:dm", "dm")
GROUP = Conversation("fake:grp", "group")


class FakeAdapter:
    """No Reactions, no Commands: text approvals and `!commands` apply."""

    name = "fake"
    limits = Limits(100, 100)

    def __init__(self) -> None:
        self.sent: list[str] = []

    @property
    def self_user(self) -> User:
        return ME

    async def start(self) -> None: ...
    async def stop(self) -> None: ...

    def is_addressed(self, message: Message) -> bool:
        return message.conversation.kind == "dm" or "@bot" in message.text

    async def send(self, conversation, content, reply_to=None):
        self.sent.append(content.text)
        return SimpleNamespace(id="fake:out", conversation_id=conversation.id)


class CommandedAdapter(FakeAdapter):
    """Serves `ftg` natively and says so; `help` stays a text command."""

    async def register_commands(self, specs) -> set[str]:
        return {"ftg"} & {s.name for s in specs}


def msg(text="hi", *, conv=DM, author="fake:2", bot=False) -> Message:
    return Message(
        id="fake:m", conversation=conv, author=User(author, "u", bot),
        text=text, created_at=datetime.now(timezone.utc),
    )


@pytest.fixture(autouse=True)
def _env(monkeypatch):
    monkeypatch.setattr(core, "check_rate_limit", AsyncMock(return_value=(True, 0)))
    monkeypatch.setattr(
        "bananabot.access.authorization.authorization_manager.handle_text_reply",
        AsyncMock(return_value=False),
    )
    saved = flags.is_bot_replies_enabled()
    flags.set_bot_replies_enabled(False)
    yield
    flags.set_bot_replies_enabled(saved)


async def _run(adapter, message):
    answer = AsyncMock()
    handled = await core.handle_message(adapter, message, answer)
    return handled, answer


async def test_dm_is_answered():
    handled, answer = await _run(FakeAdapter(), msg())
    assert handled
    answer.assert_awaited_once()


async def test_unaddressed_group_message_is_ignored():
    _, answer = await _run(FakeAdapter(), msg(conv=GROUP))
    answer.assert_not_awaited()


async def test_own_message_is_ignored():
    _, answer = await _run(FakeAdapter(), msg(author=ME.id))
    answer.assert_not_awaited()


async def test_bot_ignored_when_bot_replies_off_and_answered_when_on():
    _, answer = await _run(FakeAdapter(), msg(bot=True))
    answer.assert_not_awaited()
    flags.set_bot_replies_enabled(True)
    _, answer = await _run(FakeAdapter(), msg(bot=True))
    answer.assert_awaited_once()


async def test_rate_limited_human_is_told_bot_is_not(monkeypatch):
    monkeypatch.setattr(core, "check_rate_limit", AsyncMock(return_value=(False, 12)))
    adapter = FakeAdapter()
    _, answer = await _run(adapter, msg())
    answer.assert_not_awaited()
    assert len(adapter.sent) == 1 and "12s" in adapter.sent[0]

    flags.set_bot_replies_enabled(True)
    adapter = FakeAdapter()
    await _run(adapter, msg(bot=True))
    assert adapter.sent == []


async def test_pending_text_approval_consumes_the_reply(monkeypatch):
    consume = AsyncMock(return_value=True)
    monkeypatch.setattr("bananabot.access.authorization.authorization_manager.handle_text_reply", consume)
    handled, answer = await _run(FakeAdapter(), msg("yes"))
    assert not handled
    answer.assert_not_awaited()
    consume.assert_awaited_once_with(DM.id, "fake:2", "yes")


async def test_text_commands_run_on_an_adapter_without_commands(monkeypatch):
    cancel = AsyncMock(return_value=True)
    monkeypatch.setattr("bananabot.pipeline.generation.cancel_active_op", cancel)
    adapter = FakeAdapter()
    _, answer = await _run(adapter, msg("!ftg", conv=GROUP))
    answer.assert_not_awaited()
    cancel.assert_awaited_once()
    assert "Forget This Garbage" in adapter.sent[0]

    adapter = FakeAdapter()
    await _run(adapter, msg("!help", conv=GROUP))
    assert "!ftg" in adapter.sent[0] and "!help" in adapter.sent[0]


async def test_unknown_bang_text_is_ordinary_chat():
    _, answer = await _run(FakeAdapter(), msg("!nonsense"))
    answer.assert_awaited_once()


async def test_text_commands_are_inactive_only_for_names_the_platform_serves(monkeypatch):
    from bananabot.commands.spec import registered
    from bananabot.platform import registry

    cancel = AsyncMock(return_value=True)
    monkeypatch.setattr("bananabot.pipeline.generation.cancel_active_op", cancel)
    adapter = CommandedAdapter()
    registry.register(adapter)
    registry.set_native_commands(adapter.name, await adapter.register_commands(registered()))

    await _run(adapter, msg("!ftg", conv=GROUP))
    cancel.assert_not_awaited()
    assert adapter.sent == []

    # `help` was not claimed, so it still works as text on this platform.
    await _run(adapter, msg("!help", conv=GROUP))
    assert "!ftg" in adapter.sent[0] and "!help" in adapter.sent[0]


async def test_commands_adapter_that_has_not_announced_fails_closed():
    """Until the platform says what it serves, no text command runs on it."""
    adapter = CommandedAdapter()
    await _run(adapter, msg("!help", conv=GROUP))
    assert adapter.sent == []


async def test_discord_serves_every_neutral_command_through_its_cogs(monkeypatch):
    from bananabot.commands.spec import registered
    from bananabot.platform import registry

    cancel = AsyncMock(return_value=True)
    monkeypatch.setattr("bananabot.pipeline.generation.cancel_active_op", cancel)
    adapter = DiscordAdapter(SimpleNamespace(user=_me))
    served = await adapter.register_commands(registered())
    assert served == set(adapter.native_commands)
    registry.register(adapter)  # its static `native_commands` is in force at once
    assert registry.native_commands(adapter) >= {"help", "ftg", "info", "tldr", "translate", "reminders", "roast", "summary"}
    await core.handle_message(adapter, msg("!ftg", conv=Conversation("discord:5", "group"), author="discord:7"), AsyncMock())
    cancel.assert_not_awaited()


# ── DiscordAdapter.is_addressed keeps the old rules ──────────────────────────

BOT = 1000
_me = SimpleNamespace(id=BOT, display_name="bot", bot=True)


def _raw(*, content="hello", guild=object(), mentions=(), voice=False, reply_to=None):
    attachments = [SimpleNamespace(
        id=3, filename="v.ogg", is_voice_message=lambda: True, duration=1.0,
        content_type="audio/ogg", size=1, url="",
    )] if voice else []
    reference = (
        SimpleNamespace(resolved=SimpleNamespace(author=SimpleNamespace(id=reply_to)), message_id=2)
        if reply_to else None
    )
    return SimpleNamespace(
        id=1, author=SimpleNamespace(id=7, display_name="u", name="u", bot=False),
        channel=SimpleNamespace(id=5, guild=guild, name="c"), content=content,
        clean_content=content, mentions=list(mentions), attachments=attachments,
        reference=reference, created_at=None, edited_at=None, embeds=[], poll=None,
    )


def _addressed(raw) -> bool:
    return DiscordAdapter(SimpleNamespace(user=_me)).is_addressed(to_message(raw, bot_id=BOT))


def test_discord_addressing_rules():
    assert _addressed(_raw(guild=None))
    assert _addressed(_raw(content=f"<@{BOT}> hi"))
    assert _addressed(_raw(content=f"<@!{BOT}> hi"))
    assert _addressed(_raw(mentions=[_me]))
    assert _addressed(_raw(voice=True, reply_to=BOT))
    assert not _addressed(_raw(voice=True, reply_to=8))
    assert not _addressed(_raw(reply_to=BOT))  # plain reply, no ping
    assert not _addressed(_raw())
