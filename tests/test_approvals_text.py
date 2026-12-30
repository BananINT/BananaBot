"""
test_approvals_text.py — the text-reply approval fallback for adapters that
cannot react, and the check that Discord still gets reactions.
"""
from __future__ import annotations

import asyncio
from unittest.mock import AsyncMock, MagicMock

import pytest


from bananabot.interfaces.authorization import AuthorizableAction
from bananabot.access.authorization import AuthorizationManager
from bananabot.interfaces.adapter import Content
from bananabot.platform.discord.adapter import discord_adapter_for
from bananabot.interfaces.messages import Conversation, MessageRef

CONV = "matrix:!room"


class FakeAdapter:
    """Send-only adapter: no Editable."""

    name = "matrix"

    def __init__(self) -> None:
        self.sent: list[Content] = []

    async def send(self, conversation, content, reply_to=None) -> MessageRef:
        self.sent.append(content)
        return MessageRef(id=f"matrix:m{len(self.sent)}", conversation_id=conversation.id)


@pytest.fixture(autouse=True)
def _boss(link_admin):
    link_admin("matrix:boss")


def _action(**kw) -> AuthorizableAction:
    base = dict(
        category="sandbox_network",
        target="example.com",
        description="Outbound connection",
        requester_id=0,
        requester_name="Alice",
        channel_id=0,
        conversation_id=CONV,
        requester_key="matrix:alice",
    )
    base.update(kw)
    return AuthorizableAction(**base)


async def _start(manager, adapter, timeout=5.0, **kw):
    task = asyncio.create_task(
        manager.authorize_action(action=_action(**kw), adapter=adapter, timeout=timeout)
    )
    for _ in range(50):
        await asyncio.sleep(0)
        if manager.get_pending_message_ids():
            break
    return task


@pytest.mark.asyncio
async def test_prompt_is_sent_with_yes_no_line() -> None:
    manager, adapter = AuthorizationManager(), FakeAdapter()
    task = await _start(manager, adapter)
    assert "`yes`" in adapter.sent[0].text and "`no`" in adapter.sent[0].text
    assert "example.com" in adapter.sent[0].text
    await manager.handle_text_reply(CONV, "matrix:boss", "no")
    assert await task is False


@pytest.mark.asyncio
@pytest.mark.parametrize("text,expected", [("yes", True), (" Y ", True), ("No", False), ("n", False)])
async def test_admin_answer(text: str, expected: bool) -> None:
    manager, adapter = AuthorizationManager(), FakeAdapter()
    task = await _start(manager, adapter)
    assert await manager.handle_text_reply(CONV, "matrix:boss", text) is True
    assert await task is expected
    assert manager.get_pending_message_ids() == set()
    assert len(adapter.sent) == 2  # prompt + outcome follow-up (no Editable)


@pytest.mark.asyncio
async def test_other_user_ignored_and_not_consumed() -> None:
    manager, adapter = AuthorizationManager(), FakeAdapter()
    task = await _start(manager, adapter, timeout=0.2)
    assert await manager.handle_text_reply(CONV, "matrix:mallory", "yes") is False
    assert await manager.handle_text_reply(CONV, "matrix:alice", "yes") is False  # nor whoever asked
    assert await task is False  # timed out, never granted


@pytest.mark.asyncio
async def test_the_dashboard_can_answer() -> None:
    manager, adapter = AuthorizationManager(), FakeAdapter()
    task = await _start(manager, adapter)
    [waiting] = manager.pending()
    assert not await manager.answer_from_dashboard("matrix:nope", True)
    assert await manager.answer_from_dashboard(str(waiting.message_id), True)
    assert await task is True
    assert not await manager.answer_from_dashboard(str(waiting.message_id), False)


@pytest.mark.asyncio
async def test_admin_can_grant(link_admin) -> None:
    link_admin("discord:99999")
    manager, adapter = AuthorizationManager(), FakeAdapter()
    task = await _start(manager, adapter)
    assert await manager.handle_text_reply(CONV, "discord:99999", "yes") is True
    assert await task is True


@pytest.mark.asyncio
async def test_non_answer_text_not_consumed_and_other_conversation_ignored() -> None:
    manager, adapter = AuthorizationManager(), FakeAdapter()
    task = await _start(manager, adapter)
    assert await manager.handle_text_reply(CONV, "matrix:boss", "maybe later") is False
    assert await manager.handle_text_reply("matrix:other", "matrix:boss", "yes") is False
    await manager.cancel_pending_authorizations(CONV)
    assert await task is False


@pytest.mark.asyncio
async def test_timeout_denies_and_cleans_up() -> None:
    manager, adapter = AuthorizationManager(), FakeAdapter()
    task = await _start(manager, adapter, timeout=0.05)
    assert await task is False
    assert manager.get_pending_message_ids() == set()
    assert "Not approved in time" in adapter.sent[-1].text


@pytest.mark.asyncio
async def test_cancel_by_namespaced_conversation_id() -> None:
    manager, adapter = AuthorizationManager(), FakeAdapter()
    task = await _start(manager, adapter)
    await manager.cancel_pending_authorizations(CONV)
    assert await task is False
    assert manager.get_pending_message_ids() == set()


@pytest.mark.asyncio
async def test_native_int_cancel_still_matches_discord_action() -> None:
    manager = AuthorizationManager()
    bot, channel, msg = MagicMock(), AsyncMock(), AsyncMock()
    msg.id = 4242
    channel.send.return_value = msg
    bot.get_channel.return_value = channel
    action = AuthorizableAction(
        category="sandbox_network", target="example.com", description="d",
        requester_id=1, requester_name="A", channel_id=888,
    )
    task = asyncio.create_task(manager.authorize_action(adapter=discord_adapter_for(bot), action=action, timeout=5))
    for _ in range(50):
        await asyncio.sleep(0)
        if 4242 in manager.get_pending_message_ids():
            break
    await manager.cancel_pending_authorizations(888)
    assert await task is False
    msg.delete.assert_awaited()


@pytest.mark.asyncio
async def test_discord_path_still_uses_reactions(link_admin) -> None:
    link_admin("discord:99")
    manager = AuthorizationManager()
    bot, channel, msg = MagicMock(), AsyncMock(), AsyncMock()
    msg.id = 777
    channel.send.return_value = msg
    bot.get_channel.return_value = channel
    action = AuthorizableAction(
        category="sandbox_network", target="example.com", description="d",
        requester_id=1, requester_name="A", channel_id=5,
    )
    task = asyncio.create_task(manager.authorize_action(adapter=discord_adapter_for(bot), action=action, timeout=5))
    for _ in range(50):
        await asyncio.sleep(0)
        if manager.has_pending_request(777):
            break
    assert [c.args[0] for c in msg.add_reaction.await_args_list] == ["✅", "❌"]
    assert "<@99>: react with" in channel.send.await_args.args[0]  # the admin is pinged
    await manager.handle_reaction(bot, 777, 99, "✅")
    assert await task is True


class ReactingAdapter(FakeAdapter):
    """Can react but is not Discord: its approvals are still text replies."""

    async def add_reaction(self, ref, emoji) -> None: ...


@pytest.mark.asyncio
async def test_non_discord_adapter_with_reactions_gets_its_text_answer(monkeypatch) -> None:
    from datetime import datetime, timezone

    from bananabot.pipeline import core
    from bananabot.access.authorization import authorization_manager
    from bananabot.interfaces.messages import Message, User

    adapter = ReactingAdapter()
    adapter.self_user = User("matrix:bot", "bot", True)
    adapter.is_addressed = lambda m: True
    monkeypatch.setattr(core, "check_rate_limit", AsyncMock(return_value=(True, 0)))
    task = await _start(authorization_manager, adapter)
    assert authorization_manager.get_pending_message_ids()
    answer = AsyncMock()
    reply = Message(
        id="matrix:r", conversation=Conversation(CONV, "group"), author=User("matrix:boss", "Boss"),
        text="yes", created_at=datetime.now(timezone.utc),
    )
    assert await core.handle_message(adapter, reply, answer) is False  # consumed as the answer
    assert await task is True
    answer.assert_not_awaited()
    assert "`yes`" in adapter.sent[0].text


def test_discord_mention_without_a_speaker_is_not_an_empty_ping() -> None:
    from bananabot.platform.discord.approvals import DiscordReactionApprovals

    approvals = DiscordReactionApprovals(MagicMock())
    assert approvals.mention("", "") == "the requester" and "<@>" not in approvals.mention(0, "")
    assert approvals.mention("discord:0", "Bo") == "Bo"
    assert approvals.mention("discord:12") == "<@12>"
