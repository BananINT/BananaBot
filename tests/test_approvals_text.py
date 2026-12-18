"""
test_approvals_text.py — the text-reply approval fallback for adapters that
cannot react, and the check that Discord still gets reactions.
"""
from __future__ import annotations

import asyncio
import os
from unittest.mock import AsyncMock, MagicMock

import pytest

os.environ.setdefault("DISCORD_TOKEN", "mock_token")
os.environ.setdefault("ADMIN_USER_ID", "99999")

from bananabot.authorization import AuthorizableAction, AuthorizationManager
from bananabot.platform.adapter import Content
from bananabot.platform.model import Conversation, MessageRef

CONV = "matrix:!room"


class FakeAdapter:
    """Send-only adapter: no Reactions, Interactive or Editable."""

    name = "matrix"

    def __init__(self) -> None:
        self.sent: list[Content] = []

    async def send(self, conversation, content, reply_to=None) -> MessageRef:
        self.sent.append(content)
        return MessageRef(id=f"matrix:m{len(self.sent)}", conversation_id=conversation.id)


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
    await manager.handle_text_reply(CONV, "matrix:alice", "no")
    assert await task is False


@pytest.mark.asyncio
@pytest.mark.parametrize("text,expected", [("yes", True), (" Y ", True), ("No", False), ("n", False)])
async def test_requester_answer(text: str, expected: bool) -> None:
    manager, adapter = AuthorizationManager(), FakeAdapter()
    task = await _start(manager, adapter)
    assert await manager.handle_text_reply(CONV, "matrix:alice", text) is True
    assert await task is expected
    assert manager.get_pending_message_ids() == set()
    assert len(adapter.sent) == 2  # prompt + outcome follow-up (no Editable)


@pytest.mark.asyncio
async def test_other_user_ignored_and_not_consumed() -> None:
    manager, adapter = AuthorizationManager(), FakeAdapter()
    task = await _start(manager, adapter, timeout=0.2)
    assert await manager.handle_text_reply(CONV, "matrix:mallory", "yes") is False
    assert await task is False  # timed out, never granted


@pytest.mark.asyncio
async def test_admin_can_grant(monkeypatch) -> None:
    from bananabot import permissions

    monkeypatch.setattr(permissions.config, "admin_user_id", 99999, raising=False)
    manager, adapter = AuthorizationManager(), FakeAdapter()
    task = await _start(manager, adapter)
    assert await manager.handle_text_reply(CONV, "discord:99999", "yes") is True
    assert await task is True


@pytest.mark.asyncio
async def test_non_answer_text_not_consumed_and_other_conversation_ignored() -> None:
    manager, adapter = AuthorizationManager(), FakeAdapter()
    task = await _start(manager, adapter)
    assert await manager.handle_text_reply(CONV, "matrix:alice", "maybe later") is False
    assert await manager.handle_text_reply("matrix:other", "matrix:alice", "yes") is False
    await manager.cancel_pending_authorizations(CONV)
    assert await task is False


@pytest.mark.asyncio
async def test_timeout_denies_and_cleans_up() -> None:
    manager, adapter = AuthorizationManager(), FakeAdapter()
    task = await _start(manager, adapter, timeout=0.05)
    assert await task is False
    assert manager.get_pending_message_ids() == set()
    assert "Timed Out" in adapter.sent[-1].text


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
    task = asyncio.create_task(manager.authorize_action(bot=bot, action=action, timeout=5))
    for _ in range(50):
        await asyncio.sleep(0)
        if 4242 in manager.get_pending_message_ids():
            break
    await manager.cancel_pending_authorizations(888)
    assert await task is False
    msg.delete.assert_awaited()


@pytest.mark.asyncio
async def test_discord_path_still_uses_reactions() -> None:
    manager = AuthorizationManager()
    bot, channel, msg = MagicMock(), AsyncMock(), AsyncMock()
    msg.id = 777
    channel.send.return_value = msg
    bot.get_channel.return_value = channel
    action = AuthorizableAction(
        category="sandbox_network", target="example.com", description="d",
        requester_id=1, requester_name="A", channel_id=5,
    )
    task = asyncio.create_task(manager.authorize_action(bot=bot, action=action, timeout=5))
    for _ in range(50):
        await asyncio.sleep(0)
        if manager.has_pending_request(777):
            break
    assert [c.args[0] for c in msg.add_reaction.await_args_list] == ["✅", "❌"]
    assert "React with" in channel.send.await_args.args[0]
    await manager.handle_reaction(bot, channel, 777, 1, "✅")
    assert await task is True
