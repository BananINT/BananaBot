"""
tests/test_poll_tools.py — Unit tests for tools/poll_tools.py (create_poll) and
the Discord adapter's poll building.
"""
from __future__ import annotations

import datetime
import os
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import discord
import pytest

os.environ.setdefault("DISCORD_TOKEN", "x")
os.environ.setdefault("ADMIN_USER_ID", "1")

from bananabot.platform.discord.adapter import DiscordAdapter, _parse_answer_emoji
from bananabot.platform.model import Conversation, MessageRef, User
from bananabot.platform.request import RequestContext, bind_request
from bananabot.tools.poll_tools import _snap_duration, create_poll

CONV = Conversation("fake:1", "group")


class FakePollAdapter:
    name = "fake"

    def __init__(self, error: Exception | None = None) -> None:
        self.calls: list[tuple] = []
        self.error = error

    async def create_poll(self, conversation, question, answers, *, duration_hours=24, multiple=False):
        self.calls.append((conversation, question, answers, duration_hours, multiple))
        if self.error:
            raise self.error
        return MessageRef("fake:9", conversation.id)


def _bind(adapter, conversation=CONV):
    return bind_request(
        RequestContext(adapter=adapter, conversation=conversation, requester=User("fake:7", "Bob"))
    )


def test_snap_duration():
    assert _snap_duration(48) == 48
    assert _snap_duration(2) == 2
    assert _snap_duration(1.6) == 2
    assert _snap_duration(0) == 1
    assert _snap_duration(1000) == 768
    assert _snap_duration("oops") == 24


def test_parse_answer_emoji():
    assert _parse_answer_emoji("🍕 Pizza slice") == ("Pizza slice", "🍕")
    assert _parse_answer_emoji("Plain text option") == ("Plain text option", None)
    assert _parse_answer_emoji("🍌 Banana") == ("Banana", "🍌")


@pytest.mark.asyncio
async def test_create_poll_goes_through_the_adapter():
    adapter = FakePollAdapter()
    with _bind(adapter):
        res = await create_poll(
            question="What's for lunch?",
            answers=["🍕 Pizza", " Sushi ", "Burger"],
            duration_hours=30.4,
            allow_multiselect=True,
        )
    assert "Poll created successfully" in res and "What's for lunch?" in res
    assert adapter.calls == [(CONV, "What's for lunch?", ["🍕 Pizza", "Sushi", "Burger"], 30, True)]


@pytest.mark.asyncio
async def test_create_poll_validation():
    adapter = FakePollAdapter()
    with _bind(adapter):
        assert "question cannot be empty" in await create_poll(question="", answers=["A", "B"])
        assert "at least 2" in await create_poll(question="Valid?", answers=["Only one"])
        assert "must be a list" in await create_poll(question="Valid?", answers="nope")  # type: ignore[arg-type]
        await create_poll(question="q" * 400, answers=[str(i) for i in range(15)])
    _, question, answers, _, _ = adapter.calls[0]
    assert len(question) == 300 and question.endswith("...")
    assert len(answers) == 10


@pytest.mark.asyncio
async def test_create_poll_without_adapter_or_capability():
    res = await create_poll(question="Any?", answers=["A", "B"])
    assert "No active conversation" in res and "Discord" not in res
    with _bind(SimpleNamespace(name="bare")):
        res = await create_poll(question="Any?", answers=["A", "B"])
    assert "does not support polls" in res


@pytest.mark.asyncio
async def test_create_poll_reports_permission_and_other_errors():
    with _bind(FakePollAdapter(PermissionError())):
        assert "permission to send polls" in await create_poll(question="T?", answers=["Y", "N"])
    with _bind(FakePollAdapter(RuntimeError("boom"))):
        assert "boom" in await create_poll(question="T?", answers=["Y", "N"])


def _discord_adapter(send):
    channel = MagicMock(spec=discord.TextChannel)
    channel.id = 5
    channel.send = send
    adapter = DiscordAdapter(SimpleNamespace(user=SimpleNamespace(id=1, name="bot")))  # type: ignore[arg-type]
    adapter._channel = AsyncMock(return_value=channel)  # type: ignore[method-assign]
    return adapter


@pytest.mark.asyncio
async def test_discord_adapter_builds_the_poll_with_emoji_answers():
    sent = MagicMock(spec=discord.Message)
    sent.id = 789
    sent.channel = SimpleNamespace(id=5)
    send = AsyncMock(return_value=sent)
    adapter = _discord_adapter(send)
    await adapter.create_poll(
        Conversation("discord:5", "group"), "Lunch?", ["🍕 Pizza", "Plain", "x" * 80],
        duration_hours=24, multiple=True,
    )
    poll = send.call_args.kwargs["poll"]
    assert isinstance(poll, discord.Poll)
    assert poll.duration == datetime.timedelta(hours=24) and poll.multiple is True
    texts = [a.text for a in poll.answers]
    assert texts == ["Pizza", "Plain", "x" * 52 + "..."]
    assert str(poll.answers[0].media.emoji) == "🍕" and poll.answers[1].media.emoji is None


@pytest.mark.asyncio
async def test_discord_adapter_maps_forbidden_to_permission_error():
    send = AsyncMock(side_effect=discord.Forbidden(MagicMock(), "Missing Permissions"))
    adapter = _discord_adapter(send)
    with pytest.raises(PermissionError):
        await adapter.create_poll(Conversation("discord:5", "group"), "Q?", ["A", "B"])
