"""
tests/test_poll_tools.py — Unit tests for tools/poll_tools.py (create_poll).
"""
from __future__ import annotations

import datetime
import os
from unittest.mock import AsyncMock, MagicMock
import pytest
import discord

os.environ.setdefault("DISCORD_TOKEN", "x")
os.environ.setdefault("ADMIN_USER_ID", "1")

from bananabot.tools.discord_context import bind
from bananabot.tools.poll_tools import (
    _parse_answer_emoji,
    _snap_duration,
    create_poll,
)


def test_snap_duration():
    # Any whole hour count Discord accepts passes through: "a 2-day poll" is
    # 48h, not the nearest client preset (which used to tie-break to 24).
    assert _snap_duration(48) == 48
    assert _snap_duration(2) == 2
    assert _snap_duration(1.6) == 2
    assert _snap_duration(0) == 1
    assert _snap_duration(1000) == 768
    assert _snap_duration("oops") == 24


def test_parse_answer_emoji():
    text, emoji = _parse_answer_emoji("🍕 Pizza slice")
    assert text == "Pizza slice"
    assert emoji == "🍕"

    text, emoji = _parse_answer_emoji("Plain text option")
    assert text == "Plain text option"
    assert emoji is None

    text, emoji = _parse_answer_emoji("🍌 Banana")
    assert text == "Banana"
    assert emoji == "🍌"


@pytest.mark.asyncio
async def test_create_poll_success():
    channel = MagicMock(spec=discord.TextChannel)
    channel.id = 123456
    sent_msg = MagicMock(spec=discord.Message)
    sent_msg.id = 789101
    channel.send = AsyncMock(return_value=sent_msg)

    with bind(bot=None, channel=channel):
        res = await create_poll(
            question="What's for lunch?",
            answers=["🍕 Pizza", "🍣 Sushi", "🍔 Burger"],
            duration_hours=24,
            allow_multiselect=True,
        )

    assert "Poll created successfully" in res
    assert "What's for lunch?" in res
    channel.send.assert_called_once()
    _, kwargs = channel.send.call_args
    poll = kwargs.get("poll")
    assert isinstance(poll, discord.Poll)
    assert (getattr(poll.question, "text", None) or str(poll.question)) == "What's for lunch?"
    assert poll.duration == datetime.timedelta(hours=24)
    assert poll.multiple is True
    assert len(poll.answers) == 3


@pytest.mark.asyncio
async def test_create_poll_validation():
    channel = MagicMock(spec=discord.TextChannel)

    with bind(bot=None, channel=channel):
        # Empty question
        res1 = await create_poll(question="", answers=["A", "B"])
        assert "Error: Poll question cannot be empty" in res1

        # Too few choices
        res2 = await create_poll(question="Valid?", answers=["Only one"])
        assert "Error: A poll requires at least 2 distinct answer choices" in res2

        # Invalid answers type
        res3 = await create_poll(question="Valid?", answers="not a list")  # type: ignore[arg-type]
        assert "Error: Answers must be a list" in res3


@pytest.mark.asyncio
async def test_create_poll_outside_context():
    # Outside bind context -> channel is None
    res = await create_poll(question="Any?", answers=["A", "B"])
    assert "Error: No active Discord channel" in res


@pytest.mark.asyncio
async def test_create_poll_forbidden():
    channel = MagicMock(spec=discord.TextChannel)
    channel.send = AsyncMock(side_effect=discord.Forbidden(MagicMock(), "Missing Permissions"))

    with bind(bot=None, channel=channel):
        res = await create_poll(question="Test?", answers=["Yes", "No"])

    assert "permission to send polls" in res
