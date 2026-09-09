from __future__ import annotations

import re
from datetime import datetime, timezone

import pytest

from bananabot.context import clean_bot_message
from bananabot.helpers import (
    FOOTER_DELIMITER,
    ensure_closed_markdown,
    get_message_footer,
    resolve_discord_mentions,
    unescape_ansi_blocks,
)
from bananabot.tools.search_tools import find_channel, find_member, find_role
from bananabot.tools.time_tools import get_current_time, get_timestamp


class FakeMember:
    def __init__(self, user_id: int, name: str, display_name: str | None = None) -> None:
        self.id = user_id
        self.name = name
        self.display_name = display_name or name


class FakeRole:
    def __init__(self, role_id: int, name: str) -> None:
        self.id = role_id
        self.name = name

    def is_default(self) -> bool:
        return self.name == "@everyone"


class FakeChannel:
    def __init__(self, channel_id: int, name: str) -> None:
        self.id = channel_id
        self.name = name


class FakeGuild:
    def __init__(self) -> None:
        self.name = "TestServer"
        self.members = [
            FakeMember(1001, "alice", "Alice Wonder"),
            FakeMember(1002, "bob", "Bob the Builder"),
        ]
        self.channels = [
            FakeChannel(2001, "general"),
            FakeChannel(2002, "announcements"),
        ]
        self.roles = [
            FakeRole(3001, "@everyone"),
            FakeRole(3002, "Admin"),
            FakeRole(3003, "Developer"),
        ]

    def get_channel(self, channel_id: int):
        for c in self.channels:
            if c.id == channel_id:
                return c
        return None

    def get_role(self, role_id: int):
        for r in self.roles:
            if r.id == role_id:
                return r
        return None

    def get_member(self, member_id: int):
        for m in self.members:
            if m.id == member_id:
                return m
        return None


# ── 1. resolve_discord_mentions ───────────────────────────────────────────────

def test_resolve_mentions_users():
    guild = FakeGuild()
    text = "Hello <@Alice Wonder> and <@bob>, please meet <@unknown_person> and <@9999>!"
    resolved = resolve_discord_mentions(text, guild)
    assert "<@1001>" in resolved
    assert "<@1002>" in resolved
    assert "<@unknown_person>" in resolved
    assert "<@9999>" in resolved


def test_resolve_mentions_channels_and_roles():
    guild = FakeGuild()
    text = "Check <#general> or ask <@&Admin> or <#9999> or <@&8888>."
    resolved = resolve_discord_mentions(text, guild)
    assert "<#2001>" in resolved
    assert "<@&3002>" in resolved
    assert "<#9999>" in resolved
    assert "<@&8888>" in resolved


def test_resolve_mentions_no_guild():
    text = "Hello <@Alice> in <#general>"
    assert resolve_discord_mentions(text, None) == text


# ── 2. unescape_ansi_blocks ───────────────────────────────────────────────────

def test_unescape_ansi_blocks():
    raw = "```ansi\n\\u001b[31mRed\\u001b[0m and \\033[32mGreen\\e[0m\n```"
    unescaped = unescape_ansi_blocks(raw)
    assert "\x1b[31mRed\x1b[0m" in unescaped
    assert "\x1b[32mGreen\x1b[0m" in unescaped


def test_unescape_ansi_outside_block():
    raw = "Here is text \\u001b[31m outside ```python\nprint('\\u001b')\n```"
    assert unescape_ansi_blocks(raw) == raw


# ── 3. ensure_closed_markdown ─────────────────────────────────────────────────

def test_ensure_closed_markdown_spoilers_and_underlines():
    assert ensure_closed_markdown("||secret") == "||secret||"
    assert ensure_closed_markdown("||secret||") == "||secret||"
    assert ensure_closed_markdown("__under") == "__under__"
    assert ensure_closed_markdown("~~strike") == "~~strike~~"
    assert ensure_closed_markdown("```python\nprint(1)") == "```python\nprint(1)\n```"
    assert ensure_closed_markdown("**bold") == "**bold**"
    assert ensure_closed_markdown("*italic") == "*italic*"


# ── 4. FOOTER_DELIMITER & Subtext Preservation ────────────────────────────────

def test_clean_bot_message_preserves_subtext():
    # Model generates subtext with footnotes
    reply = (
        "Here is the main response.\n"
        "-# Note: This is an important footnote\n"
        "And here is following discussion after footnote."
    )
    cleaned = clean_bot_message(reply)
    assert "-# Note: This is an important footnote" in cleaned
    assert "And here is following discussion after footnote." in cleaned


def test_clean_bot_message_strips_harness_footer():
    footer = get_message_footer("gpt-4o", tokens=120)
    assert FOOTER_DELIMITER in footer
    reply = f"Here is the answer.\n-# Subtext footnote{footer}"
    cleaned = clean_bot_message(reply)
    assert "-# Subtext footnote" in cleaned
    assert "gpt-4o" not in cleaned
    assert "120 tok" not in cleaned


# ── 5. time_tools ─────────────────────────────────────────────────────────────

def test_get_current_time():
    res = get_current_time("UTC")
    assert "unix:" in res
    assert "<t:" in res


def test_get_timestamp_now_and_relative():
    ts_now = get_timestamp("now", style="R")
    assert ts_now.startswith("<t:")
    assert ts_now.endswith(":R>")

    ts_rel = get_timestamp("in 2 hours", style="f")
    assert ts_rel.startswith("<t:")
    assert ts_rel.endswith(":f>")

    # Check unix timestamp inside
    match = re.search(r"<t:(\d+):f>", ts_rel)
    assert match is not None
    future_unix = int(match.group(1))
    now_unix = int(datetime.now(timezone.utc).timestamp())
    assert future_unix >= now_unix + 7100


def test_get_timestamp_raw_unix():
    assert get_timestamp("1700000000", style="d") == "<t:1700000000:d>"


# ── 6. search_tools (find_channel, find_role, find_member) ────────────────────

@pytest.mark.asyncio
async def test_find_channel():
    from bananabot.tools.discord_context import bind
    guild = FakeGuild()
    channel = FakeChannel(2001, "general")
    channel.guild = guild
    with bind(None, channel):
        res = await find_channel("general")
        assert "<#2001>" in res
        res_by_id = await find_channel("2002")
        assert "<#2002>" in res_by_id


@pytest.mark.asyncio
async def test_find_role():
    from bananabot.tools.discord_context import bind
    guild = FakeGuild()
    channel = FakeChannel(2001, "general")
    channel.guild = guild
    with bind(None, channel):
        res = await find_role("Admin")
        assert "<@&3002>" in res
        res_by_id = await find_role("3003")
        assert "<@&3003>" in res_by_id


@pytest.mark.asyncio
async def test_find_member():
    from bananabot.tools.discord_context import bind
    guild = FakeGuild()
    async def mock_query(query, limit):
        return [m for m in guild.members if m.name.startswith(query.lower()) or m.display_name.lower().startswith(query.lower())]
    guild.query_members = mock_query
    channel = FakeChannel(2001, "general")
    channel.guild = guild
    with bind(None, channel):
        res = await find_member("Alice")
        assert "<@1001>" in res
        res_by_id = await find_member("1002")
        assert "<@1002>" in res_by_id
