"""
tests/test_search_tools.py — Unit tests for tools/search_tools.py (search_discord).
"""
from __future__ import annotations

import os
import pytest
from unittest.mock import patch

os.environ.setdefault("DISCORD_TOKEN", "x")
os.environ.setdefault("ADMIN_USER_ID", "1")

from bananabot.tools.discord_context import bind
from bananabot.tools.search_tools import search_discord, search_messages


class FakeAuthor:
    def __init__(self, name: str) -> None:
        self.display_name = name
        self.name = name.lower()


class FakeAttachment:
    def __init__(self, filename: str, content_type: str = "text/plain") -> None:
        self.filename = filename
        self.content_type = content_type


class FakeMessage:
    def __init__(self, id: int, author: str, content: str, attachments: list | None = None, pinned: bool = False) -> None:
        self.id = id
        self.author = FakeAuthor(author)
        self.clean_content = content
        self.attachments = attachments or []
        self.pinned = pinned


class FakeChannel:
    def __init__(self, messages: list[FakeMessage], pinned_messages: list[FakeMessage] | None = None) -> None:
        self.name = "general"
        self.id = 111
        self.messages = messages
        self.pinned_messages = pinned_messages or [m for m in messages if m.pinned]

    def history(self, limit: int = 300, before=None, after=None, oldest_first=None):
        def ok(m):
            return (before is None or m.id < before.id) and (after is None or m.id > after.id)

        async def gen():
            for m in [m for m in reversed(self.messages) if ok(m)][:limit]:
                yield m
        return gen()

    async def pins(self) -> list[FakeMessage]:
        return list(self.pinned_messages)


@pytest.mark.asyncio
async def test_search_discord_query_and_author():
    m1 = FakeMessage(1, "Alice", "Hello BananaBot!")
    m2 = FakeMessage(2, "Bob", "Check out this deploy script")
    m3 = FakeMessage(3, "Alice", "The deploy is complete")
    channel = FakeChannel([m1, m2, m3])

    with bind(bot=None, channel=channel):
        res = await search_discord(query="deploy", author="Alice")

    assert "<MESSAGES" in res
    assert "<M 3 Alice>The deploy is complete</M>" in res
    assert "Bob" not in res


@pytest.mark.asyncio
async def test_search_discord_has_filter():
    m1 = FakeMessage(1, "Alice", "Look at this picture", [FakeAttachment("cat.png", "image/png")])
    m2 = FakeMessage(2, "Bob", "Read this link: https://example.com/docs")
    m3 = FakeMessage(3, "Charlie", "Plain text message")
    channel = FakeChannel([m1, m2, m3])

    with bind(bot=None, channel=channel):
        # Search for images
        res_img = await search_discord(has="image")
        assert "cat.png" in res_img
        assert "https://example.com" not in res_img

        # Search for links
        res_link = await search_discord(has="link")
        assert "https://example.com/docs" in res_link
        assert "cat.png" not in res_link


@pytest.mark.asyncio
async def test_search_discord_pinned_only():
    m1 = FakeMessage(1, "Admin", "Server Rules: Be polite", pinned=True)
    m2 = FakeMessage(2, "User", "Random chat message", pinned=False)
    channel = FakeChannel([m1, m2])

    with bind(bot=None, channel=channel):
        res = await search_discord(pinned_only=True)

    assert "Server Rules: Be polite" in res
    assert "📌" in res
    assert "Random chat message" not in res


@pytest.mark.asyncio
async def test_search_messages_alias():
    assert search_messages is search_discord


@pytest.mark.asyncio
async def test_search_discord_outside_context():
    res = await search_discord(query="test")
    assert "Error: no channel" in res


@pytest.mark.asyncio
async def test_search_matches_all_words_in_any_order():

    channel = FakeChannel([
        FakeMessage(1, "Alice", "The build failed on prod"),
        FakeMessage(2, "Bob", "prod is fine"),
        FakeMessage(3, "Carol", "Build is green"),
    ])
    with bind(bot=None, channel=channel):
        res = await search_discord(query="prod build")
    assert "build failed on prod" in res
    assert "prod is fine" not in res and "Build is green" not in res


@pytest.mark.asyncio
async def test_empty_search_pages_back_with_before():

    channel =FakeChannel([FakeMessage(10**17 + n, "Alice", f"message {n}") for n in range(1, 6)])
    with bind(bot=None, channel=channel):
        res = await search_discord(before=str(10**17 + 3))
    assert "message 1" in res and "message 2" in res
    assert "message 3" not in res and "message 5" not in res


# ── catch_up, roles, attachments found by search ─────────────────────────────

from datetime import datetime, timedelta, timezone  # noqa: E402
from types import SimpleNamespace  # noqa: E402

_T0 = datetime(2026, 12, 1, 9, 0, tzinfo=timezone.utc)


def _msg(id: int, author_id: int, name: str, text: str, attachments=None):
    return SimpleNamespace(
        id=id, author=SimpleNamespace(id=author_id, display_name=name, name=name.lower(), bot=False),
        clean_content=text, content=text, attachments=attachments or [], pinned=False,
        created_at=_T0 + timedelta(minutes=id % 100_000), jump_url=f"https://discord.com/channels/1/111/{id}",
    )


@pytest.mark.asyncio
async def test_catch_up_starts_after_the_requesters_last_message():
    from bananabot.tools.search_tools import catch_up

    messages = [_msg(1, 7, "Me", "see you later")]
    messages += [_msg(n, 8, "Alice", f"news {n}") for n in range(2, 9)]
    messages += [_msg(9, 7, "Me", "what did I miss?")]
    channel = FakeChannel(messages)
    with bind(bot=None, channel=channel, requester_id=7, anchor_message_id=9):
        res = await catch_up()
    assert "<CHANNEL_LOG" in res and "since the requester's last message" in res
    assert "news 2" in res and "news 8" in res
    assert "see you later" not in res and "what did I miss" not in res
    assert res.index("news 2") < res.index("news 8")  # oldest first


@pytest.mark.asyncio
async def test_catch_up_ignores_the_requesters_own_recent_chatter():
    from bananabot.tools.search_tools import catch_up

    messages = [_msg(n, 8, "Alice", f"old {n}") for n in range(1, 4)]
    messages += [_msg(4, 7, "Me", "hey"), _msg(5, 7, "Me", "tldr?")]
    with bind(bot=None, channel=FakeChannel(messages), requester_id=7, anchor_message_id=5):
        res = await catch_up()
    assert "old 1" in res  # "hey" a moment ago doesn't count as when they left


@pytest.mark.asyncio
async def test_catch_up_fits_the_budget_and_says_what_it_left_out():
    from bananabot.tools import search_tools

    messages = [_msg(n, 8, "Alice", f"message {n} " + "x" * 300) for n in range(1, 101)]
    with bind(bot=None, channel=FakeChannel(messages), requester_id=7), \
         patch.object(search_tools, "_catch_up_budget", return_value=3000):
        res = await search_tools.catch_up(count=100)
    assert "didn't fit" in res and "message 100" in res and "message 1 " not in res
    assert len(res) < 4000


@pytest.mark.asyncio
async def test_catch_up_rejects_a_bad_since():
    from bananabot.tools.search_tools import catch_up

    with bind(bot=None, channel=FakeChannel([])):
        assert (await catch_up(since="whenever")).startswith("Error")


@pytest.mark.asyncio
async def test_attachment_found_by_search_opens_beyond_the_channel_scan():
    from bananabot.tools.attachment_lookup import find_attachment

    att = SimpleNamespace(id=123456789012345678, filename="report.pdf", content_type="application/pdf")
    old = _msg(10**17, 8, "Alice", "the report", [att])
    channel = FakeChannel([old])
    empty = FakeChannel([])
    with bind(bot=None, channel=channel):
        await search_discord(query="report")
        found = await find_attachment(empty, str(att.id))  # not in the channel scanned
        assert not isinstance(found, str) and found.attachment is att
        by_name = await find_attachment(empty, "report.pdf")
        assert not isinstance(by_name, str) and by_name.attachment is att
    with bind(bot=None, channel=channel):
        # A new request starts with nothing seen.
        assert isinstance(await find_attachment(empty, str(att.id)), str)


@pytest.mark.asyncio
async def test_find_role_lists_who_has_it():
    from bananabot.tools.search_tools import find_role

    member = SimpleNamespace(id=5, display_name="Alice", bot=False)
    bot = SimpleNamespace(id=6, display_name="SomeBot", bot=True)
    mods = SimpleNamespace(id=111111111111111111, name="Moderators", members=[member, bot], is_default=lambda: False)
    other = SimpleNamespace(id=222222222222222222, name="Moderators-in-training", members=[], is_default=lambda: False)
    guild = SimpleNamespace(roles=[mods, other], get_role=lambda rid: None, name="Test")
    channel = FakeChannel([])
    channel.guild = guild
    with bind(bot=None, channel=channel):
        res = await find_role("moderators")
    assert "Members: Alice (<@5>)" in res and "SomeBot" not in res


@pytest.mark.asyncio
async def test_search_or_matches_either_side():
    channel = FakeChannel([
        FakeMessage(1, "Alice", "the build failed"),
        FakeMessage(2, "Bob", "deploy is stuck"),
        FakeMessage(3, "Carol", "lunch?"),
    ])
    with bind(bot=None, channel=channel):
        res = await search_discord(query="build failed OR stuck")
    assert "build failed" in res and "deploy is stuck" in res and "lunch" not in res
