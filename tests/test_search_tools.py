"""
tests/test_search_tools.py — Unit tests for tools/search_tools.py (search_discord).
"""
from __future__ import annotations

import os
from unittest.mock import AsyncMock, MagicMock
import pytest
import discord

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

    def history(self, limit: int = 300):
        async def gen():
            for m in reversed(self.messages[-limit:]):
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
