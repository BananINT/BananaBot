"""
tests/test_live_view_resilience.py — Tests for Discord 50006 empty message prevention and early breakage recovery.
"""
from __future__ import annotations

from unittest.mock import AsyncMock

import discord
import pytest


from bananabot.platform.discord.reply import DiscordReplySink
from bananabot.pipeline.live_view import LiveView


class MockMessage:
    def __init__(self, content: str = "", files=None) -> None:
        self.content = content
        self.files = list(files or [])
        self.edited_content = []

    async def edit(self, **kwargs) -> None:
        if "content" in kwargs:
            content = kwargs["content"]
            # Enforce Discord rule: content cannot be empty string without embeds/files
            if not content.strip() and not kwargs.get("attachments"):
                raise discord.HTTPException(
                    response=AsyncMock(status=400),
                    message="400 Bad Request (error code: 50006): Cannot send an empty message",
                )
            self.content = content
            self.edited_content.append(content)
        if "attachments" in kwargs:
            self.files = list(kwargs["attachments"])


class MockChannel:
    def __init__(self) -> None:
        self.messages: list[MockMessage] = []

    async def send(self, content: str = "", files=None, **kwargs) -> MockMessage:
        if not content.strip() and not files:
            raise discord.HTTPException(
                response=AsyncMock(status=400),
                message="400 Bad Request (error code: 50006): Cannot send an empty message",
            )
        msg = MockMessage(content, files)
        self.messages.append(msg)
        return msg


@pytest.mark.asyncio
async def test_live_view_empty_reply_does_not_throw_50006():
    """Verify that an empty reply triggers the user-friendly fallback and never sends an empty string."""
    chan = MockChannel()
    live = LiveView(
        sink=DiscordReplySink(send_first=chan.send, send_next=chan.send),
        status_line=lambda: "…",
        squeeze_threshold=1500,
    )

    # Empty feed
    await live.feed("")
    messages = await live.finalize()

    assert len(messages) == 1
    assert "⚠️ The model returned an empty response." in messages[0].content


@pytest.mark.asyncio
async def test_live_view_whitespace_reply_does_not_throw_50006():
    """Verify that a whitespace-only reply triggers fallback and never sends empty message."""
    chan = MockChannel()
    live = LiveView(
        sink=DiscordReplySink(send_first=chan.send, send_next=chan.send),
        status_line=lambda: "…",
        squeeze_threshold=1500,
    )

    await live.feed("   \n\n\t   ")
    messages = await live.finalize()

    assert len(messages) == 1
    assert "⚠️ The model returned an empty response." in messages[0].content


@pytest.mark.asyncio
async def test_live_view_attachment_with_no_text_uses_zero_width_space():
    """Verify that attaching a file to an empty page sets content to zero-width space instead of empty string."""
    chan = MockChannel()
    live = LiveView(
        sink=DiscordReplySink(send_first=chan.send, send_next=chan.send),
        status_line=lambda: "…",
        squeeze_threshold=1500,
    )

    live.attach("test.png", b"fake_png_bytes")
    messages = await live.finalize()

    assert len(messages) == 1
    assert len(messages[0].files) == 1
    # Content must NOT be empty string (Discord 50006), it must be zero-width space
    assert messages[0].content == "\u200b"


@pytest.mark.asyncio
async def test_live_view_deleted_message_recovery():
    """Verify that if a live message is deleted (10008), LiveView creates a new message cleanly."""
    chan = MockChannel()
    live = LiveView(
        sink=DiscordReplySink(send_first=chan.send, send_next=chan.send),
        status_line=lambda: "…",
        squeeze_threshold=1500,
    )

    await live.feed("First token...")
    assert len(chan.messages) == 1
    msg1 = chan.messages[0]

    # Simulate user deleting msg1
    async def deleted_edit(**kwargs):
        raise discord.NotFound(
            response=AsyncMock(status=404),
            message="404 Not Found (error code: 10008): Unknown Message",
        )

    msg1.edit = deleted_edit

    # Next update should recover and create msg2 without crashing
    await live.feed("First token... and more content.")
    assert len(chan.messages) == 2
    assert "and more content" in chan.messages[1].content
