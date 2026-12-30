"""
test_code_tag_interception.py — Tests for LiveView streaming interception of <CODE> tags.
"""
from __future__ import annotations

import pytest

from bananabot.platform.discord.reply import DiscordReplySink
from bananabot.pipeline.live_view import LiveView


class _FakeMessage:
    def __init__(self, content: str, files=None) -> None:
        self.content = content
        self.files = list(files or [])

    async def edit(self, content: str | None = None, **kwargs) -> None:
        if content is not None:
            self.content = content
        if "attachments" in kwargs:
            self.files = list(kwargs["attachments"])


class _Channel:
    def __init__(self) -> None:
        self.messages: list[_FakeMessage] = []

    async def send(self, content: str, files=None) -> _FakeMessage:
        msg = _FakeMessage(content, files)
        self.messages.append(msg)
        return msg


def _live(channel: _Channel, threshold: int = 1500) -> LiveView:
    return LiveView(
        sink=DiscordReplySink(send_first=channel.send, send_next=channel.send),
        status_line=lambda: "…",
        squeeze_threshold=threshold,
    )


@pytest.mark.asyncio
async def test_live_view_converts_streaming_code_tag():
    channel = _Channel()
    live = _live(channel)

    reply = ""
    for chunk in [
        "Here is the script:\n",
        "<CODE python>\n",
        "def add(a, b):\n",
        "    return a + b\n",
        "</CODE>\n",
        "Hope that helps!",
    ]:
        reply += chunk
        await live.feed(reply)
    await live.close()

    assert len(channel.messages) == 1
    content = channel.messages[0].content
    assert "```python\ndef add(a, b):\n    return a + b\n```" in content
    assert "<CODE" not in content
    assert "</CODE>" not in content
    assert "Hope that helps!" in content


@pytest.mark.asyncio
async def test_live_view_converts_code_tag_without_lang():
    channel = _Channel()
    live = _live(channel)

    await live.feed("<CODE>\nx = 42\n</CODE>")
    await live.close()

    content = channel.messages[0].content
    assert "```\nx = 42\n```" in content
    assert "<CODE" not in content


@pytest.mark.asyncio
async def test_live_view_squeezes_long_code_in_code_tag():
    channel = _Channel()
    live = _live(channel, threshold=200)

    long_body = "x = 1\n" * 50  # ~300 chars > 200 threshold
    await live.feed(f"<CODE python>\n{long_body}</CODE>")
    await live.finalize()

    # Squeezed: attached as snippet-1.py
    assert len(channel.messages) == 1
    msg = channel.messages[0]
    assert len(msg.files) == 1
    assert msg.files[0].filename == "snippet-1.py"
    assert "<CODE" not in msg.content


@pytest.mark.asyncio
async def test_live_view_closes_unclosed_code_tag():
    channel = _Channel()
    live = _live(channel)

    await live.feed("Before\n<CODE javascript>\nconsole.log(1);")
    await live.close()

    content = channel.messages[0].content
    assert "```javascript\nconsole.log(1);```" in content
    assert "<CODE" not in content


@pytest.mark.asyncio
async def test_live_view_cancellation_idempotent_and_drops_late_updates():
    channel = _Channel()
    live = _live(channel)

    await live.feed("quoicoubeh quoicoubeh tail text")
    assert len(channel.messages) == 1
    assert "…" in channel.messages[0].content  # status line present during streaming

    await live.mark_cancelled()
    cancelled_content = channel.messages[0].content
    assert "🗑️ *Cancelled.*" in cancelled_content
    assert "…" not in cancelled_content  # status line stripped
    assert cancelled_content.count("tail text") == 1

    # Late updates must be ignored
    await live.feed("quoicoubeh quoicoubeh tail text late addition")
    await live.animation()
    await live.mark_cancelled()
    await live.close()

    final_content = channel.messages[0].content
    assert final_content == cancelled_content
    assert final_content.count("tail text") == 1
    assert "late addition" not in final_content
    assert final_content.count("🗑️ *Cancelled.*") == 1
    assert "…" not in final_content

