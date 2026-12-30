"""
tests/test_live_view_tool_splitting.py — Tests for message splitting and in-line file attachments.
"""
from __future__ import annotations

from typing import Any
import pytest

from bananabot.platform.discord.reply import DiscordReplySink
from bananabot.pipeline.live_view import LiveView
from bananabot.tools.file_collector import drain_all_pending_files
from bananabot.tools.image_tools import hold_image, start_collecting as start_image_collecting
from bananabot.tools.sandbox_tools import AttachedSandboxFile, _hold_file, start_collecting as start_sandbox_collecting


class _Message:
    def __init__(self, content: str = "", files: list[Any] | None = None) -> None:
        self.content = content
        self.files = list(files or [])

    async def edit(self, **kwargs: Any) -> None:
        if "content" in kwargs:
            self.content = kwargs["content"]
        if "attachments" in kwargs:
            self.files = kwargs["attachments"]


class _Channel:
    def __init__(self) -> None:
        self.messages: list[_Message] = []

    async def send(self, content: str = "", files: list[Any] | None = None) -> _Message:
        msg = _Message(content, files)
        self.messages.append(msg)
        return msg

    def filenames(self, page: int = 0) -> set[str]:
        if page < 0:
            page = len(self.messages) + page
        if 0 <= page < len(self.messages):
            return {f.filename for f in self.messages[page].files}
        return set()


def _live(channel: _Channel) -> LiveView:
    return LiveView(
        sink=DiscordReplySink(send_first=channel.send, send_next=channel.send),
        status_line=lambda: "…",
        squeeze_threshold=1500,
    )


@pytest.mark.asyncio
async def test_tool_file_splits_message_before_subsequent_text():
    channel = _Channel()
    live = _live(channel)

    # Text introducing an image
    await live.feed("Here is the requested diagram:")
    # Tool outputs a file
    live.attach_tool_file("chart.png", b"fake_png_data")
    # Subsequent text that follows the image
    await live.feed("Here is the requested diagram:\n\nNow, moving on to the next topic.")
    await live.finalize()

    assert len(channel.messages) == 2
    assert "Here is the requested diagram:" in channel.messages[0].content
    assert channel.filenames(0) == {"chart.png"}
    assert "Now, moving on to the next topic." in channel.messages[1].content
    assert channel.filenames(1) == set()


@pytest.mark.asyncio
async def test_sigma_session_multiple_tools_split_correctly():
    """Exact reproduction of the user's issue:
    1. Surface plot text + plot
    2. Meme text + meme
    3. Final commentary
    Must split into 3 distinct messages with attachments in their right places.
    """
    channel = _Channel()
    live = _live(channel)

    # Round 1: Surface graph text + render_chart output
    t1 = "Grimace shake surface glazing graph showing L plus ratio evolution of fanum tax skibidi energy across rizz ohio dimension:"
    await live.feed(t1)
    live.attach_tool_file("grimace_shake_surface.png", b"fake_surface_png")

    # Round 2: Meme text + create_meme output
    t2 = t1 + "\n\n🧠 brain rot expansion meme:"
    await live.feed(t2)
    live.attach_tool_file("meme_expanding_brain.png", b"fake_meme_png")

    # Round 3: Commentary text
    t3 = t2 + "\n\npoggers seeing peak fanum tax activity at (x,y) = (5,7). sigma meme explains the journey."
    await live.feed(t3)
    await live.finalize()

    assert len(channel.messages) == 3, f"Expected 3 messages, got {len(channel.messages)}"

    # Message 1
    assert "Grimace shake surface glazing graph" in channel.messages[0].content
    assert "🧠 brain rot" not in channel.messages[0].content
    assert channel.filenames(0) == {"grimace_shake_surface.png"}

    # Message 2
    assert "🧠 brain rot expansion meme:" in channel.messages[1].content
    assert "poggers" not in channel.messages[1].content
    assert channel.filenames(1) == {"meme_expanding_brain.png"}

    # Message 3
    assert "poggers seeing peak fanum tax activity" in channel.messages[2].content
    assert channel.filenames(2) == set()


@pytest.mark.asyncio
async def test_tool_file_at_end_of_reply_creates_no_trailing_empty_message():
    channel = _Channel()
    live = _live(channel)

    await live.feed("Here is your meme:")
    live.attach_tool_file("meme.png", b"fake_meme")
    await live.finalize()

    assert len(channel.messages) == 1
    assert "Here is your meme:" in channel.messages[0].content
    assert channel.filenames(0) == {"meme.png"}


@pytest.mark.asyncio
async def test_tool_file_with_no_preceding_text_uses_subsequent_text_as_caption():
    channel = _Channel()
    live = _live(channel)

    # Tool runs before any text was written
    live.attach_tool_file("chart.png", b"fake_chart")
    # Model generates caption in the next turn
    await live.feed("This chart shows the monthly active users.")
    await live.finalize()

    assert len(channel.messages) == 1
    assert "This chart shows the monthly active users." in channel.messages[0].content
    assert channel.filenames(0) == {"chart.png"}


def test_drain_all_pending_files():
    start_image_collecting()
    start_sandbox_collecting()

    hold_image("plot.png", b"img_data")
    _hold_file(AttachedSandboxFile("code.py", b"code_data", workspace="default", path="/code.py"))

    drained = drain_all_pending_files()
    assert len(drained) == 2
    filenames = {f[0] for f in drained}
    assert filenames == {"plot.png", "code.py"}

    # Ensure subsequent drain is empty
    assert drain_all_pending_files() == []


@pytest.mark.asyncio
async def test_stream_accumulator_record_tool_files_drives_live_view():
    channel = _Channel()
    live = _live(channel)

    async def on_tool_files(files: list[tuple[str, bytes]]) -> None:
        for filename, data in files:
            live.attach_tool_file(filename, data)

    async def on_update(partial: str, model: str, state: str) -> None:
        if state != "animation":
            await live.feed(partial)

    from bananabot.engines.stream import StreamAccumulator

    acc = StreamAccumulator(
        model_id="test-model",
        on_update=on_update,
        on_file_attachments=on_tool_files,
    )

    # Round 1: Pre-tool artifact text
    acc.record_artifact("Here is the chart:")
    # Tool 1 completes and records files
    await acc.record_tool_files([("chart.png", b"chart_bytes")])

    # Round 2: Next text
    acc.add_reply("Now here is the conclusion.")
    await acc.emit(acc.reply, "writing")

    await live.finalize()

    assert len(channel.messages) == 2
    assert "Here is the chart:" in channel.messages[0].content
    assert channel.filenames(0) == {"chart.png"}
    assert "Now here is the conclusion." in channel.messages[1].content
    assert channel.filenames(1) == set()

