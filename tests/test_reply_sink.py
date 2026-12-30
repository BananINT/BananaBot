"""
tests/test_reply_sink.py — the reply path through a `ReplySink`.

Covers what the Discord-backed tests can't: a sink that can neither edit nor
thread (buffered delivery, trace fallback), sizes following the sink's limits,
a whole request through `run_managed_request` on a sink that isn't Discord,
and which Discord call each `DiscordReplySink` target type makes.
"""
from __future__ import annotations

from unittest.mock import AsyncMock


import discord
import pytest

from bananabot.platform.discord.reply import DiscordReplySink
from bananabot.pipeline.live_view import LiveView
from bananabot.interfaces.adapter import Content, Limits
from bananabot.interfaces.messages import Conversation, MessageRef, User
from bananabot.interfaces.reply import ReplySink, SentMessage


class PlainSink(ReplySink):
    """No edits, no threads: a platform that can only post new messages."""

    capabilities = frozenset()

    def __init__(self, max_len: int = 2000) -> None:
        self.limits = Limits(max_len, 1_000_000)
        self.conversation = Conversation("fake:1", "group")
        self.requester = User("fake:7", "Bob")
        self.sent: list[Content] = []
        self.traces: list[tuple[str, str]] = []

    async def send_first(self, content: Content) -> SentMessage:
        return await self._record(content)

    async def send_next(self, content: Content) -> SentMessage:
        return await self._record(content)

    async def _record(self, content: Content) -> SentMessage:
        self.sent.append(content)
        return SentMessage(MessageRef(f"fake:{len(self.sent)}", "fake:1"), content)

    async def notice_private(self, text: str) -> None:
        self.private = text


class _Msg:
    def __init__(self, content: str, files) -> None:
        self.content = content
        self.files = list(files or [])

    async def edit(self, content=None, **kwargs) -> None:
        if content is not None:
            self.content = content
        if "attachments" in kwargs:
            self.files = list(kwargs["attachments"])


class EditingChannel:
    def __init__(self) -> None:
        self.messages: list[_Msg] = []

    async def send(self, content: str, files=None) -> _Msg:
        msg = _Msg(content, files)
        self.messages.append(msg)
        return msg


REPLY = (
    "Intro paragraph.\n\n```python\n"
    + "\n".join(f"print({i})  # padding" for i in range(120))
    + "\n```\n\n"
    + "Closing words. " * 20
)


async def _stream(live: LiveView, reply: str, step: int = 37) -> None:
    for end in range(step, len(reply) + step, step):
        await live.feed(reply[:end])


@pytest.mark.asyncio
async def test_buffered_view_sends_each_page_once_after_finalize():
    sink = PlainSink()
    live = LiveView(sink=sink, status_line=lambda: "...", squeeze_threshold=100_000)

    await _stream(live, REPLY)
    assert sink.sent == []  # nothing while streaming — no placeholder either
    await live.animation()
    assert sink.sent == []

    live.attach("notes.txt", b"data")
    messages = await live.finalize(footer="\n-# footer")

    assert len(sink.sent) == len(messages) >= 2
    assert sum(len(c.files) for c in sink.sent) == 1
    assert all(len(c.text) <= sink.hard_limit for c in sink.sent)
    assert sink.sent[-1].text.endswith("-# footer")


@pytest.mark.asyncio
async def test_buffered_output_matches_what_a_streaming_sink_ends_with():
    sink = PlainSink()
    buffered = LiveView(sink=sink, status_line=lambda: "...", squeeze_threshold=100_000)
    channel = EditingChannel()
    streaming = LiveView(
        sink=DiscordReplySink(send_first=channel.send, send_next=channel.send),
        status_line=lambda: "...", squeeze_threshold=100_000,
    )
    for live in (buffered, streaming):
        await _stream(live, REPLY)
        live.attach("notes.txt", b"data")
        await live.finalize(footer="\n-# footer")

    assert [c.text for c in sink.sent] == [m.content for m in channel.messages]
    assert [[f.filename for f in c.files] for c in sink.sent] == [
        [f.filename for f in m.files] for m in channel.messages
    ]


@pytest.mark.asyncio
async def test_buffered_mark_cancelled_delivers_what_was_written():
    sink = PlainSink()
    live = LiveView(sink=sink, status_line=lambda: "...", squeeze_threshold=100_000)
    await live.feed("Half a thought")
    assert live.started and sink.sent == []
    await live.mark_cancelled("CANCELLED")
    assert len(sink.sent) == 1
    assert "Half a thought" in sink.sent[0].text and "CANCELLED" in sink.sent[0].text


@pytest.mark.asyncio
async def test_page_size_follows_the_sinks_limits():
    sink = PlainSink(max_len=500)
    live = LiveView(sink=sink, status_line=lambda: "...", squeeze_threshold=100_000)
    await live.feed("word " * 400)
    await live.finalize()
    assert len(sink.sent) > 3
    assert all(len(c.text) <= 500 for c in sink.sent)
    assert sink.chunk_limit == 400


@pytest.mark.asyncio
async def test_default_trace_is_dropped_without_threads():
    sink = PlainSink()
    first = await sink.send_first(Content("hi"))
    await sink.post_trace(first, "name", "text")  # must not raise or send
    assert len(sink.sent) == 1


@pytest.mark.asyncio
async def test_run_managed_request_on_a_non_discord_sink(monkeypatch):
    from bananabot.pipeline import generation
    from bananabot.pipeline.context import ChatMessage
    from bananabot.interfaces.engine import GenerationResult
    import bananabot.engines

    class _Bot:
        class user:
            display_name = "BananaBot"
        client = None

    async def fake_generate(**kwargs):
        await kwargs["on_update"]("hello there", "m", "writing")
        events = [{"type": "call", "id": "c", "name": "t", "args": {}}, {"type": "result", "id": "c", "content": "ok"}]
        return GenerationResult("hello there", "m", False, 1, 1.0, "", events, "stop")

    monkeypatch.setattr(bananabot.engines.engine, "generate_response", fake_generate)
    monkeypatch.setattr(generation, "resolve_model", AsyncMock(return_value="m"))

    sink = PlainSink()
    await generation.run_managed_request(
        sink=sink, system_prompt="p",
        messages=[ChatMessage(role="user", content="hi")],
        show_tools=True, show_thinking=False, show_artifacts=False,
    )
    text = "\n".join(c.text for c in sink.sent)
    assert "hello there" in text
    # Tools shown, no thread possible: they ride inline instead.
    assert "t" in text and sink.traces == []
    assert len(sink.sent) >= 1


# ── DiscordReplySink picks the right call for each target ────────────────────

class _Chan:
    id = 5
    guild = None

    def __init__(self) -> None:
        self.calls: list[tuple] = []

    async def send(self, content, **kw):
        self.calls.append(("channel.send", content, kw))
        return _Msg(content, kw.get("files"))

    async def typing(self):
        pass


@pytest.mark.asyncio
async def test_discord_sink_channel_target_sends_plain_messages():
    from bananabot.platform.discord.reply import ChannelTarget, DiscordReplySink

    chan = _Chan()
    sink = DiscordReplySink.from_target(None, ChannelTarget(chan, 9, "Ann"))
    await sink.send_first(Content("a"))
    await sink.send_next(Content("b"))
    assert chan.calls == [
        ("channel.send", "a", {"files": None, "suppress_embeds": True}),
        ("channel.send", "b", {"files": None, "suppress_embeds": True}),
    ]
    assert sink.channel_key == 5 and sink.requester_key == 9 and not sink.can_thread


@pytest.mark.asyncio
async def test_discord_sink_message_target_replies_then_sends():
    from bananabot.platform.discord.reply import DiscordReplySink

    chan = _Chan()
    calls = []

    class _Message(discord.Message):
        def __init__(self) -> None:  # bypass discord.py's state requirements
            pass

        id = 3
        channel = chan
        guild = None
        author = type("A", (), {"id": 11, "display_name": "Cy"})()
        mentions: list = []

        async def reply(self, content, **kw):
            calls.append(("reply", content, kw))
            return _Msg(content, None)

    sink = DiscordReplySink.from_target(None, _Message())
    await sink.send_first(Content(""))
    await sink.send_next(Content("next"))
    assert calls == [("reply", "...", {"files": None, "suppress_embeds": True})]
    assert chan.calls == [("channel.send", "next", {"files": None, "suppress_embeds": True})]
    assert sink.requester_key == 11 and sink.anchor_native_id == 3


@pytest.mark.asyncio
async def test_discord_sink_interaction_target_uses_original_response_then_followups():
    from bananabot.platform.discord.reply import DiscordReplySink

    calls = []
    chan = _Chan()

    class _Followup:
        async def send(self, content=None, **kw):
            kw = {"content": content, **kw} if content is not None else kw
            calls.append(("followup", kw))
            return _Msg(kw["content"], kw.get("files"))

    class _Interaction(discord.Interaction):
        def __init__(self) -> None:
            pass

        channel_id = 5
        channel = chan
        guild = None
        user = type("U", (), {"id": 12, "display_name": "Di"})()
        followup = _Followup()

        async def edit_original_response(self, **kw):
            calls.append(("edit_original", kw))

        async def original_response(self):
            calls.append(("original_response",))
            return _Msg("x", None)

    sink = DiscordReplySink.from_target(None, _Interaction())
    await sink.send_first(Content("one"))
    await sink.send_next(Content("two"))
    await sink.notice_private("shh")
    assert calls == [
        ("edit_original", {"content": "one"}),
        ("original_response",),
        ("followup", {"content": "two", "wait": True, "suppress_embeds": True}),
        ("followup", {"content": "shh", "ephemeral": True}),
    ]
    assert sink.channel_key == 5


async def test_many_files_are_spread_over_messages_by_number_and_weight():
    sink = PlainSink()
    view = LiveView(sink=sink, status_line=lambda: "", squeeze_threshold=1500)
    await view.feed("Here they are.")
    sizes = [100_000] * 12 + [600_000, 600_000]  # one message takes 10 files, 1 MB together
    for n, size in enumerate(sizes):
        view.attach_tool_file(f"{n}.png", bytes(size))
    await view.finalize()

    batches = [[len(f.data) for f in content.files] for content in sink.sent if content.files]
    assert [size for batch in batches for size in batch] == sizes
    assert all(len(batch) <= 10 and sum(batch) <= 1_000_000 for batch in batches)
