"""
tests/test_openai_streaming.py — Unit tests for OpenAIEngine stream processing and thought isolation.
"""
from __future__ import annotations

import os
import json
from typing import Any
from unittest.mock import AsyncMock, patch

import pytest

os.environ.setdefault("DISCORD_TOKEN", "test-token")
os.environ.setdefault("ADMIN_USER_ID", "123456789")

from bananabot.engines import GenerationRequest, StreamAccumulator
from bananabot.engines.openai_engine import OpenAIEngine, _Payload


class _FakeFunction:
    def __init__(self, name: str, arguments: str) -> None:
        self.name = name
        self.arguments = arguments


class _FakeToolCall:
    def __init__(self, id: str, name: str, arguments: str, index: int = 0) -> None:
        self.id = id
        self.index = index
        self.function = _FakeFunction(name, arguments)


class _FakeDelta:
    def __init__(
        self,
        content: str | None = None,
        tool_calls: list[_FakeToolCall] | None = None,
        reasoning_content: str | None = None,
    ) -> None:
        self.content = content
        self.tool_calls = tool_calls
        self.reasoning_content = reasoning_content


class _FakeChoice:
    def __init__(self, delta: _FakeDelta, finish_reason: str | None = None) -> None:
        self.delta = delta
        self.finish_reason = finish_reason


class _FakeChunk:
    def __init__(self, choices: list[_FakeChoice] | None = None, usage: Any | None = None) -> None:
        self.choices = choices or []
        self.usage = usage


class _FakeAsyncStream:
    def __init__(self, chunks: list[_FakeChunk]) -> None:
        self._chunks = list(chunks)

    def __aiter__(self):
        return self

    async def __anext__(self):
        if not self._chunks:
            raise StopAsyncIteration
        return self._chunks.pop(0)


def dummy_tool(url: str) -> str:
    """A dummy tool for testing."""
    return "ok"


async def test_streamed_tool_names_and_arguments_are_replayed_in_next_request():
    """The wire payload preserves arguments; UI placeholders are not sent."""
    engine = OpenAIEngine()
    request = GenerationRequest(
        client=None, system_prompt="System", messages=[], username="tester",
        model_id="test-model", tools=[dummy_tool],
    )
    payload = _Payload(request)
    chunks = [
        _FakeChunk([_FakeChoice(_FakeDelta(tool_calls=[
            _FakeToolCall("first", "dummy_tool", '{"url":"https://example.', index=0),
            _FakeToolCall("second", "dummy_tool", '{"url":"https://other.test/é"}', index=1),
        ]))]),
        _FakeChunk([_FakeChoice(_FakeDelta(tool_calls=[
            _FakeToolCall("first", "", 'test/a"}', index=0),
        ]))]),
    ]
    with patch.object(engine, "_open_stream", AsyncMock(return_value=_FakeAsyncStream(chunks))):
        calls = await engine._run_round(StreamAccumulator("test-model", None), payload, 1)
    for call in calls:
        payload.add_tool_result(call["id"], "result")
    wire = payload.build("test-model")
    assistant = next(m for m in wire["messages"] if m["role"] == "assistant")
    replayed = assistant["tool_calls"]
    assert [c["id"] for c in replayed] == ["first", "second"]
    assert [c["function"]["name"] for c in replayed] == ["dummy_tool", "dummy_tool"]
    assert [json.loads(c["function"]["arguments"]) for c in replayed] == [
        {"url": "https://example.test/a"}, {"url": "https://other.test/é"},
    ]
    assert [m["tool_call_id"] for m in wire["messages"] if m["role"] == "tool"] == ["first", "second"]


@pytest.mark.asyncio
async def test_tool_round_isolates_pre_tool_monologue():
    """When a model outputs text before calling a tool, that text is captured
    in the thinking artifacts pool and formatted into a callout if show_artifacts=True,
    or omitted from acc.reply if show_artifacts=False."""
    engine = OpenAIEngine()
    request = GenerationRequest(
        client=None,
        system_prompt="System",
        messages=[],
        username="tester",
        model_id="test-model",
        tools=[dummy_tool],
    )
    payload = _Payload(request)

    chunks = [
        _FakeChunk([_FakeChoice(_FakeDelta(content="The dog.ceo API returns JSON... let me fetch another way."))]),
        _FakeChunk([_FakeChoice(_FakeDelta(tool_calls=[_FakeToolCall("call_1", "dummy_tool", '{"url": "test"}')]))]),
        _FakeChunk([_FakeChoice(_FakeDelta(), finish_reason="tool_calls")]),
    ]

    # Case 1: show_artifacts = False (omitted from regular reply)
    acc_hidden = StreamAccumulator("test-model", None, show_artifacts=False)
    with patch.object(engine, "_open_stream", new_callable=AsyncMock, return_value=_FakeAsyncStream(chunks)):
        calls = await engine._run_round(acc_hidden, payload, round_index=1)

    assert len(calls) == 1
    assert calls[0]["name"] == "dummy_tool"
    assert acc_hidden.reply == ""
    assert "The dog.ceo API returns JSON" in acc_hidden.artifacts[0]
    assert acc_hidden.tool_events[0] == {
        "type": "artifact",
        "content": "The dog.ceo API returns JSON... let me fetch another way.",
    }

    # Case 2: show_artifacts = True (rendered as callout in regular reply)
    acc_visible = StreamAccumulator("test-model", None, show_artifacts=True)
    with patch.object(engine, "_open_stream", new_callable=AsyncMock, return_value=_FakeAsyncStream(chunks)):
        calls2 = await engine._run_round(acc_visible, payload, round_index=1)

    assert len(calls2) == 1
    assert acc_visible.reply == "The dog.ceo API returns JSON... let me fetch another way.\n\n"
    assert "The dog.ceo API returns JSON" in acc_visible.artifacts[0]
    assert acc_visible.tool_events[0] == {
        "type": "artifact",
        "content": "The dog.ceo API returns JSON... let me fetch another way.",
    }


@pytest.mark.asyncio
async def test_final_answer_round_streams_to_reply():
    """When a model does not call any tools, its text deltas must stream into acc.reply."""
    engine = OpenAIEngine()
    request = GenerationRequest(
        client=None,
        system_prompt="System",
        messages=[],
        username="tester",
        model_id="test-model",
        tools=[dummy_tool],
    )
    payload = _Payload(request)
    acc = StreamAccumulator("test-model", None)

    chunks = [
        _FakeChunk([_FakeChoice(_FakeDelta(content="Here is the picture of the dog!"))]),
        _FakeChunk([_FakeChoice(_FakeDelta(content=" Enjoy!"))]),
        _FakeChunk([_FakeChoice(_FakeDelta(), finish_reason="stop")]),
    ]

    with patch.object(engine, "_open_stream", new_callable=AsyncMock, return_value=_FakeAsyncStream(chunks)):
        calls = await engine._run_round(acc, payload, round_index=2)

    assert calls == []
    assert acc.reply == "Here is the picture of the dog! Enjoy!"
    assert acc.reasoning == ""


@pytest.mark.asyncio
async def test_no_tools_offered_streams_directly_to_reply():
    """When no tools are offered in the request, text deltas stream directly to acc.reply with 0 delay."""
    engine = OpenAIEngine()
    request = GenerationRequest(
        client=None,
        system_prompt="System",
        messages=[],
        username="tester",
        model_id="test-model",
        tools=[],
    )
    payload = _Payload(request)
    acc = StreamAccumulator("test-model", None)

    chunks = [
        _FakeChunk([_FakeChoice(_FakeDelta(content="Direct reply."))]),
        _FakeChunk([_FakeChoice(_FakeDelta(), finish_reason="stop")]),
    ]

    with patch.object(engine, "_open_stream", new_callable=AsyncMock, return_value=_FakeAsyncStream(chunks)):
        calls = await engine._run_round(acc, payload, round_index=1)

    assert calls == []
    assert acc.reply == "Direct reply."


def test_payload_add_image_message_uses_clean_tool_attachment_tag():
    """Verify that reloaded images are spliced into OpenAI payloads with <TOOL_ATTACHMENT/> instead of chat monologue."""
    import base64
    import io
    from PIL import Image
    from bananabot.tools.history_tools import ReloadedImage

    buf = io.BytesIO()
    Image.new("RGB", (64, 48), (200, 30, 30)).save(buf, format="PNG")
    png_b64 = base64.b64encode(buf.getvalue()).decode("ascii")

    request = GenerationRequest(
        client=None,
        system_prompt="System",
        messages=[],
        username="tester",
        model_id="test-model",
        tools=[],
    )
    payload = _Payload(request)
    images = [ReloadedImage(name="chart.png", data=png_b64)]
    payload.add_image_message(images)

    assert len(payload.messages) == 2
    msg = payload.messages[-1]
    assert msg["role"] == "user"
    assert len(msg["content"]) == 2
    label, image = msg["content"]
    assert label["type"] == "text"
    assert label["text"].startswith('<TOOL_ATTACHMENT name="chart.png">')
    assert "not a new message from the user" in label["text"]
    assert "[Attachment data:" not in label["text"]
    assert image["type"] == "image_url"
    assert image["image_url"]["url"].startswith("data:image/")

