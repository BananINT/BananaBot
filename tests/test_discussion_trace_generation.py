"""
tests/test_discussion_trace_generation.py — Unit tests for discussion trace formatting,
generation ordering, and Admin Panel button bindings.
"""
from __future__ import annotations

import os
from unittest.mock import AsyncMock

os.environ.setdefault("DISCORD_TOKEN", "test-token")
os.environ.setdefault("ADMIN_USER_ID", "123456789")

import discord
import pytest

from bananabot import discussion_state
from bananabot.helpers import format_thinking_trace
from bananabot.admin_panel import _ToggleButton


def test_format_thinking_trace_generation_order():
    """Verify that format_thinking_trace displays events in exact generation order."""
    events = [
        {"type": "thinking", "content": "I need to check the current system state."},
        {"type": "artifact", "content": "Le moteur d'embedding est HS, je vais scraper bananint.fr."},
        {"type": "call", "id": "call_1", "name": "sandbox_run_bash", "args": {"command": "curl bananint.fr"}},
        {"type": "result", "id": "call_1", "content": "HTTP 200 OK"},
        {"type": "artifact", "content": "Le site répond correctement, analyse en cours."},
    ]

    formatted = format_thinking_trace(events)

    # All items must be present
    assert "💭 I need to check the current system state." in formatted
    assert "💬 **Artifact:**\n> *Le moteur d'embedding est HS, je vais scraper bananint.fr.*" in formatted
    assert "🔧 **sandbox_run_bash**(command=curl bananint.fr)" in formatted
    assert "HTTP 200 OK" in formatted
    assert "💬 **Artifact:**\n> *Le site répond correctement, analyse en cours.*" in formatted

    # Generation order check
    pos_thinking = formatted.find("I need to check")
    pos_artifact1 = formatted.find("Le moteur d'embedding")
    pos_call = formatted.find("sandbox_run_bash")
    pos_result = formatted.find("HTTP 200 OK")
    pos_artifact2 = formatted.find("Le site répond")

    assert 0 <= pos_thinking < pos_artifact1 < pos_call < pos_result < pos_artifact2


def test_admin_panel_toggle_buttons():
    """Verify that _ToggleButton correctly reflects and toggles discussion trace settings."""
    discussion_state.set_show_artifacts_enabled(True)
    discussion_state.set_show_tools_enabled(False)
    discussion_state.set_show_thinking_enabled(False)

    btn_artifacts = _ToggleButton("show_artifacts")
    assert btn_artifacts.label == "Artifacts: On"
    assert btn_artifacts.style == discord.ButtonStyle.success

    btn_tools = _ToggleButton("show_tools")
    assert btn_tools.label == "Tools: Off"
    assert btn_tools.style == discord.ButtonStyle.secondary

    btn_thinking = _ToggleButton("show_thinking")
    assert btn_thinking.label == "Thinking trace: Off"
    assert btn_thinking.style == discord.ButtonStyle.secondary

    btn_gen_thinking = _ToggleButton("thinking")
    assert "Thinking:" in btn_gen_thinking.label


def test_generate_response_signature_parity():
    """Ensure generation.generate_response keeps exact signature parity with InferenceEngine.generate_response."""
    import inspect
    from bananabot import generation
    from bananabot.engines import InferenceEngine

    wrapper_sig = inspect.signature(generation.generate_response)
    engine_sig = inspect.signature(InferenceEngine.generate_response)

    wrapper_params = wrapper_sig.parameters
    engine_params = {k: v for k, v in engine_sig.parameters.items() if k != "self"}

    assert wrapper_params.keys() == engine_params.keys(), (
        f"Parameter mismatch between generation.generate_response and InferenceEngine.generate_response: "
        f"{set(wrapper_params.keys()) ^ set(engine_params.keys())}"
    )
    for name, p_engine in engine_params.items():
        p_wrapper = wrapper_params[name]
        assert p_wrapper.kind == p_engine.kind, f"Param {name} kind mismatch"
        assert p_wrapper.default == p_engine.default, f"Param {name} default mismatch"


@pytest.mark.asyncio
async def test_generate_response_forwards_all_trace_options(monkeypatch):
    """Ensure generation.generate_response forwards show_artifacts, show_tools, show_thinking."""
    from bananabot import generation
    from bananabot.engines import GenerationResult
    import bananabot.engines

    captured = {}

    async def fake_engine_generate_response(**kwargs):
        captured.update(kwargs)
        return GenerationResult("ok", "model", False, 1, 1.0, "", [], "stop")

    monkeypatch.setattr(bananabot.engines.engine, "generate_response", fake_engine_generate_response)

    await generation.generate_response(
        client=None,
        system_prompt="sys",
        messages=[],
        username="user",
        show_artifacts=False,
        show_tools=True,
        show_thinking=True,
    )

    assert captured["show_artifacts"] is False
    assert captured["show_tools"] is True
    assert captured["show_thinking"] is True


@pytest.mark.asyncio
@pytest.mark.parametrize("finish_reason", ["stop", "length", "max_tokens"])
async def test_run_managed_request_calls_generate_response_end_to_end(monkeypatch, finish_reason):
    """Verify run_managed_request flows cleanly into generation.generate_response without TypeError."""
    from bananabot import generation
    import bananabot.engines
    from bananabot.context import ChatMessage
    from bananabot.engines import GenerationResult

    class _FakeMessage:
        def __init__(self, content: str = ""):
            self.content = content
            self.id = 100
            self.reactions = []
        async def edit(self, content=None, **kwargs):
            if content is not None:
                self.content = content
        async def add_reaction(self, emoji):
            self.reactions.append(emoji)

    class _FakeChannel:
        id = 1234
        name = "test-channel"
        guild = None
        def __init__(self):
            self.sent = []
        async def send(self, content: str, **kwargs):
            msg = _FakeMessage(content)
            self.sent.append(msg)
            return msg
        async def typing(self):
            pass

    class _FakeUser:
        display_name = "BananaBot"
        id = 1

    class _FakeBot:
        user = _FakeUser()
        client = None

    captured = {}

    async def fake_engine_generate_response(**kwargs):
        captured.update(kwargs)
        on_update = kwargs.get("on_update")
        if on_update:
            await on_update("hello", "fake-model", "writing")
        return GenerationResult("hello", "fake-model", False, 1, 1.0, "", [], finish_reason)

    monkeypatch.setattr(bananabot.engines.engine, "generate_response", fake_engine_generate_response)
    monkeypatch.setattr(generation, "resolve_model", AsyncMock(return_value="fake-model"))

    channel = _FakeChannel()
    target = generation.ChannelTarget(channel=channel, requester_id=42, requester_name="Bob")

    await generation.run_managed_request(
        bot=_FakeBot(),
        target=target,
        system_prompt="prompt",
        messages=[ChatMessage(role="user", content="hi")],
        show_artifacts=False,
        show_tools=True,
        show_thinking=True,
    )

    assert captured.get("show_artifacts") is False
    assert captured.get("show_tools") is True
    assert captured.get("show_thinking") is True
    assert all(not message.reactions for message in channel.sent)
    assert all("▶" not in message.content for message in channel.sent)
    text = "\n".join(message.content for message in channel.sent)
    assert "hello" in text
    if finish_reason in ("length", "max_tokens"):
        assert "Response reached output token limit" in text


def test_record_artifact_no_special_formatting():
    """Verify thinking artifacts do not use '> 💭 *...*' special formatting when shown."""
    from bananabot.engines import StreamAccumulator

    acc = StreamAccumulator("model", None, show_artifacts=True)
    acc.record_artifact("Thinking about database queries...")

    # Must NOT contain special formatting (> cloud, italics)
    assert "> 💭" not in acc.reply
    assert "*Thinking about" not in acc.reply
    assert acc.reply == "Thinking about database queries...\n\n"

    # Subsequent replies attach properly without formatting corruption
    acc.add_reply("Here is the answer.")
    assert acc.reply == "Thinking about database queries...\n\nHere is the answer."


@pytest.mark.asyncio
async def test_artifact_alone_does_not_trigger_thread(monkeypatch):
    """Verify that an artifact event alone does NOT trigger a thread to be created."""
    from bananabot import generation
    from bananabot.context import ChatMessage
    from bananabot.engines import GenerationResult
    import bananabot.engines

    created_threads = []

    class _FakeThread:
        async def send(self, content):
            pass

    class _FakeMessage:
        def __init__(self, content: str = ""):
            self.content = content
            self.id = 100
        async def edit(self, content=None, **kwargs):
            if content is not None:
                self.content = content
        async def add_reaction(self, emoji):
            pass
        async def create_thread(self, name, auto_archive_duration=60):
            created_threads.append(name)
            return _FakeThread()

    class _FakeGuild:
        id = 999
        name = "Test Server"

    class _FakeChannel:
        id = 1234
        name = "test-channel"
        guild = _FakeGuild()
        def __init__(self):
            self.sent = []
        async def send(self, content: str, **kwargs):
            msg = _FakeMessage(content)
            self.sent.append(msg)
            return msg
        async def typing(self):
            pass

    class _FakeUser:
        display_name = "BananaBot"
        id = 1

    class _FakeBot:
        user = _FakeUser()
        client = None

    tool_events = [
        {"type": "artifact", "content": "Just pondering a query."}
    ]

    async def fake_engine_generate_response(**kwargs):
        return GenerationResult("done", "fake-model", False, 1, 1.0, "", tool_events, "stop")

    monkeypatch.setattr(bananabot.engines.engine, "generate_response", fake_engine_generate_response)
    monkeypatch.setattr(generation, "resolve_model", AsyncMock(return_value="fake-model"))

    channel = _FakeChannel()
    target = generation.ChannelTarget(channel=channel, requester_id=42, requester_name="Bob")

    await generation.run_managed_request(
        bot=_FakeBot(),
        target=target,
        system_prompt="prompt",
        messages=[ChatMessage(role="user", content="hi")],
        show_artifacts=True,
        show_tools=False,
        show_thinking=False,
    )

    # NO thread should be created since it was only an artifact
    assert created_threads == []


@pytest.mark.asyncio
async def test_thread_creation_includes_artifacts_in_place(monkeypatch):
    """Verify that when a thread is triggered by tools, artifacts appear in the thread in their right place."""
    from bananabot import generation
    from bananabot.context import ChatMessage
    from bananabot.engines import GenerationResult
    import bananabot.engines

    created_threads = []
    thread_messages = []

    class _FakeThread:
        async def send(self, content):
            thread_messages.append(content)

    class _FakeMessage:
        def __init__(self, content: str = ""):
            self.content = content
            self.id = 100
        async def edit(self, content=None, **kwargs):
            if content is not None:
                self.content = content
        async def add_reaction(self, emoji):
            pass
        async def create_thread(self, name, auto_archive_duration=60):
            created_threads.append(name)
            return _FakeThread()

    class _FakeGuild:
        id = 999
        name = "Test Server"

    class _FakeChannel:
        id = 1234
        name = "test-channel"
        guild = _FakeGuild()
        def __init__(self):
            self.sent = []
        async def send(self, content: str, **kwargs):
            msg = _FakeMessage(content)
            self.sent.append(msg)
            return msg
        async def typing(self):
            pass

    class _FakeUser:
        display_name = "BananaBot"
        id = 1

    class _FakeBot:
        user = _FakeUser()
        client = None

    tool_events = [
        {"type": "artifact", "content": "Checking user record..."},
        {"type": "call", "id": "call_1", "name": "get_user", "args": {"user": "Bob"}},
        {"type": "result", "id": "call_1", "content": "User found"},
    ]

    async def fake_engine_generate_response(**kwargs):
        return GenerationResult("done", "fake-model", False, 1, 1.0, "", tool_events, "stop")

    monkeypatch.setattr(bananabot.engines.engine, "generate_response", fake_engine_generate_response)
    monkeypatch.setattr(generation, "resolve_model", AsyncMock(return_value="fake-model"))

    # Test 1: show_artifacts = True, show_tools = True
    channel = _FakeChannel()
    target = generation.ChannelTarget(channel=channel, requester_id=42, requester_name="Bob")

    await generation.run_managed_request(
        bot=_FakeBot(),
        target=target,
        system_prompt="prompt",
        messages=[ChatMessage(role="user", content="hi")],
        show_artifacts=True,
        show_tools=True,
        show_thinking=False,
    )

    assert created_threads == ["🔧 Tool Execution Logs"]
    assert len(thread_messages) == 1
    thread_content = thread_messages[0]
    # Artifact appears before the call
    pos_artifact = thread_content.find("Checking user record...")
    pos_call = thread_content.find("get_user")
    assert 0 <= pos_artifact < pos_call

    # Test 2: show_artifacts = False, but show_tools = True (thread is created and artifact still appears in thread)
    created_threads.clear()
    thread_messages.clear()
    channel2 = _FakeChannel()
    target2 = generation.ChannelTarget(channel=channel2, requester_id=42, requester_name="Bob")

    await generation.run_managed_request(
        bot=_FakeBot(),
        target=target2,
        system_prompt="prompt",
        messages=[ChatMessage(role="user", content="hi")],
        show_artifacts=False,
        show_tools=True,
        show_thinking=False,
    )

    assert created_threads == ["🔧 Tool Execution Logs"]
    assert len(thread_messages) == 1
    thread_content2 = thread_messages[0]
    pos_artifact2 = thread_content2.find("Checking user record...")
    pos_call2 = thread_content2.find("get_user")
    assert 0 <= pos_artifact2 < pos_call2


