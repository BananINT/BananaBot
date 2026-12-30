"""
tests/test_tool_resilience.py — Unit tests for semantic tool recovery, tool circuit breaker, and cooldown resilience.
"""
from __future__ import annotations

import asyncio
from unittest.mock import AsyncMock, MagicMock

import httpx
import pytest


from bananabot.tool_runtime.tool_runner import format_tool_error, run_tool


def test_format_tool_error_connection_refused():
    exc = ConnectionRefusedError("Connection refused by localhost:8080")
    formatted = format_tool_error("sandbox_exec", exc)
    assert "Tool 'sandbox_exec' unavailable" in formatted
    assert "Do NOT retry 'sandbox_exec' in this turn" in formatted
    assert "temporarily offline" in formatted or "existing knowledge" in formatted


def test_format_tool_error_http_forbidden():
    req = httpx.Request("GET", "https://api.example.com/search")
    resp = httpx.Response(403, request=req)
    exc = httpx.HTTPStatusError("Forbidden", request=req, response=resp)

    formatted = format_tool_error("WebSearch", exc)
    assert "Tool 'WebSearch' failed: Authentication or permission denied" in formatted
    assert "Do NOT retry" in formatted


def test_format_tool_error_http_not_found():
    req = httpx.Request("GET", "https://api.example.com/item/123")
    resp = httpx.Response(404, request=req)
    exc = httpx.HTTPStatusError("Not Found", request=req, response=resp)

    formatted = format_tool_error("fetch_item", exc)
    assert "Tool 'fetch_item' failed: Target resource not found" in formatted
    assert "Verify your input parameters" in formatted


def test_format_tool_error_http_rate_limit():
    req = httpx.Request("GET", "https://api.example.com/search")
    resp = httpx.Response(429, request=req)
    exc = httpx.HTTPStatusError("Too Many Requests", request=req, response=resp)

    formatted = format_tool_error("WebSearch", exc)
    assert "Tool 'WebSearch' failed: Rate limit exceeded" in formatted
    assert "Do NOT retry" in formatted


def test_format_tool_error_http_500_server_error():
    req = httpx.Request("GET", "https://api.example.com/search")
    resp = httpx.Response(500, request=req)
    exc = httpx.HTTPStatusError("Internal Server Error", request=req, response=resp)

    formatted = format_tool_error("WebSearch", exc)
    assert "Tool 'WebSearch' failed: Upstream service error" in formatted
    assert "Do NOT retry" in formatted


@pytest.mark.asyncio
async def test_run_tool_timeout():
    async def hung_tool():
        await asyncio.sleep(10)

    result = await run_tool(hung_tool, "slow_tool", {}, timeout=0.05)
    assert "Tool 'slow_tool' timed out" in result
    assert "Do NOT retry 'slow_tool' in this turn" in result


@pytest.mark.asyncio
async def test_run_tool_missing():
    result = await run_tool(None, "missing_tool", {})
    assert "Tool 'missing_tool' not found" in result


def test_payload_disable_tool():
    from bananabot.engines.openai_engine import _Payload
    from bananabot.interfaces.engine import GenerationRequest

    def dummy_tool_a():
        """Tool A docstring."""
        pass

    def dummy_tool_b():
        """Tool B docstring."""
        pass

    req = GenerationRequest(
        client=MagicMock(),
        model_id="test-model",
        system_prompt="sys",
        messages=[],
        username="Tester",
        tools=[dummy_tool_a, dummy_tool_b],
    )
    payload = _Payload(req)
    assert payload.tools is not None
    assert len(payload.tools) == 2
    tool_names = [t["function"]["name"] for t in payload.tools]
    assert "dummy_tool_a" in tool_names
    assert "dummy_tool_b" in tool_names

    # Disable dummy_tool_a
    payload.disable_tool("dummy_tool_a")
    assert len(payload.tools) == 1
    assert payload.tools[0]["function"]["name"] == "dummy_tool_b"
    assert payload.want_tools is True

    # Disable dummy_tool_b
    payload.disable_tool("dummy_tool_b")
    assert payload.tools == []
    assert payload.want_tools is False


@pytest.mark.asyncio
async def test_circuit_breaker_in_openai_engine():
    from bananabot.engines.openai_engine import OpenAIEngine
    from bananabot.interfaces.engine import GenerationRequest
    from bananabot.engines.stream import StreamAccumulator

    engine = OpenAIEngine()
    failing_tool = MagicMock(side_effect=ConnectionError("Server unreachable"))
    failing_tool.__name__ = "failing_service"
    failing_tool.__doc__ = "A failing tool."

    req = GenerationRequest(
        client=MagicMock(),
        model_id="test-model",
        system_prompt="sys",
        messages=[],
        username="Tester",
        tools=[failing_tool],
    )
    acc = StreamAccumulator(model_id="test-model", on_update=None)

    # Mock _run_round to ask for failing_service in round 1 and 2, then stop in round 3
    round_calls = [
        [{"id": "call_1", "name": "failing_service", "args": {}}],
        [{"id": "call_2", "name": "failing_service", "args": {}}],
        [],
    ]
    current_round = [0]

    async def mock_run_round(acc, payload, round_index):
        idx = current_round[0]
        current_round[0] += 1
        return round_calls[idx] if idx < len(round_calls) else []

    engine._run_round = mock_run_round
    payload = engine.payload_cls(req, {})
    engine.payload_cls = MagicMock(return_value=payload)

    await engine._generate(req, acc)

    # Verify tool events
    events = acc.tool_events
    results = [e for e in events if e.get("type") == "result"]
    assert len(results) == 2
    # Round 1 failure notice:
    assert "Tool 'failing_service' unavailable" in results[0]["content"]
    assert "Do NOT retry" in results[0]["content"]
    # Round 2 tripped circuit breaker:
    assert "disabled for the remainder of this request" in results[1]["content"]
    # Payload tools should now have stripped the failing tool:
    assert payload.tools == [] or payload.want_tools is False


def test_is_tool_failure_classification():
    from bananabot.tool_runtime.tool_runner import is_tool_failure

    # Sandbox successes
    assert is_tool_failure("Bash", "[Workspace: 'default' | Exit Code: 0 | Duration: 0.10s]\n\nSTDOUT:\nall good") is False
    assert is_tool_failure("sandbox_exec", "[Workspace: 'default' | Exit Code: 0 | Duration: 1.20s]") is False

    # Sandbox failures
    assert is_tool_failure("Bash", "[Workspace: 'default' | Exit Code: 1 | Duration: 0.20s]\n\nSTDERR:\nerror") is True
    assert is_tool_failure("Bash", "[Workspace: 'default' | Exit Code: 127 | Duration: 0.05s]\n\nSTDERR:\ncommand not found") is True
    assert is_tool_failure("Bash", "[Workspace: 'default' | Exit Code: 1 | Duration: 60.00s] [TIMED OUT]") is True
    assert is_tool_failure("Bash", "[Workspace: 'default' | Exit Code: 1 | Duration: 0.20s]\n\nSTDERR:\nNetwork host 'wiki-masters.com' not authorized") is True

    # Generic error returns
    assert is_tool_failure("recall_attachment", "Error: PDF could not be read") is True
    assert is_tool_failure("WebSearch", "[Error] Upstream server error") is True
    assert is_tool_failure("web_fetch", "Failed: Connection timeout") is True

    # Harness failures
    assert is_tool_failure("my_tool", "Tool 'my_tool' timed out after 30s") is True
    assert is_tool_failure("my_tool", "Tool 'my_tool' unavailable") is True

    # Normal non-failing results
    assert is_tool_failure("WebSearch", "Here are 5 search results for python") is False
    assert is_tool_failure("calculate", "42") is False


@pytest.mark.asyncio
async def test_circuit_breaker_trips_on_sandbox_exit_code_failure():
    """Verify that OpenAIEngine's circuit breaker trips when Bash fails with non-zero exit codes."""
    from bananabot.engines.openai_engine import OpenAIEngine
    from bananabot.interfaces.engine import GenerationRequest
    from bananabot.engines.stream import StreamAccumulator

    engine = OpenAIEngine()
    failing_sandbox = AsyncMock(return_value="[Workspace: 'default' | Exit Code: 1 | Duration: 0.50s]\n\nSTDERR:\nerror")
    failing_sandbox.__name__ = "Bash"
    failing_sandbox.__doc__ = "Run bash."

    req = GenerationRequest(
        client=MagicMock(),
        model_id="test-model",
        system_prompt="sys",
        messages=[],
        username="Tester",
        tools=[failing_sandbox],
    )
    acc = StreamAccumulator(model_id="test-model", on_update=None)

    round_calls = [
        [{"id": "call_1", "name": "Bash", "args": {"command": "curl bad"}}],
        [{"id": "call_2", "name": "Bash", "args": {"command": "curl bad"}}],
        [],
    ]
    current_round = [0]

    async def mock_run_round(acc, payload, round_index):
        idx = current_round[0]
        current_round[0] += 1
        return round_calls[idx] if idx < len(round_calls) else []

    engine._run_round = mock_run_round
    payload = engine.payload_cls(req, {})
    engine.payload_cls = MagicMock(return_value=payload)

    await engine._generate(req, acc)

    results = [e for e in acc.tool_events if e.get("type") == "result"]
    assert len(results) == 2
    # Round 1 has raw error
    assert "Exit Code: 1" in results[0]["content"]
    assert "disabled" not in results[0]["content"]
    # Round 2 has tripped circuit breaker
    assert "Exit Code: 1" in results[1]["content"]
    assert "disabled for the remainder of this request" in results[1]["content"]
    # Stripped from active tools
    assert payload.tools == [] or payload.want_tools is False




@pytest.mark.asyncio
async def test_openai_engine_asks_for_reply_when_tool_chain_ends_silent():
    from bananabot.engines.openai_engine import OpenAIEngine
    from bananabot.interfaces.engine import GenerationRequest
    from bananabot.engines.stream import StreamAccumulator

    engine = OpenAIEngine()

    async def lookup() -> str:
        """A tool that works."""
        return "older messages"

    req = GenerationRequest(
        client=MagicMock(),
        model_id="test-model",
        system_prompt="sys",
        messages=[],
        username="Tester",
        tools=[lookup],
    )
    acc = StreamAccumulator(model_id="test-model", on_update=None)
    seen_want_tools = []

    async def mock_run_round(acc, payload, round_index):
        seen_want_tools.append(payload.want_tools)
        if round_index == 1:
            return [{"id": "call_1", "name": "lookup", "args": {}}]
        if round_index == 3:
            acc.add_reply("lol")
        return []

    engine._run_round = mock_run_round
    payload = engine.payload_cls(req, {})
    engine.payload_cls = MagicMock(return_value=payload)

    await engine._generate(req, acc)

    assert acc.reply == "lol"
    assert seen_want_tools == [True, True, False]
    assert "Tool calls are finished" in payload.messages[-1]["content"]


@pytest.mark.asyncio
async def test_openai_engine_no_extra_round_without_tools():
    from bananabot.engines.openai_engine import OpenAIEngine
    from bananabot.interfaces.engine import GenerationRequest
    from bananabot.engines.stream import StreamAccumulator

    engine = OpenAIEngine()
    req = GenerationRequest(
        client=MagicMock(), model_id="m", system_prompt="sys",
        messages=[], username="Tester", tools=[],
    )
    acc = StreamAccumulator(model_id="m", on_update=None)
    rounds = []

    async def mock_run_round(acc, payload, round_index):
        rounds.append(round_index)
        return []

    engine._run_round = mock_run_round
    payload = engine.payload_cls(req, {})
    engine.payload_cls = MagicMock(return_value=payload)

    await engine._generate(req, acc)
    assert rounds == [1]
