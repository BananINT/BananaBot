"""Circuit breakers must catch loops without disabling unrelated useful tools."""
from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock

import pytest

from bananabot.tool_guard import ToolGuard


def test_repeated_read_results_with_different_queries_disable_only_that_tool():
    guard = ToolGuard()
    for query in ("TSP international", "INT exchange", "double degrees"):
        result = guard.observe("recall", {"query": query}, "same three memories")
    assert "disabled" in result
    assert "another useful approach" in result
    assert "final answer now" not in result
    assert guard.notice("recall") is not None
    assert guard.notice("web_search") is None


def test_interleaved_tools_cannot_hide_alternating_loop():
    guard = ToolGuard()
    for _ in range(3):
        guard.observe("recall", {"query": "TSP"}, "memory")
        guard.observe("web_search", {"query": "TSP"}, "search results")
    assert set(guard.disabled) == {"recall", "web_search"}
    assert guard.notice("sandbox_list_files") is None


def test_same_tool_alternating_results_trip_cycle_guard():
    guard = ToolGuard()
    for query in ("A", "B") * 3:
        guard.observe("recall", {"query": query}, f"results for {query}")
    assert guard.notice("recall") is not None


def test_same_arguments_with_new_results_keep_working():
    guard = ToolGuard()
    for n in range(20):
        guard.observe("web_search", {"query": "TSP"}, f"new result {n}")
    assert guard.notice("web_search") is None


def test_defaults_key_order_and_aliases_share_history():
    def recall_attachment(filename: str, offset: int = 0) -> str:
        return "file"

    guard = ToolGuard()
    for name, args in [
        ("read_file", {"filename": "a.txt"}),
        ("reload_file", {"offset": 0, "filename": "a.txt"}),
        ("recall_attachment", {"filename": "a.txt", "offset": 0}),
    ]:
        guard.observe(name, args, "file", recall_attachment)
    assert guard.notice("read_attachment") is not None
    assert set(guard.disabled) == {"recall_attachment"}


def test_writes_invalidate_earlier_read_results():
    guard = ToolGuard()
    for _ in range(2):
        guard.observe("sandbox_read_file", {"path": "a.py"}, "contents")
    guard.observe("sandbox_write_file", {"path": "a.py", "content": "new"}, "written")
    for _ in range(2):
        guard.observe("sandbox_read_file", {"path": "a.py"}, "contents")
    assert guard.notice("sandbox_read_file") is None


def test_recompile_after_edit_does_not_accumulate_failures():
    guard = ToolGuard()
    guard.observe("sandbox_run_bash", {"command": "compile"}, "Error: compilation failed")
    guard.observe("sandbox_write_file", {"path": "a.py", "content": "fix"}, "written")
    guard.observe("sandbox_run_bash", {"command": "compile"}, "Error: another compilation error")
    assert guard.notice("sandbox_run_bash") is None


def _shell(exit_code: int, output: str = "") -> str:
    return f"[Workspace: 'default' | Exit Code: {exit_code} | Duration: 0.1s]\n{output}"


def test_different_shell_commands_with_nonzero_exit_keep_shell_available():
    guard = ToolGuard()
    guard.observe("sandbox_run_bash", {"command": "ls bin && file bin/llama-cli"}, _shell(127))
    guard.observe("sandbox_run_bash", {"command": "curl -o m.gguf URL && ls m.gguf"}, _shell(2))
    assert guard.notice("sandbox_run_bash") is None


def test_same_shell_command_failing_twice_disables_shell():
    guard = ToolGuard()
    for _ in range(2):
        guard.observe("sandbox_run_bash", {"command": "make"}, _shell(2))
    assert guard.notice("sandbox_run_bash") is not None


def test_shell_timeouts_still_trip_on_second_failure():
    guard = ToolGuard()
    guard.observe("sandbox_run_bash", {"command": "cmake --build build"}, _shell(124, "[TIMED OUT]"))
    guard.observe("sandbox_run_bash", {"command": "pip install torch"}, _shell(124, "[TIMED OUT]"))
    assert guard.notice("sandbox_run_bash") is not None


def test_shell_edit_between_rebuilds_is_progress():
    guard = ToolGuard()
    for _ in range(5):
        guard.observe("sandbox_run_bash", {"command": "compile"}, "build passed")
        guard.observe("sandbox_run_bash", {"command": "edit a.py"}, "file changed")
    assert guard.notice("sandbox_run_bash") is None


def test_repeated_shell_calls_ignore_duration_noise():
    guard = ToolGuard()
    for duration in (0.1, 0.2, 0.3):
        guard.observe(
            "sandbox_run_bash", {"command": "find /workspaces -name '*.zip'"},
            f"[Workspace: 'default' | Exit Code: 0 | Duration: {duration}s]\ncarte.zip",
        )
    assert guard.notice("sandbox_run_bash") is not None


def test_unknown_mutating_tools_are_not_blocked_for_generic_success_text():
    guard = ToolGuard()
    for n in range(10):
        guard.observe("external_write", {"content": f"edit {n}"}, "OK")
    assert guard.notice("external_write") is None


def test_failure_notice_and_disabled_state_are_request_local():
    guard = ToolGuard()
    for name in ("read_file", "recall_attachment"):
        guard.observe(name, {}, f"Tool '{name}' timed out")
    assert guard.notice("reload_image") is not None
    assert ToolGuard().notice("recall_attachment") is None
    guard.observe("sandbox_write_file", {"content": "fix"}, "written")
    assert guard.notice("recall_attachment") is not None


@pytest.mark.parametrize("backend", ["openai", "anthropic"])
async def test_engine_removes_only_looping_tool_and_blocks_late_calls(backend):
    from bananabot.engines import GenerationRequest, StreamAccumulator
    from bananabot.engines.openai_engine import OpenAIEngine
    from bananabot.engines.anthropic_engine import AnthropicEngine

    recall_count = 0
    search_count = 0

    async def recall(query: str) -> str:
        """Read memories."""
        nonlocal recall_count
        recall_count += 1
        return "same memories"

    async def web_search(query: str) -> str:
        """Search the web."""
        nonlocal search_count
        search_count += 1
        return "new information"

    request = GenerationRequest(
        client=None, model_id="test-model", system_prompt="System",
        messages=[], username="Tester", tools=[recall, web_search],
    )
    # The fourth call in the same batch must not execute after the third
    # disables recall; the remaining tool still runs in the next round.
    batches = [
        [{"id": f"call_{n}", "name": "recall", "args": {"query": f"query {n}"}}
         for n in range(4)],
        [{"id": "call_search", "name": "web_search", "args": {"query": "TSP"}}],
        [],
    ]
    offered = []
    if backend == "openai":
        engine = OpenAIEngine()

        async def round(acc, payload, index):
            offered.append([t["function"]["name"] for t in (payload.tools or [])])
            # Past the script is the silent-chain reply round; nothing to call.
            return batches.pop(0) if batches else []
    else:
        engine = AnthropicEngine()

        async def round(acc, messages, system, state):
            offered.append([t["name"] for t in (state.tools or [])])
            return batches.pop(0)

    engine._run_round = round
    acc = StreamAccumulator("test-model", None)
    await engine._generate(request, acc)
    assert recall_count == 3
    assert search_count == 1
    assert offered[1] == ["web_search"]
    results = [e for e in acc.tool_events if e["type"] == "result"]
    assert len(results) == 5
    assert "disabled" in results[2]["content"]
    assert "disabled" in results[3]["content"]


async def test_lmstudio_wrapper_blocks_disabled_execution_and_allows_other_tools():
    from bananabot.engines.lmstudio_engine import _wrap_tool

    calls = []

    async def recall(query: str) -> str:
        """Look up memory."""
        calls.append(query)
        return "same memories"

    async def web_search(query: str) -> str:
        """Search the web."""
        return "new information"

    guard = ToolGuard()
    wrapped = _wrap_tool(recall, guard=guard)
    other = _wrap_tool(web_search, guard=guard)
    assert wrapped is not None and other is not None
    for n in range(4):
        result = await wrapped(query=str(n))
    assert len(calls) == 3
    assert "disabled" in result
    assert await other(query="TSP") == "new information"


async def test_lmstudio_generation_shares_one_guard_between_wrappers(monkeypatch):
    from bananabot.engines import GenerationRequest, StreamAccumulator
    from bananabot.engines.lmstudio_engine import LMStudioEngine

    async def recall(query: str) -> str:
        """Look up memory."""
        return "same memories"

    engine = LMStudioEngine()
    client = MagicMock()
    client.llm.model = AsyncMock()
    request = GenerationRequest(
        client=client, model_id="test", system_prompt="System", messages=[],
        username="Tester", tools=[recall],
    )
    monkeypatch.setattr(engine, "_build_chat", AsyncMock(return_value=MagicMock()))
    invocations = []

    async def with_tools(request, acc, model, chat, tools):
        for n in range(4):
            invocations.append(await tools[0](query=str(n)))

    monkeypatch.setattr(engine, "_generate_with_tools", with_tools)
    await engine._generate(request, StreamAccumulator("test", None))
    assert "disabled" in invocations[-1]
