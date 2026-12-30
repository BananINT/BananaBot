"""A call that is nearly right is carried out; one that isn't gets a useful answer."""
from __future__ import annotations

import asyncio
import json

import pytest

from bananabot.tool_runtime.tool_calls import parse_arguments, repair_args, resolve_call, unknown_tool
from bananabot.tool_runtime.tool_runner import clip, run_tool
from bananabot.tools import ALL_TOOLS

TOOLS = {t.__name__: t for t in ALL_TOOLS}


def _means(name: str, args: dict) -> tuple[str, dict]:
    tool, args = resolve_call(TOOLS, name, args)
    fixed, _, problem = repair_args(tool, args)
    assert not problem, problem
    return tool.__name__, fixed


@pytest.mark.parametrize("name, args, tool, expected", [
    # Other agents' names, and this bot's old ones.
    ("run_shell_command", {"command": "ls", "description": "List"}, "Bash", {"command": "ls"}),
    ("sandbox_run_bash", {"cmd": "ls", "timeout": "60"}, "Bash", {"command": "ls", "timeout": 60}),
    ("read_file", {"path": "a.py"}, "Read", {"file_path": "a.py"}),
    ("ReadFile", {"filePath": "a.py", "offset": 5.0}, "Read", {"file_path": "a.py", "offset": 5}),
    ("functions.Read", {"file_path": "a.py"}, "Read", {"file_path": "a.py"}),
    ("str_replace", {"path": "a", "old_str": "x", "new_str": "y"}, "Edit", {"file_path": "a", "old_string": "x", "new_string": "y"}),
    ("web_search", {"q": "bananas"}, "WebSearch", {"query": "bananas"}),
    ("fetch_webpage", {"url": "https://a.b", "focus": "price"}, "WebFetch", {"url": "https://a.b", "prompt": "price"}),
    ("list_files", {}, "Glob", {"pattern": "*"}),
    ("find_member", {"query": "ann"}, "find_in_server", {"kind": "member", "query": "ann"}),
    ("grep", {"regex": "x", "-i": True}, "Grep", {"pattern": "x", "ignore_case": True}),
    # One name, two tools: the arguments decide.
    ("edit", {"entry_id": 4, "content": "new"}, "edit_memory", {"entry_id": 4, "content": "new"}),
    ("edit", {"file_path": "a", "old_string": "x", "new_string": "y"}, "Edit", {"file_path": "a", "old_string": "x", "new_string": "y"}),
    ("read_file", {"attachment_id": "12"}, "recall_attachment", {"attachment_id": "12"}),
    # Shapes.
    ("Bash", {"arguments": {"command": "ls"}}, "Bash", {"command": "ls"}),
    ("pick_random", {"options": '["a", "b"]', "count": "1"}, "pick_random", {"options": ["a", "b"], "count": 1}),
    ("install_packages", {"packages": "ffmpeg"}, "install_packages", {"packages": ["ffmpeg"]}),
    ("Edit", {"file_path": "a", "old_string": "x", "new_string": "y", "replace_all": "true"}, "Edit",
     {"file_path": "a", "old_string": "x", "new_string": "y", "replace_all": True}),
    ("WebSearch", {"query": "x", "category": "News", "max_results": None}, "WebSearch", {"query": "x", "category": "news"}),
])
def test_near_misses_are_understood(name, args, tool, expected):
    assert _means(name, args) == (tool, expected)


def test_python_source_runs_in_the_shell():
    tool, args = resolve_call(TOOLS, "python", {"code": "print('hi')"})
    assert tool.__name__ == "Bash" and "print('hi')" in args["command"] and args["command"].startswith("python3")


def test_every_other_name_leads_to_a_tool_that_exists():
    from bananabot.tool_runtime.tool_calls import _OTHER_NAMES

    assert set(_OTHER_NAMES) - {"load_tools"} <= set(TOOLS)


def test_a_similar_name_is_suggested_not_run():
    tool, _ = resolve_call(TOOLS, "set_reminders_now", {})
    assert tool is None
    assert "Did you mean set_reminder" in unknown_tool("set_reminders", TOOLS)
    assert "Bash" in unknown_tool("zzzz", ["Bash"])


async def test_missing_arguments_come_back_with_an_example():
    said = await run_tool(TOOLS["Edit"], "Edit", {"file_path": "a.py"})
    assert said.startswith("Error: Edit was not run: old_string, new_string missing")
    assert '"old_string"' in said


async def test_an_argument_that_does_not_exist_is_named():
    def greet(name: str) -> str:
        """Greet."""
        return f"hi {name}"

    assert await run_tool(greet, "greet", {"name": "Ann", "colour": "red"}) == (
        "hi Ann\n[Ignored, greet has no such argument: colour]"
    )


async def test_tools_that_take_anything_get_everything():
    async def anything(**kwargs) -> str:
        """Echo."""
        return json.dumps(kwargs)

    assert json.loads(await run_tool(anything, "anything", {"a": "1", "b": None})) == {"a": "1", "b": None}


@pytest.mark.parametrize("raw, expected", [
    ('{"a": 1}', {"a": 1}),
    ('{"code": "line one\nline two"}', {"code": "line one\nline two"}),  # a real newline
    ('```json\n{"a": 1,}\n```', {"a": 1}),
    ("{'a': True}", {"a": True}),
    # Cut off: never run with half of what was meant.
    ('{"command": "rm -r build/ol', {}), ('{"in_minutes": 4', {}), ('{"a": "b"', {}),
    ('"{\\"a\\": 1}"', {"a": 1}),
    ("not json", {}), ("", {}), (None, {}), ("[1]", {}),
])
def test_arguments_that_are_almost_json(raw, expected):
    assert parse_arguments(raw) == expected


def test_replayed_arguments_are_always_json():
    from bananabot.engines.openai_engine import _replayable

    assert _replayable('{"a": 1}') == '{"a": 1}'
    assert json.loads(_replayable("{'a': 1,}")) == {"a": 1}
    assert _replayable("") == "{}"


async def test_a_long_result_keeps_its_start_and_end(monkeypatch):
    from bananabot.settings.config import config

    text = "START" + "x" * 90_000 + "END"
    assert clip("short", 100) == "short"

    def big() -> str:
        """Big."""
        return text

    said = await run_tool(big, "big", {})
    assert said.startswith("START") and said.endswith("END") and len(said) < 31_000
    monkeypatch.setattr(config, "context_length", 8_000)
    assert len(await run_tool(big, "big", {})) < 8_500


def test_mcp_parameters_python_cannot_name():
    from types import SimpleNamespace

    from bananabot.engines.payloads import describe_tool
    from bananabot.mcp_servers.mcp_tools import wrap_mcp_tool

    schema = {"type": "object", "required": ["from"], "properties": {
        "from": {"type": "string"}, "max-results": {"type": "integer"}}}
    tool = wrap_mcp_tool("s_t", SimpleNamespace(name="t", description="T", inputSchema=schema), server="s")
    assert describe_tool(tool).parameters == schema
    fixed, _, problem = repair_args(tool, {"from": "a", "max-results": "3"})
    assert not problem and fixed == {"from": "a", "max-results": 3}


async def test_mcp_parameters_reach_the_server_under_their_own_names(monkeypatch):
    from types import SimpleNamespace
    from unittest.mock import AsyncMock

    from bananabot.mcp_servers import mcp_client, mcp_tools

    called = AsyncMock(return_value="ok")
    monkeypatch.setattr(mcp_client.mcp_manager, "call_tool", called)
    schema = {"type": "object", "properties": {"max-results": {"type": "integer"}, "q": {"type": "string"}}}
    tool = mcp_tools.wrap_mcp_tool("s_t", SimpleNamespace(name="t", description="T", inputSchema=schema))
    assert set(tool.__signature__.parameters) == {"p_max_results", "q"}
    await tool(p_max_results=3, q=None)
    await tool(**{"max-results": 4})
    assert [c.args for c in called.await_args_list] == [("s_t", {"max-results": 3}), ("s_t", {"max-results": 4})]


def test_a_surface_with_undefined_points_has_gaps():
    from bananabot.tools.chart_tools import _eval_surface_formula

    _, _, z = _eval_surface_formula("sqrt(x)")
    heights = [h for row in z for h in row]
    assert None in heights and any(isinstance(h, float) for h in heights)
    json.dumps(z, allow_nan=False)
    with pytest.raises(ValueError):
        _eval_surface_formula("sqrt(-1 - x**2)")


def test_reminder_times_must_be_real_numbers():
    from bananabot.tools.reminder_tools import origin, set_reminder

    with origin(1, 2, "Ann"):
        assert "isn't a number" in set_reminder("x", float("nan"))
        assert "isn't a number" in set_reminder("x", 5, float("nan"))


def test_todo_list():
    from bananabot.tools.todo_tools import TodoWrite

    said = TodoWrite([{"content": "a", "status": "completed"}, {"content": "b", "status": "in_progress"}, "c"])
    assert said == "[x] a\n[>] b\n[ ] c\n\n2 left. Next: b"
    assert "All done" in TodoWrite([{"content": "a", "status": "done"}])
    assert TodoWrite([]).startswith("Error")


async def test_a_stop_is_not_lost_when_a_tool_has_just_finished():
    finished = asyncio.get_running_loop().create_future()

    async def tool() -> str:
        """T."""
        finished.set_result(None)
        return "x"

    async def reply() -> None:
        await run_tool(tool, "tool", {})
        await asyncio.sleep(30)

    task = asyncio.create_task(reply())
    await finished
    task.cancel()
    done, _ = await asyncio.wait({task}, timeout=2)
    assert done and task.cancelled()


async def test_a_model_that_only_calls_a_blocked_tool_still_ends(monkeypatch):
    from types import SimpleNamespace

    from bananabot.settings.config import config
    from bananabot.interfaces.engine import GenerationRequest
    from bananabot.engines.stream import StreamAccumulator
    from bananabot.engines.openai_engine import OpenAIEngine

    async def same() -> str:
        """Same."""
        return "same"

    engine, rounds = OpenAIEngine(), 0

    async def round_(acc, payload, index):
        nonlocal rounds
        rounds += 1
        assert rounds < 50
        if not payload.want_tools:
            acc.add_reply("done")
        return [{"id": str(rounds), "name": "same", "args": {}, "raw_arguments": "{}"}]

    monkeypatch.setattr(engine, "_run_round", round_)
    monkeypatch.setattr(config, "max_tool_calls", 10)
    request = GenerationRequest(
        client=SimpleNamespace(), system_prompt="s", messages=[], username="u", model_id="m", tools=[same])
    await engine._generate(request, StreamAccumulator("m", None))
    assert rounds <= 11
