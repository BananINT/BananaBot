"""The model test itself, against a server that answers from a script."""
from __future__ import annotations

import json

import pytest
from aiohttp import web
from aiohttp.test_utils import TestServer

from bananabot import tool_eval
from bananabot.tools import ALL_TOOLS


def test_every_case_expects_tools_that_exist():
    known = {t.__name__ for t in ALL_TOOLS} | {tool_eval.NO_TOOL}
    for case in tool_eval.CASES:
        assert set(case.tools) <= known, case.text


@pytest.mark.parametrize("call, right", [
    (("set_reminder", {"note": "bread", "in_minutes": 45}), True),
    (("set_reminder", {"note": "bread", "in_minutes": 5}), False),
    (("set_reminder", {}), False),
    (("Bash", {"command": "sleep 45m"}), False),
    (None, False),
])
def test_judging(call, right):
    case = next(c for c in tool_eval.CASES if "45 minutes" in c.text)
    assert tool_eval._judge(case, call) is right


@pytest.mark.parametrize("mode", ["all", "core"])
async def test_a_run_counts_right_and_wrong_and_runs_nothing(monkeypatch, capsys, mode):
    from openai import AsyncOpenAI

    from bananabot import engines
    from bananabot.pipeline import generation
    from bananabot.engines.openai_engine import OpenAIEngine

    offered: list[set[str]] = []

    async def complete(request: web.Request) -> web.StreamResponse:
        body = await request.json()
        offered.append({t["function"]["name"] for t in body["tools"]})
        text = json.dumps(body["messages"])
        asked, delta = text, {"content": "Hello!"}
        if "uname" in asked:
            delta = {"tool_calls": [{"index": 0, "id": "1", "function": {
                "name": "run_shell_command", "arguments": json.dumps({"command": "uname -a"})}}]}
        response = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
        await response.prepare(request)
        for piece, reason in ((delta, None), ({}, "tool_calls" if "tool_calls" in delta else "stop")):
            chunk = {"id": "c", "object": "chat.completion.chunk", "created": 1, "model": "m",
                     "choices": [{"index": 0, "delta": piece, "finish_reason": reason}]}
            await response.write(f"data: {json.dumps(chunk)}\n\n".encode())
        await response.write(b"data: [DONE]\n\n")
        return response

    async def model(*_):
        return "m"

    ran = []
    monkeypatch.setattr("bananabot.tools.sandbox_tools.sandbox_client.execute", lambda **k: ran.append(k))
    monkeypatch.setattr(generation, "resolve_model", model)
    monkeypatch.setattr(engines, "_engine", OpenAIEngine())
    monkeypatch.setattr(tool_eval, "CASES", tuple(
        c for c in tool_eval.CASES if "uname" in c.text or "haiku" in c.text or "roll 2d6" in c.text))
    app = web.Application()
    app.router.add_post("/v1/chat/completions", complete)
    async with TestServer(app) as server:
        client = AsyncOpenAI(base_url=str(server.make_url("/v1")), api_key="x", max_retries=0)
        outcomes = await tool_eval.run(mode, 2, 10, client)
        await client.close()
    assert {o.case.text.split()[0]: o.right for o in outcomes} == {"write": True, "roll": False, "run": True}
    assert not ran
    assert all(("load_tools" in names) == (mode == "core") for names in offered)
    assert all(("create_meme" in names) == (mode == "all") for names in offered)
    assert "expected: roll_dice" in capsys.readouterr().out
