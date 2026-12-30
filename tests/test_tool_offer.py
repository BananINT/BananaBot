"""The short tool list, and the temperature sent with a request."""
from __future__ import annotations

from types import SimpleNamespace

import pytest

from bananabot.tool_runtime import tool_offer
from bananabot.settings.config import config
from bananabot.tool_runtime.tool_offer import CORE_FAMILIES, ToolOffer
from bananabot.tools import ALL_TOOLS, TOOL_FAMILIES


@pytest.fixture
def small(monkeypatch):
    monkeypatch.setattr(tool_offer, "is_short_tool_list_enabled", lambda: True)


def test_everything_is_offered_by_default():
    offer = ToolOffer(ALL_TOOLS)
    assert offer.initial == ALL_TOOLS and "load_tools" not in offer.tools


async def test_core_starts_short_and_loads_the_rest(small):
    assert CORE_FAMILIES <= set(TOOL_FAMILIES)
    offer = ToolOffer(ALL_TOOLS)
    shown = {t.__name__ for t in offer.initial}
    assert {"Bash", "WebSearch", "recall", "load_tools"} <= shown
    assert "set_reminder" not in shown and "set_reminder" in offer.tools
    load = offer.tools["load_tools"]
    assert "- reminders: Sets, lists and cancels reminders" in load.__doc__
    assert "set_reminder" in await load(["reminders"])
    assert {t.__name__ for t in offer.take_loaded()} == {"set_reminder", "list_reminders", "cancel_reminder"}
    assert offer.take_loaded() == []
    await load(["create_poll"])  # a tool's name instead of its group's
    assert [t.__name__ for t in offer.take_loaded()] == ["create_poll"]
    assert (await load(["nope"])).startswith("Error")


async def test_the_openai_engine_adds_loaded_tools_and_sends_the_temperature(small, monkeypatch):
    from bananabot.interfaces.engine import GenerationRequest
    from bananabot.engines.stream import StreamAccumulator
    from bananabot.engines.openai_engine import OpenAIEngine

    monkeypatch.setattr(config, "temperature", 0.3)
    ran = []

    async def flip_coin() -> str:
        """Flip."""
        ran.append("flip")
        return "heads"

    monkeypatch.setitem(TOOL_FAMILIES, "chaos", [flip_coin])
    engine = OpenAIEngine()
    calls = iter([
        [{"id": "1", "name": "load_tools", "args": {"groups": ["chaos"]}, "raw_arguments": "{}"}],
        [{"id": "2", "name": "flip_coin", "args": {}, "raw_arguments": "{}"}],
        [],
    ])
    sent = []

    async def round_(acc, payload, index):
        body = payload.build("small")
        sent.append(([t["function"]["name"] for t in body["tools"]], body["temperature"]))
        found = next(calls)
        if not found:
            acc.add_reply("done")
        return found

    monkeypatch.setattr(engine, "_run_round", round_)
    request = GenerationRequest(
        client=SimpleNamespace(), system_prompt="s", messages=[], username="u", model_id="small", tools=[flip_coin])
    await engine._generate(request, StreamAccumulator("small", None))
    assert sent == [(["load_tools"], 0.3), (["load_tools", "flip_coin"], 0.3), (["load_tools", "flip_coin"], 0.3)]
    assert ran == ["flip"]
