"""Settings of one model, and the shorter tool list they can choose."""
from __future__ import annotations

from types import SimpleNamespace

import pytest

from bananabot import model_profiles
from bananabot.config import config
from bananabot.tool_offer import CORE_FAMILIES, ToolOffer
from bananabot.tools import ALL_TOOLS, TOOL_FAMILIES


@pytest.fixture
def small(tmp_path, monkeypatch):
    monkeypatch.setenv("CONFIG_PATH", str(tmp_path / "config.json"))
    monkeypatch.setattr(model_profiles, "active_model", lambda: "small")
    model_profiles.save("small", tools="core")


def test_profiles_are_stored_per_model(small, monkeypatch):
    monkeypatch.setattr(config, "context_length", 4_096)
    model_profiles.save("small", context_length="16000", temperature="0.2", tools="core")
    assert model_profiles.get() == (16_000, 0.2, "core")
    assert model_profiles.context_length() == 16_000
    assert model_profiles.context_length("other") == 4_096
    assert model_profiles.get("other") == (None, None, "all")
    model_profiles.save("small", context_length="", temperature="", tools="all")
    assert model_profiles._stored() == {}
    for bad in ({"context_length": "5"}, {"temperature": "3"}, {"temperature": "nan"}, {"context_length": "lots"}, {"tools": "x"}):
        with pytest.raises(ValueError):
            model_profiles.save("small", **bad)


def test_everything_is_offered_by_default(tmp_path, monkeypatch):
    monkeypatch.setenv("CONFIG_PATH", str(tmp_path / "none.json"))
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
    from bananabot.engines import GenerationRequest, StreamAccumulator
    from bananabot.engines.openai_engine import OpenAIEngine

    model_profiles.save("small", temperature="0.3", tools="core")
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
