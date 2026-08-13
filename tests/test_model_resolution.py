"""
Tests for generation.resolve_model — which model a request goes to.

The rule is that the bot doesn't choose: it uses whatever the backend has
loaded, and `/admin load` is the only thing that changes that. What's worth
testing is the two ways that could quietly stop being true — a stale cache
sending requests to a model an admin has since swapped out, and a fallback
picking something up when nothing is loaded (which on LM Studio and Unsloth
would mean loading a model nobody asked for).

No token, no network and no backend: the engine singleton is swapped for a
fake that records how often it is asked.
"""
from __future__ import annotations

import os

import pytest

# config.py exits the process on a missing variable, and it's imported
# transitively by nearly everything. Satisfy it before the first import.
for _key in (
    "DISCORD_TOKEN",
    "SYSTEM_PROMPT",
    "TLDR_PROMPT",
    "TRANSLATE_PROMPT",
    "BANANA_REACTION_PROMPT",
    "SUMMARY_REACTION_PROMPT",
):
    os.environ.setdefault(_key, "x")
os.environ.setdefault("ADMIN_USER_ID", "1")

import bananabot.engines as engines_module  # noqa: E402
from bananabot import generation, model_state  # noqa: E402
from bananabot.anthropic_engine import AnthropicEngine  # noqa: E402
from bananabot.openai_engine import OpenAIEngine  # noqa: E402
from bananabot.unsloth_engine import UnslothEngine  # noqa: E402


class _FakeEngine:
    """Counts how often it's asked, so caching can be asserted on."""

    def __init__(self, loaded: list[str]) -> None:
        self.loaded = loaded
        self.calls = 0

    async def list_loaded_models(self, client) -> list[str]:
        self.calls += 1
        return list(self.loaded)


@pytest.fixture
def engine(monkeypatch):
    fake = _FakeEngine(["gemma-4-26b-it"])
    monkeypatch.setattr(engines_module, "engine", fake)
    model_state.set_active_model(None)
    yield fake
    model_state.set_active_model(None)


async def test_uses_what_the_backend_has_loaded(engine) -> None:
    assert await generation.resolve_model(None) == "gemma-4-26b-it"
    assert model_state.get_active_model() == "gemma-4-26b-it"


async def test_nothing_loaded_resolves_to_nothing(engine) -> None:
    """No fallback to the available list. On LM Studio and Unsloth that would
    load a model no admin asked for; everywhere it would answer as something
    the operator didn't choose. The caller reports it instead."""
    engine.loaded = []
    assert await generation.resolve_model(None) is None
    assert model_state.get_active_model() is None


async def test_admin_load_is_authoritative_and_costs_no_round_trip(engine) -> None:
    """`/admin load` writes the answer to model_state, so a request that
    follows it must not go asking the backend and must not disagree."""
    model_state.set_active_model("qwen3-8b")
    assert await generation.resolve_model(None) == "qwen3-8b"
    assert engine.calls == 0


async def test_backend_is_queried_once_then_cached(engine) -> None:
    for _ in range(3):
        await generation.resolve_model(None)
    assert engine.calls == 1


async def test_unload_then_load_moves_to_the_new_model(engine) -> None:
    """The path that a cache would break: an admin swaps models between two
    requests, and the second must follow rather than answer as the first."""
    assert await generation.resolve_model(None) == "gemma-4-26b-it"

    # What /admin unload then /admin load do to the shared state.
    model_state.set_active_model(None)
    model_state.set_active_model("qwen3-8b")

    assert await generation.resolve_model(None) == "qwen3-8b"


def test_no_engine_nominates_a_model() -> None:
    """`default_model()` used to let an engine name something to answer with
    before anything was loaded. Nothing may reintroduce it — on the loading
    backends it meant a first request pulling a model into VRAM by itself."""
    for cls in (
        engines_module.InferenceEngine,
        OpenAIEngine,
        UnslothEngine,
        AnthropicEngine,
    ):
        assert not hasattr(cls, "default_model"), cls.__name__
