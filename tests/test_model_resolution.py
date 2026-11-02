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
os.environ.setdefault("DISCORD_TOKEN", "x")
os.environ.setdefault("ADMIN_USER_ID", "1")

import bananabot.engines as engines_module  # noqa: E402
from bananabot import generation  # noqa: E402
from bananabot.model_targets import Binding  # noqa: E402
from bananabot.engines.anthropic_engine import AnthropicEngine  # noqa: E402
from bananabot.engines.openai_engine import OpenAIEngine  # noqa: E402
from bananabot.engines.unsloth_engine import UnslothEngine  # noqa: E402


class _FakeEngine:
    """Counts how often it's asked, so caching can be asserted on."""

    def __init__(self, loaded: list[str], available: list[str] | None = None) -> None:
        self.loaded = loaded
        self.available = available if available is not None else list(loaded)
        self.calls = 0
        self.loads: list[str] = []

    async def list_loaded_models(self, client) -> list[str]:
        self.calls += 1
        return list(self.loaded)

    async def list_available_models(self, client) -> list[str]:
        return list(self.available)

    async def load_model(self, client, model: str) -> None:
        self.loads.append(model)
        self.loaded = [model]


@pytest.fixture
def engine(monkeypatch, fresh_targets):
    # The real model_targets resolve rule over a fake engine: the rule under
    # test lives in the target, so stubbing it would test nothing.
    fake = _FakeEngine(["gemma-4-26b-it"])
    monkeypatch.setattr(engines_module, "engine", fake)
    return fake


def active(engine) -> str | None:
    """What the chat target currently believes is loaded."""
    from bananabot.model_targets import targets

    return targets["chat"].active


def set_active(model: str | None) -> None:
    """What /admin load and unload leave behind in the chat binding."""
    from bananabot.model_targets import targets

    targets._set("chat", Binding("default", model))


async def test_uses_what_the_backend_has_loaded(engine) -> None:
    assert await generation.resolve_model(None) == "gemma-4-26b-it"
    assert active(engine) == "gemma-4-26b-it"


async def test_nothing_loaded_loads_the_first_available(engine) -> None:
    """An empty slot is the one case where the bot loads something itself.
    There is nothing to choose between when nothing is running, and the
    alternative is a channel that gets no answers until an admin notices."""
    engine.loaded = []
    engine.available = ["gemma-4-26b-it", "qwen3-8b"]

    assert await generation.resolve_model(None) == "gemma-4-26b-it"
    assert engine.loads == ["gemma-4-26b-it"]
    assert active(engine) == "gemma-4-26b-it"


async def test_loaded_model_is_never_displaced_by_the_catalog(engine) -> None:
    """The fallback is for an empty slot only. With something resident it must
    not load the first catalog entry over the top of it."""
    engine.loaded = ["qwen3-8b"]
    engine.available = ["gemma-4-26b-it", "qwen3-8b"]

    assert await generation.resolve_model(None) == "qwen3-8b"
    assert engine.loads == []


async def test_nothing_loaded_and_nothing_to_load(engine) -> None:
    """A backend serving nothing at all. The caller reports it rather than
    the resolver inventing a model id."""
    engine.loaded = []
    engine.available = []
    assert await generation.resolve_model(None) is None
    assert active(engine) is None


async def test_a_failed_load_still_yields_the_model_id(engine) -> None:
    """On a backend with no real load step the call is a formality, and
    generating against the id works anyway — so a raising load_model must not
    take the whole request down with it."""

    async def _boom(client, model):
        raise RuntimeError("no such endpoint")

    engine.loaded = []
    engine.available = ["gemma-4-26b-it"]
    engine.load_model = _boom

    assert await generation.resolve_model(None) == "gemma-4-26b-it"


async def test_admin_load_is_authoritative_and_costs_no_round_trip(engine) -> None:
    """`/admin load` writes straight to the target, so a request that follows
    it must not go asking the backend and must not disagree."""
    set_active("qwen3-8b")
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
    set_active(None)
    set_active("qwen3-8b")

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
