"""
Tests for engines.ModelSlot — the shared shape of a loadable model position.

The point of the abstraction is that chat and image can't drift apart, so
what's tested here is mostly parity: the same rule, the same caching, over
two slots that reach different endpoints. Before this existed the two rules
were separate functions that happened to agree.
"""
from __future__ import annotations

import os

import pytest

# config.py exits the process on a missing variable, and it's imported
# transitively by nearly everything. Satisfy it before the first import.
os.environ.setdefault("DISCORD_TOKEN", "x")
os.environ.setdefault("ADMIN_USER_ID", "1")

from bananabot.config import config  # noqa: E402
from bananabot.engines import ChatSlot, ImageSlot  # noqa: E402
from bananabot.engines.anthropic_engine import AnthropicEngine  # noqa: E402
from bananabot.engines.openai_engine import OpenAIEngine  # noqa: E402


class _FakeEngine:
    """Answers both slots' backend calls, so one fake drives both."""

    def __init__(self) -> None:
        self.loaded: list[str] = []
        self.available: list[str] = ["first-model", "second-model"]
        self.loads: list[str] = []
        self.unloads = 0

    # chat
    async def list_loaded_models(self, client) -> list[str]:
        return list(self.loaded)

    async def list_available_models(self, client) -> list[str]:
        return list(self.available)

    async def load_model(self, client, model) -> None:
        self.loads.append(model)
        self.loaded = [model]

    async def unload_model(self, client, model) -> str | None:
        self.unloads += 1
        self.loaded = []
        return None

    # image
    async def loaded_image_model(self, client) -> str | None:
        return self.loaded[0] if self.loaded else None

    async def list_image_models(self, client) -> list[str]:
        return list(self.available)

    async def load_image_model(self, client, model) -> None:
        self.loads.append(model)
        self.loaded = [model]

    async def unload_image_model(self, client) -> None:
        self.unloads += 1
        self.loaded = []


@pytest.fixture
def backend():
    return _FakeEngine()


@pytest.fixture(params=[ChatSlot, ImageSlot], ids=["chat", "image"])
def slot(request, backend):
    """Every rule below is asserted against both slots. That parity is the
    whole reason the abstraction exists."""
    return request.param(backend)


async def test_loaded_wins(slot, backend) -> None:
    backend.loaded = ["second-model"]
    assert await slot.resolve() == "second-model"
    assert backend.loads == []


async def test_empty_loads_the_first_listed(slot, backend) -> None:
    assert await slot.resolve() == "first-model"
    assert backend.loads == ["first-model"]


async def test_empty_with_an_empty_catalog_resolves_to_nothing(slot, backend) -> None:
    backend.available = []
    assert await slot.resolve() is None
    assert slot.active is None


async def test_resolution_is_cached(slot, backend) -> None:
    await slot.resolve()
    backend.available = ["something-else"]
    backend.loaded = []
    assert await slot.resolve() == "first-model"


async def test_set_active_short_circuits_the_backend(slot, backend) -> None:
    slot.set_active("chosen-by-admin")
    assert await slot.resolve() == "chosen-by-admin"
    assert backend.loads == []


async def test_unload_empties_the_slot(slot, backend) -> None:
    await slot.resolve()
    assert slot.active == "first-model"

    await slot.unload()

    assert slot.active is None
    assert backend.unloads == 1


async def test_a_failed_load_still_yields_the_id(slot, backend) -> None:
    async def _boom(*args, **kwargs):
        raise RuntimeError("no load endpoint here")

    backend.load_model = _boom
    backend.load_image_model = _boom
    assert await slot.resolve() == "first-model"


def test_slots_reach_their_own_endpoints(backend) -> None:
    """The reason images are a slot and not a flag: they can be somewhere
    else entirely."""
    assert ChatSlot(backend).endpoint is config.chat
    assert ImageSlot(backend).endpoint is config.images


def test_a_backend_that_cannot_draw_has_no_image_slot() -> None:
    """Absent, not empty — /admin offers what exists rather than
    each re-deriving support from a capability flag.
    The embedding, transcription and speech slots are always present since every
    engine routes those calls through the same OpenAI-compatible client."""
    assert set(AnthropicEngine().slots) == {"chat", "embedding", "transcription", "speech"}
    assert set(OpenAIEngine().slots) == {"chat", "image", "embedding", "transcription", "speech"}


def test_slots_are_built_once() -> None:
    """They hold what's loaded; rebuilding the dict would drop that and put a
    round trip back on every request."""
    engine = OpenAIEngine()
    engine.slots["chat"].set_active("gemma-4-26b-it")
    assert engine.slots["chat"].active == "gemma-4-26b-it"
