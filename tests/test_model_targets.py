"""
Tests for model_targets — which provider and model serve each target.

The bugs this layer exists to rule out are all of one kind: two places
holding the same fact and disagreeing. So most of what's here is "change it
through one door, then check every reader sees it": the config mirrors, the
backend's endpoint, the panel's selection, the file on disk.

No network: catalog refreshes and reachability notes are stubbed by the
`fresh_targets` fixture, and backend HTTP is patched where it's exercised.
"""
from __future__ import annotations

import asyncio

import json
from unittest.mock import AsyncMock, patch

import pytest

from bananabot.models import model_targets
from bananabot.settings.config import config
from bananabot.engines import _EngineProxy, engine, get_engine, set_active_engine
from bananabot.engines.omniroute_engine import OmniRouteEngine
from bananabot.engines.openai_engine import OpenAIEngine
from bananabot.models.model_backends import (
    CatalogBackend,
    ChatBackend,
    OpenAIImageBackend,
    UnslothImageBackend,
)
from bananabot.models.model_targets import DEFAULT, INHERIT, Binding
from bananabot.models.provider_manager import delete_custom_provider, save_custom_provider


@pytest.fixture
def unsloth_box():
    save_custom_provider("unsloth_box", "Unsloth box", "unsloth", "http://gpu-box:8888")
    yield "unsloth_box"
    try:
        delete_custom_provider("unsloth_box")
    except ValueError:
        pass


# ── The engine proxy ──────────────────────────────────────────────────────────

def test_engine_proxy_delegation(fresh_targets) -> None:
    """The engine proxy forwards calls and follows a swap."""
    assert isinstance(engine, _EngineProxy)
    set_active_engine(get_engine("omniroute"))
    assert isinstance(engine, OmniRouteEngine)
    assert "OmniRoute" in engine.describe()


# ── Images: the reported bug ──────────────────────────────────────────────────

async def test_image_provider_gets_its_own_backend(fresh_targets, unsloth_box) -> None:
    """Chat on OmniRoute, images on an Unsloth box: the image catalog, load
    and generation all go to the image host, through Unsloth's endpoints."""
    assert (await fresh_targets.assign_provider("chat", "omniroute")).ok
    assert (await fresh_targets.assign_provider("image", unsloth_box)).ok

    backend = fresh_targets["image"].backend
    assert isinstance(backend, UnslothImageBackend)
    assert backend.endpoint.host == "gpu-box:8888"
    assert config.images.host == "gpu-box:8888"
    assert isinstance(engine, OmniRouteEngine)

    calls = []

    async def fake_request(endpoint, method, url, **kwargs):
        calls.append((method, url))
        return {"data": [{"id": "unsloth/FLUX.1-schnell-GGUF"}]}

    with patch("bananabot.models.model_backends._request", fake_request):
        assert await backend.list_available() == ["unsloth/FLUX.1-schnell-GGUF"]
        await backend.load("unsloth/FLUX.1-schnell-GGUF")
    assert calls == [
        ("GET", "http://gpu-box:8888/v1/models"),
        ("GET", "http://gpu-box:8888/v1/models"),  # the load checks it's an image model
        ("POST", "http://gpu-box:8888/api/inference/images/load"),
    ]


async def test_same_provider_as_chat_is_not_inheritance(fresh_targets) -> None:
    """Picking chat's own provider for images is a choice, not 'inherit':
    it shows as picked, and it stays put when chat moves."""
    await fresh_targets.assign_provider("chat", "openai")
    await fresh_targets.assign_provider("image", "openai")
    info = fresh_targets.info("image")
    assert info.selection == "openai" and info.inherited is False

    await fresh_targets.assign_provider("chat", "omniroute")
    assert fresh_targets["image"].endpoint.host == "api.openai.com"


async def test_switching_image_provider_drops_the_old_model(fresh_targets, unsloth_box) -> None:
    await fresh_targets.assign_provider("image", "openai")
    with patch.object(OpenAIImageBackend, "load", AsyncMock()):
        assert (await fresh_targets.select_model("image", "dall-e-3")).ok
    assert fresh_targets["image"].active == "dall-e-3"

    await fresh_targets.assign_provider("image", unsloth_box)
    assert fresh_targets["image"].active is None


async def test_a_provider_default_model_is_only_for_chat(fresh_targets) -> None:
    """OpenAI's default_model is gpt-4o, a chat model; images must not get it."""
    await fresh_targets.assign_provider("image", "openai")
    assert fresh_targets["image"].active is None
    await fresh_targets.assign_provider("chat", "openai")
    assert fresh_targets["chat"].active == "gpt-4o"


async def test_a_provider_that_cannot_serve_is_refused(fresh_targets) -> None:
    for kind in ("image", "embedding", "transcription", "speech"):
        ok, msg = await fresh_targets.assign_provider(kind, "anthropic")
        assert not ok and "can't serve" in msg
        assert fresh_targets.info(kind).selection != "anthropic"
    assert (await fresh_targets.assign_provider("chat", "anthropic")).ok


async def test_image_on_a_provider_that_cannot_draw(fresh_targets) -> None:
    """Inheriting from a chat provider that can't draw is still possible."""
    from bananabot.tools import image_tools

    await fresh_targets.assign_provider("chat", "anthropic")
    await fresh_targets.assign_provider("image", INHERIT)
    assert fresh_targets["image"].backend is None
    result = await image_tools.generate_image("a sloth")
    assert result.startswith("Error:") and "can't do it" in result


async def test_assign_provider_refreshes_the_catalog_before_returning(fresh_targets, monkeypatch) -> None:
    """The panel re-renders straight after; the new list has to be there."""
    from bananabot.models.model_cache import model_cache

    monkeypatch.undo()  # the real _refresh_catalogs
    monkeypatch.setattr(model_targets, "_reachability_note", AsyncMock(return_value=""))
    monkeypatch.setattr(OpenAIImageBackend, "list_available", AsyncMock(return_value=["gpt-image-1"]))
    monkeypatch.setattr(OpenAIImageBackend, "list_loaded", AsyncMock(return_value=[]))
    model_cache.invalidate("image")

    await fresh_targets.assign_provider("image", "openai")
    assert model_cache.get_cached_available_sync("image") == ["gpt-image-1"]


# ── Inheritance ───────────────────────────────────────────────────────────────

async def test_chat_switch_cascades_only_to_inheriting_targets(fresh_targets) -> None:
    await fresh_targets.assign_provider("image", "openai")
    await fresh_targets.assign_provider("embedding", INHERIT)

    with patch("bananabot.knowledge.rag.reset_embedding_client") as reset_embeddings:
        await fresh_targets.assign_provider("chat", "omniroute")

    assert config.embeddings is config.chat
    assert config.embeddings.host == "omniroute:20128"
    assert reset_embeddings.called
    assert config.images.host == "api.openai.com"


async def test_chat_cannot_inherit(fresh_targets) -> None:
    ok, _ = await fresh_targets.assign_provider("chat", INHERIT)
    assert not ok


async def test_unknown_provider_is_refused(fresh_targets) -> None:
    ok, msg = await fresh_targets.assign_provider("image", "nope")
    assert not ok and "not found" in msg


async def test_failed_chat_client_rolls_back(fresh_targets) -> None:
    before = config.chat
    with patch.object(OmniRouteEngine, "create_client", AsyncMock(side_effect=RuntimeError("boom"))):
        ok, msg = await fresh_targets.assign_provider("chat", "omniroute")
    assert not ok and "boom" in msg
    assert config.chat == before
    assert fresh_targets["chat"].binding == Binding()


# ── Engines and backends per target ───────────────────────────────────────────

async def test_switch_chat_to_omniroute_swaps_engine_and_client(fresh_targets) -> None:
    from bananabot.engines.llm_client import llm_client, set_llm_client

    # Start from another engine, so the assignment is a real switch whatever
    # an earlier test left behind.
    set_active_engine(get_engine("openai"))
    old_client = object()
    set_llm_client(old_client)
    close = AsyncMock()
    with patch.object(engine, "close_client", close):
        ok, _ = await fresh_targets.assign_provider("chat", "omniroute")
    assert ok
    close.assert_awaited_once_with(old_client)
    assert isinstance(engine, OmniRouteEngine)
    assert llm_client() is not old_client and llm_client() is not None
    assert isinstance(fresh_targets["chat"].backend, ChatBackend)
    assert fresh_targets["chat"].backend.is_router


async def test_chat_engine_swap_needs_no_discord_bot(fresh_targets) -> None:
    """`_swap_chat_engine` works on the process-wide client alone: the new one
    replaces the old, which is closed, and the capability refresh is scheduled
    on the running loop."""
    from bananabot.engines.llm_client import llm_client, set_llm_client

    old_client = object()
    set_llm_client(old_client)
    close = AsyncMock()
    with patch.object(engine, "close_client", close):
        await model_targets._swap_chat_engine()
    close.assert_awaited_once_with(old_client)
    assert llm_client() is not old_client and llm_client() is not None
    assert model_targets._background  # the refresh was scheduled
    for task in list(model_targets._background):
        task.cancel()
    await asyncio.gather(*model_targets._background, return_exceptions=True)


def test_backends_for_audio_and_embeddings(fresh_targets) -> None:
    for kind in ("embedding", "transcription", "speech"):
        assert isinstance(fresh_targets[kind].backend, CatalogBackend)
    assert isinstance(OpenAIEngine(), OpenAIEngine)  # chat engines no longer carry image slots
    assert not hasattr(OpenAIEngine, "generate_image")
    assert not hasattr(OpenAIEngine, "slots")


# ── Resolve: one rule for every target ────────────────────────────────────────

class _FakeBackend:
    reports_loaded = True
    is_router = False

    def __init__(self) -> None:
        self.loaded: list[str] = []
        self.available = ["first-model", "second-model"]
        self.loads: list[str] = []

    async def list_loaded(self, client=None):
        return list(self.loaded)

    async def list_available(self, client=None):
        return list(self.available)

    async def load(self, model, client=None):
        self.loads.append(model)
        self.loaded = [model]

    async def unload(self, model, client=None):
        self.loaded = []
        return None


@pytest.fixture(params=["chat", "image"])
def faked(request, fresh_targets, monkeypatch):
    fake = _FakeBackend()
    monkeypatch.setattr(model_targets.Target, "backend", property(lambda self: fake))
    return request.param, fake


async def test_resolve_prefers_what_is_loaded(faked, fresh_targets) -> None:
    kind, fake = faked
    fake.loaded = ["second-model"]
    assert await fresh_targets.resolve(kind) == "second-model"
    assert fake.loads == []


async def test_resolve_loads_the_first_when_empty(faked, fresh_targets) -> None:
    kind, fake = faked
    assert await fresh_targets.resolve(kind) == "first-model"
    assert fake.loads == ["first-model"]


async def test_no_choice_follows_the_server_and_is_never_saved(faked, fresh_targets, monkeypatch) -> None:
    kind, fake = faked
    saved = []
    monkeypatch.setattr(model_targets, "save_dict", lambda key, value: saved.append(value))
    fake.loaded = ["first-model"]
    assert await fresh_targets.resolve(kind) == "first-model"
    assert fresh_targets[kind].automatic and fresh_targets[kind].active == "first-model"
    fresh_targets._save()
    assert saved[-1] == {}
    fake.loaded = ["second-model"]
    assert await fresh_targets.resolve(kind) == "first-model"  # asked a moment ago
    monkeypatch.setattr(model_targets, "AUTOMATIC_RECHECK_SECONDS", 0)
    assert await fresh_targets.resolve(kind) == "second-model"
    fake.loaded = []  # unloaded when idle: the same one comes back
    assert await fresh_targets.resolve(kind) == "second-model" and fake.loads == ["second-model"]

    async def down(client=None):
        raise ConnectionError

    monkeypatch.setattr(fake, "list_loaded", down)
    assert await fresh_targets.resolve(kind) == "second-model"


async def test_a_routers_own_automatic_route_is_preferred(faked, fresh_targets) -> None:
    kind, fake = faked
    fake.loaded = ["a/model", "openrouter/auto"]
    assert await fresh_targets.resolve(kind) == "openrouter/auto"


async def test_going_back_to_automatic_unloads_nothing(faked, fresh_targets) -> None:
    kind, fake = faked
    await fresh_targets.select_model(kind, "second-model")
    assert not fresh_targets[kind].automatic
    ok, _ = fresh_targets.use_automatic(kind)
    assert ok and fresh_targets[kind].automatic and fake.loaded == ["second-model"]
    assert await fresh_targets.resolve(kind) == "second-model"
    ok, _ = fresh_targets.use_automatic("embedding")
    assert not ok


async def test_clear_model_unloads_and_empties(faked, fresh_targets) -> None:
    kind, fake = faked
    await fresh_targets.resolve(kind)
    ok, _ = await fresh_targets.clear_model(kind)
    assert ok
    assert fresh_targets[kind].active is None and fake.loaded == []


async def test_failed_select_changes_nothing(faked, fresh_targets) -> None:
    kind, fake = faked

    async def _boom(model, client=None):
        raise RuntimeError("no such model")

    fake.load = _boom
    ok, msg = await fresh_targets.select_model(kind, "ghost")
    assert not ok and "no such model" in msg
    assert fresh_targets[kind].active is None


# ── Providers deleted and edited ──────────────────────────────────────────────

async def test_deleting_a_provider_rebinds_its_targets(fresh_targets, unsloth_box) -> None:
    await fresh_targets.assign_provider("image", unsloth_box)
    delete_custom_provider(unsloth_box)
    await fresh_targets.on_provider_deleted(unsloth_box)
    assert fresh_targets["image"].binding == Binding()
    assert config.images.host != "gpu-box:8888"


async def test_editing_a_provider_reaches_its_targets(fresh_targets, unsloth_box) -> None:
    await fresh_targets.assign_provider("image", unsloth_box)
    save_custom_provider("unsloth_box2", "Unsloth box", "unsloth", "http://other-box:8888")
    delete_custom_provider(unsloth_box)
    await fresh_targets.on_provider_saved("unsloth_box2", previous_id=unsloth_box)
    try:
        assert fresh_targets["image"].binding.provider == "unsloth_box2"
        assert config.images.host == "other-box:8888"
    finally:
        delete_custom_provider("unsloth_box2")


async def test_reset_goes_back_to_the_boot_default(fresh_targets) -> None:
    await fresh_targets.assign_provider("image", "openai")
    await fresh_targets.reset("image")
    assert fresh_targets["image"].binding == Binding()
    assert fresh_targets.info("image").selection in (INHERIT, DEFAULT)


# ── Persistence and migration ─────────────────────────────────────────────────

async def test_bindings_persist_under_one_key(fresh_targets, tmp_path, monkeypatch) -> None:
    path = tmp_path / "config.json"
    monkeypatch.setenv("CONFIG_PATH", str(path))
    await fresh_targets.assign_provider("image", "openai")
    saved = json.loads(path.read_text())
    assert saved["model_targets"]["image"] == {"provider": "openai", "model": None}

    fresh_targets._bindings = {}
    fresh_targets.load()
    assert fresh_targets.info("image").selection == "openai"


# ── Probes ────────────────────────────────────────────────────────────────────

async def test_image_probe_uses_the_image_backend(fresh_targets) -> None:
    await fresh_targets.assign_provider("image", "openai")
    with patch.object(OpenAIImageBackend, "list_available", AsyncMock(return_value=["gpt-image-1"])):
        ok, msg = await model_targets.test_target("image")
    assert ok and "api.openai.com" in msg and "catalog: 1" in msg

    await fresh_targets.assign_provider("chat", "anthropic")
    await fresh_targets.assign_provider("image", INHERIT)
    ok, msg = await model_targets.test_target("image")
    assert not ok and "can't generate images" in msg


async def test_swap_waits_for_cancelled_operations_before_closing_the_old_client(fresh_targets) -> None:
    from types import SimpleNamespace

    from bananabot.pipeline import generation
    from bananabot.engines.llm_client import set_llm_client

    order: list[str] = []

    async def operation():
        try:
            await asyncio.sleep(60)
        finally:
            await asyncio.sleep(0.05)
            order.append("unwound")

    task = asyncio.ensure_future(operation())
    await asyncio.sleep(0)
    set_llm_client(object())
    close = AsyncMock(side_effect=lambda c: order.append("closed"))
    with patch.dict(generation.active_ops, {"k": SimpleNamespace(stream=None, task=task)}, clear=True), \
         patch.object(engine, "close_client", close):
        await model_targets._swap_chat_engine()
    assert order == ["unwound", "closed"]
    for t in list(model_targets._background):
        t.cancel()
    await asyncio.gather(*model_targets._background, return_exceptions=True)


async def test_a_stale_capability_report_does_not_replace_the_new_engines(fresh_targets) -> None:
    from bananabot.models import model_state

    old, new = get_engine("openai"), get_engine("omniroute")
    gate = asyncio.Event()

    async def slow_discovery(client):
        await gate.wait()
        return {"old-model": True}

    old.discover_model_vision = slow_discovery  # type: ignore[method-assign]
    set_active_engine(old)
    refresh = asyncio.ensure_future(old.refresh_model_capabilities(object()))
    await asyncio.sleep(0)
    model_state.set_model_vision({"new-model": True})
    set_active_engine(new)  # the chat engine was switched meanwhile
    gate.set()
    await refresh
    assert model_state._reported_vision == {"new-model": True}
