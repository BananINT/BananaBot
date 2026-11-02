"""
Tests for ModelCatalogCache: in-memory caching, stale-while-revalidate,
multi-token search ranking, and router provider grouping.
"""
from __future__ import annotations

import asyncio
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from bananabot.model_cache import ModelCatalogCache


def _serving(backend=None, active=None):
    """Point the cache at a fake target: its backend and active model."""
    return patch.multiple(
        ModelCatalogCache,
        _backend=staticmethod(lambda kind: backend),
        _active=staticmethod(lambda kind: active),
    )


def _backend(*, is_router=False, reports_loaded=False, available=None, loaded=None):
    backend = MagicMock()
    backend.is_router = is_router
    backend.reports_loaded = reports_loaded
    backend.list_available = AsyncMock(return_value=available or [])
    backend.list_loaded = AsyncMock(return_value=loaded or [])
    return backend


@pytest.fixture
def test_cache():
    return ModelCatalogCache(available_ttl=10.0, loaded_ttl=5.0)


@pytest.mark.asyncio
async def test_cache_stale_while_revalidate(test_cache):
    """Stale-while-revalidate returns cached results immediately and updates in background."""
    slot_mock = _backend(available=["model-v1", "model-v2"], loaded=["model-v1"])

    with _serving(slot_mock):
        # 1. Cold fetch
        res1 = await test_cache.get_available_models("chat")
        assert res1 == ["model-v1", "model-v2"]
        assert slot_mock.list_available.call_count == 1

        # 2. Within TTL: returns cached directly without calling list_available again
        res2 = await test_cache.get_available_models("chat")
        assert res2 == ["model-v1", "model-v2"]
        assert slot_mock.list_available.call_count == 1

        # 3. Simulate cache expiration
        timestamp, models = test_cache._available_cache["chat"]
        test_cache._available_cache["chat"] = (timestamp - 20.0, models)

        # Update slot mock return value
        slot_mock.list_available.return_value = ["model-v1", "model-v2", "model-v3"]

        # Call again: should return stale ["model-v1", "model-v2"] immediately, but schedule background fetch
        res3 = await test_cache.get_available_models("chat")
        assert res3 == ["model-v1", "model-v2"]

        # Wait for background task to complete
        await asyncio.sleep(0.05)
        assert slot_mock.list_available.call_count == 2
        # Now cache is updated
        assert test_cache._available_cache["chat"][1] == ["model-v1", "model-v2", "model-v3"]


@pytest.mark.asyncio
async def test_search_models_multi_token_and_ranking(test_cache):
    """Multi-token search matches across terms and ranks active/loaded models first."""
    models = [
        "anthropic/claude-3-7-sonnet",
        "anthropic/claude-3-5-haiku",
        "openai/gpt-4o",
        "openai/gpt-4o-mini",
        "ollama/qwen2.5-coder:32b",
        "ollama/deepseek-r1:14b",
    ]

    test_cache._available_cache["chat"] = (1e9, models)
    test_cache._loaded_cache["chat"] = (1e9, ["anthropic/claude-3-7-sonnet"])

    with _serving(_backend(), active="anthropic/claude-3-7-sonnet"):
        # 1. Empty query returns active model top, loaded next
        empty_res = await test_cache.search_models("chat", query="", active_model="anthropic/claude-3-7-sonnet")
        labels = [item[0] for item in empty_res]
        values = [item[1] for item in empty_res]
        assert values[0] == "anthropic/claude-3-7-sonnet"
        assert "⭐ active" in labels[0]

        # 2. Multi-token query: 'claude sonnet'
        multi_res = await test_cache.search_models("chat", query="claude sonnet")
        assert len(multi_res) == 1
        assert multi_res[0][1] == "anthropic/claude-3-7-sonnet"

        # 3. Partial query: 'qwen coder'
        qwen_res = await test_cache.search_models("chat", query="coder qwen")
        assert len(qwen_res) == 1
        assert qwen_res[0][1] == "ollama/qwen2.5-coder:32b"


@pytest.mark.asyncio
async def test_search_models_truncation(test_cache):
    """Both label and value are safely kept under 100 characters."""
    very_long_name = "provider/" + "a" * 120
    test_cache._available_cache["chat"] = (1e9, [very_long_name])
    test_cache._loaded_cache["chat"] = (1e9, [])

    with _serving(_backend()):
        res = await test_cache.search_models("chat", query="")
        assert len(res) == 1
        label, value = res[0]
        assert len(label) <= 100
        assert len(value) <= 100


def test_get_model_groups_router_partitioning(test_cache):
    """Partitions router catalog by provider prefix and populates active/loaded group."""
    models = [
        "anthropic/claude-3-7-sonnet",
        "anthropic/claude-3-5-sonnet",
        "openai/gpt-4o",
        "openai/gpt-4o-mini",
        "ollama/qwen2.5-coder:32b",
        "smart-coder-combo",
    ]
    test_cache._available_cache["chat"] = (1e9, models)
    test_cache._loaded_cache["chat"] = (1e9, ["openai/gpt-4o"])

    active = "anthropic/claude-3-7-sonnet"

    with _serving(_backend(is_router=True), active=active):
        groups = test_cache.get_model_groups("chat")

        assert "⭐ Active Route" in groups
        assert "anthropic/claude-3-7-sonnet" in groups["⭐ Active Route"]
        assert "openai/gpt-4o" not in groups["⭐ Active Route"]

        assert "anthropic" in groups
        assert len(groups["anthropic"]) == 2
        assert "anthropic/claude-3-7-sonnet" in groups["anthropic"]
        assert "anthropic/claude-3-5-sonnet" in groups["anthropic"]

        assert "openai" in groups
        assert len(groups["openai"]) == 2

        assert "ollama" in groups
        assert len(groups["ollama"]) == 1

        assert "combos / custom" in groups
        assert "smart-coder-combo" in groups["combos / custom"]

    # When engine is not a router and reports loaded status:
    with _serving(_backend(reports_loaded=True), active=active):
        groups_loaded = test_cache.get_model_groups("chat")
        assert "⭐ Active & Loaded" in groups_loaded
        assert "anthropic/claude-3-7-sonnet" in groups_loaded["⭐ Active & Loaded"]
        assert "openai/gpt-4o" in groups_loaded["⭐ Active & Loaded"]


def test_cache_invalidate(test_cache):
    """Invalidate clears cached entries."""
    test_cache._available_cache["chat"] = (1e9, ["m1"])
    test_cache._loaded_cache["chat"] = (1e9, ["m1"])
    test_cache._available_cache["image"] = (1e9, ["flux"])

    test_cache.invalidate("chat")
    assert "chat" not in test_cache._available_cache
    assert "image" in test_cache._available_cache

    test_cache.invalidate()
    assert len(test_cache._available_cache) == 0


@pytest.mark.asyncio
async def test_fetch_started_before_invalidate_is_discarded(test_cache):
    """A slow listing of the provider an admin just left must not land on
    top of the new provider's catalog."""
    gate = asyncio.Event()

    async def slow_old_listing(client=None):
        await gate.wait()
        return ["old-provider-model"]

    old = _backend()
    old.list_available = slow_old_listing
    with _serving(old):
        stale = asyncio.create_task(test_cache._fetch_available("image"))
        await asyncio.sleep(0)
        test_cache.invalidate("image")
        test_cache._available_cache["image"] = (1e9, ["new-provider-model"])
        gate.set()
        assert await stale == ["old-provider-model"]
    assert test_cache._available_cache["image"][1] == ["new-provider-model"]


@pytest.mark.asyncio
async def test_refresh_fills_the_cache_for_a_render(test_cache):
    with _serving(_backend(available=["flux-dev"], loaded=["flux-dev"])):
        assert not test_cache.has_cached("image")
        assert await test_cache.refresh("image") == ["flux-dev"]
        assert test_cache.get_cached_available_sync("image") == ["flux-dev"]


@pytest.mark.asyncio
async def test_admin_cog_model_autocomplete():
    """AdminCog.model_autocomplete calls model_cache.search_models and returns app_commands.Choice."""
    from bananabot.cogs.admin import AdminCog

    bot = MagicMock()
    cog = AdminCog(bot)

    interaction = MagicMock()
    interaction.user.id = 1
    interaction.namespace.slot = "chat"

    with patch("bananabot.cogs.admin.is_admin", return_value=True), \
         patch("bananabot.model_cache.model_cache.search_models", new_callable=AsyncMock) as mock_search:
        mock_search.return_value = [("⭐ Active: gpt-4o", "openai/gpt-4o")]
        choices = await cog.model_autocomplete(interaction, current="gpt")
        assert len(choices) == 1
        assert choices[0].name == "⭐ Active: gpt-4o"
        assert choices[0].value == "openai/gpt-4o"

