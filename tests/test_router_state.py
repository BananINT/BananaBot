"""
Tests for router_state and dynamic inference engine / router switching.
"""
from __future__ import annotations

import os
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

os.environ.setdefault("DISCORD_TOKEN", "x")
os.environ.setdefault("ADMIN_USER_ID", "1")

from bananabot.config import Endpoint, config
from bananabot.engines import _EngineProxy, engine, get_engine, set_active_engine
from bananabot.engines.ninerouter_engine import NineRouterEngine
from bananabot.engines.omniroute_engine import OmniRouteEngine
from bananabot.engines.openai_engine import OpenAIEngine
from bananabot.router_state import (
    _KEY,
    _PROVIDERS_KEY,
    _apply_persisted,
    ENGINE_DEFAULTS,
    get_provider_info,
    is_target_inherited,
    reset_provider,
    reset_router,
    set_persisted_model,
    switch_provider,
    switch_router,
    test_provider as run_test_provider,
)


@pytest.fixture(autouse=True)
def clean_router_state(monkeypatch):
    """Ensure clean config.chat and state between tests."""
    for prefix in ("INFERENCE", "EMBEDDING", "IMAGE"):
        for suffix in ("ENGINE", "HOST", "API_KEY", "MODEL"):
            monkeypatch.delenv(f"{prefix}_{suffix}", raising=False)
    monkeypatch.delenv("MODEL", raising=False)

    original_chat = config.chat
    original_images = config.images
    original_embeddings = config.embeddings
    original_model = config.model
    original_embedding_model = config.embedding_model
    original_engine = get_engine("openai")
    original_image_slot = engine.slots["image"].active if "image" in engine.slots else None

    # Establish clean baseline
    config.chat = Endpoint(engine="openai", host="localhost:1234", scheme="http", api_key="lm-studio")
    config.images = config.chat
    config.embeddings = config.chat
    config.model = None
    config.embedding_model = None
    set_active_engine(original_engine)
    if "chat" in engine.slots:
        engine.slots["chat"].set_active(None)
    if "image" in engine.slots:
        engine.slots["image"].set_active(None)

    yield

    config.chat = original_chat
    config.images = original_images
    config.embeddings = original_embeddings
    config.model = original_model
    config.embedding_model = original_embedding_model
    set_active_engine(original_engine)
    if "chat" in engine.slots:
        engine.slots["chat"].set_active(original_model)
    if "image" in engine.slots:
        engine.slots["image"].set_active(original_image_slot)


def test_engine_proxy_delegation() -> None:
    """The engine proxy forwards calls and preserves type identity."""
    assert isinstance(engine, _EngineProxy)
    assert isinstance(engine, OpenAIEngine)
    assert "OpenAI" in engine.describe()

    # Switch to 9router
    ninerouter = get_engine("9router")
    set_active_engine(ninerouter)

    assert isinstance(engine, NineRouterEngine)
    assert "9Router" in engine.describe()
    assert hasattr(engine, "dashboard_url")


@pytest.mark.asyncio
async def test_switch_router_updates_config_and_persists() -> None:
    """switch_router updates config.chat, replaces engine, and saves to config.json."""
    mock_bot = MagicMock()
    mock_bot.client = AsyncMock()
    mock_bot.loop.create_task = MagicMock()

    with patch("bananabot.router_state.save_dict") as mock_save, \
         patch.object(NineRouterEngine, "create_client", new_callable=AsyncMock) as mock_create_client, \
         patch.object(NineRouterEngine, "is_reachable", new_callable=AsyncMock) as mock_reachable, \
         patch.object(NineRouterEngine, "refresh_model_capabilities", new_callable=AsyncMock):
        
        mock_client = AsyncMock()
        mock_create_client.return_value = mock_client
        mock_reachable.return_value = True

        success, msg = await switch_router(
            mock_bot,
            engine_name="9router",
            host="http://localhost:20128",
            api_key="9router",
        )

        assert success is True
        assert "9Router Gateway" in msg
        assert config.chat.engine == "9router"
        assert config.chat.host == "localhost:20128"
        assert config.chat.scheme == "http"
        assert config.chat.api_key == "9router"

        # Check proxy is now NineRouterEngine
        assert isinstance(engine, NineRouterEngine)

        # Check bot.client was updated
        assert mock_bot.client is mock_client

        # Check persistence
        mock_save.assert_called_once_with(_KEY, {
            "engine": "9router",
            "host": "localhost:20128",
            "scheme": "http",
            "api_key": "9router",
        })


@pytest.mark.asyncio
async def test_switch_router_to_omniroute() -> None:
    """switch_router cleanly handles switching to OmniRoute."""
    mock_bot = MagicMock()
    mock_bot.client = AsyncMock()
    mock_bot.loop.create_task = MagicMock()

    with patch("bananabot.router_state.save_dict") as mock_save, \
         patch.object(OmniRouteEngine, "create_client", new_callable=AsyncMock) as mock_create_client, \
         patch.object(OmniRouteEngine, "is_reachable", new_callable=AsyncMock) as mock_reachable, \
         patch.object(OmniRouteEngine, "refresh_model_capabilities", new_callable=AsyncMock):

        mock_client = AsyncMock()
        mock_create_client.return_value = mock_client
        mock_reachable.return_value = True

        success, msg = await switch_router(
            mock_bot,
            engine_name="omniroute",
            host="http://localhost:20128",
            api_key="omniroute",
        )

        assert success is True
        assert "OmniRoute Gateway" in msg
        assert config.chat.engine == "omniroute"
        assert config.chat.host == "localhost:20128"
        assert config.chat.scheme == "http"
        assert config.chat.api_key == "omniroute"

        assert isinstance(engine, OmniRouteEngine)
        assert mock_bot.client is mock_client

        mock_save.assert_called_once_with(_KEY, {
            "engine": "omniroute",
            "host": "localhost:20128",
            "scheme": "http",
            "api_key": "omniroute",
        })


@pytest.mark.asyncio
async def test_switch_router_engine_defaults() -> None:
    """Switching engine without specifying host adopts default host and key for that engine."""
    mock_bot = MagicMock()
    mock_bot.client = None
    mock_bot.loop = None

    with patch("bananabot.router_state.save_dict"), \
         patch.object(NineRouterEngine, "create_client", new_callable=AsyncMock), \
         patch.object(NineRouterEngine, "is_reachable", new_callable=AsyncMock) as mock_reachable:
        
        mock_reachable.return_value = True
        success, _ = await switch_router(mock_bot, engine_name="9router")

        assert success is True
        assert config.chat.engine == "9router"
        assert config.chat.host == "9router:20128"
        assert config.chat.api_key == "9router"


@pytest.mark.asyncio
async def test_switch_router_invalid_engine() -> None:
    """Invalid engine name is rejected with a clear error."""
    success, err = await switch_router(None, engine_name="nonexistent_engine")
    assert success is False
    assert "Unknown engine" in err


@pytest.mark.asyncio
async def test_reset_router_reverts_to_env() -> None:
    """reset_router restores original env endpoint and removes config.json override."""
    mock_bot = MagicMock()
    mock_bot.client = AsyncMock()
    mock_bot.loop = None

    # First switch away
    with patch("bananabot.router_state.save_dict"), \
         patch.object(NineRouterEngine, "create_client", new_callable=AsyncMock), \
         patch.object(NineRouterEngine, "is_reachable", new_callable=AsyncMock) as mock_reachable:
        mock_reachable.return_value = True
        await switch_router(mock_bot, engine_name="9router", host="http://localhost:20128")

    assert config.chat.engine == "9router"

    # Reset
    with patch("bananabot.router_state.load_dict") as mock_load, \
         patch("bananabot.router_state.save_dict") as mock_save, \
         patch.object(OpenAIEngine, "create_client", new_callable=AsyncMock), \
         patch.object(OpenAIEngine, "is_reachable", new_callable=AsyncMock) as mock_reachable, \
         patch.object(OpenAIEngine, "refresh_model_capabilities", new_callable=AsyncMock):
        
        mock_load.return_value = {"engine": "9router"}
        mock_reachable.return_value = True

        success, msg = await reset_router(mock_bot)
        assert success is True
        assert "Reverted router to `.env` default" in msg
        assert config.chat.engine == "openai"
        mock_save.assert_called_with(_KEY, {})


def test_apply_persisted_at_startup() -> None:
    """_apply_persisted overlays saved JSON configuration onto config.chat."""
    saved_state = {
        "engine": "9router",
        "host": "localhost:20128",
        "scheme": "http",
        "api_key": "9router",
    }
    with patch("bananabot.router_state.load_dict", return_value=saved_state):
        _apply_persisted()
        assert config.chat.engine == "9router"
        assert config.chat.host == "localhost:20128"
        assert isinstance(engine, NineRouterEngine)


@pytest.mark.asyncio
async def test_switch_provider_image_dedicated_and_inherit() -> None:
    """Image target can switch to dedicated endpoint and revert to inheriting from Chat."""
    mock_bot = MagicMock()
    assert is_target_inherited("image") is True

    with patch("bananabot.router_state.save_dict"), \
         patch("bananabot.router_state.save_persisted_model"):
        success, msg = await switch_provider(
            mock_bot,
            target="image",
            engine_name="openai",
            host="http://image-node:9000",
            api_key="img-key",
            model="flux-schnell",
        )
        assert success is True
        assert "image-node:9000" in msg
        assert config.images.host == "image-node:9000"
        assert config.images.api_key == "img-key"
        assert is_target_inherited("image") is False
        assert "image" in engine.slots and engine.slots["image"].active == "flux-schnell"

        # Now revert image to inherit from chat
        success, msg = await switch_provider(mock_bot, target="image", inherit=True)
        assert success is True
        assert "Inherit from Chat" in msg
        assert is_target_inherited("image") is True
        assert config.images == config.chat


@pytest.mark.asyncio
async def test_switch_provider_embedding_dedicated_and_inherit() -> None:
    """Embedding target can switch to dedicated endpoint and reset client."""
    mock_bot = MagicMock()
    assert is_target_inherited("embedding") is True

    with patch("bananabot.router_state.save_dict"), \
         patch("bananabot.router_state.save_persisted_model"), \
         patch("bananabot.rag.reset_embedding_client") as mock_reset:
        success, msg = await switch_provider(
            mock_bot,
            target="embedding",
            engine_name="openai",
            host="http://embed-node:9001",
            api_key="embed-key",
            model="text-embedding-3-small",
        )
        assert success is True
        assert "embed-node:9001" in msg
        assert config.embeddings.host == "embed-node:9001"
        assert config.embedding_model == "text-embedding-3-small"
        assert is_target_inherited("embedding") is False
        assert mock_reset.called

        # Switch back to inherit
        success, msg = await switch_provider(mock_bot, target="embedding", inherit=True)
        assert success is True
        assert "Inherit from Chat" in msg
        assert is_target_inherited("embedding") is True
        assert config.embeddings == config.chat


@pytest.mark.asyncio
async def test_switch_provider_embedding_llamacpp() -> None:
    """Switching embedding target to llamacpp applies defaults and embeddinggemma-2 model."""
    mock_bot = MagicMock()
    with patch("bananabot.router_state.save_dict"), \
         patch("bananabot.router_state.save_persisted_model"), \
         patch("bananabot.rag.reset_embedding_client"):
        success, msg = await switch_provider(
            mock_bot,
            target="embedding",
            engine_name="llamacpp",
            model="embeddinggemma-2",
        )
        assert success is True
        assert config.embeddings.engine == "llamacpp"
        assert config.embedding_model == "embeddinggemma-2"
        assert "8080" in config.embeddings.host or "8081" in config.embeddings.host


@pytest.mark.asyncio
async def test_cascading_inheritance_from_chat() -> None:
    """When secondary targets inherit from Chat, updating Chat cascades to them.
    When a target is dedicated, updating Chat does not alter it."""
    mock_bot = MagicMock()
    mock_bot.client = AsyncMock()
    mock_bot.loop = None

    # Initially both inherit
    assert is_target_inherited("image") is True
    assert is_target_inherited("embedding") is True

    with patch("bananabot.router_state.save_dict"), \
         patch.object(NineRouterEngine, "create_client", new_callable=AsyncMock), \
         patch.object(NineRouterEngine, "is_reachable", new_callable=AsyncMock) as mock_reach:
        mock_reach.return_value = True
        await switch_provider(mock_bot, "chat", engine_name="9router", host="http://localhost:20128")

        assert config.chat.engine == "9router"
        assert config.images.engine == "9router"
        assert config.embeddings.engine == "9router"

    # Now make image dedicated
    with patch("bananabot.router_state.save_dict"), \
         patch("bananabot.router_state.save_persisted_model"):
        await switch_provider(mock_bot, "image", host="http://dedicated-image:8888")
        assert is_target_inherited("image") is False

    # Switch chat back to openai
    with patch("bananabot.router_state.save_dict"), \
         patch.object(OpenAIEngine, "create_client", new_callable=AsyncMock), \
         patch.object(OpenAIEngine, "is_reachable", new_callable=AsyncMock) as mock_reach:
        mock_reach.return_value = True
        await switch_provider(mock_bot, "chat", engine_name="openai", host="http://localhost:1234")

        assert config.chat.engine == "openai"
        assert config.embeddings.engine == "openai"  # cascaded
        assert config.images.host == "dedicated-image:8888"  # isolated


@pytest.mark.asyncio
async def test_reset_provider_image_and_embedding() -> None:
    """reset_provider restores defaults / inheritance for image and embedding."""
    mock_bot = MagicMock()
    with patch("bananabot.router_state.save_dict"), \
         patch("bananabot.router_state.save_persisted_model"):
        # Set both dedicated
        await switch_provider(mock_bot, "image", host="http://dedicated-image:8888")
        await switch_provider(mock_bot, "embedding", host="http://dedicated-embed:8888")
        assert is_target_inherited("image") is False
        assert is_target_inherited("embedding") is False

        # Reset image
        success, msg = await reset_provider(mock_bot, "image")
        assert success is True
        assert is_target_inherited("image") is True

        # Reset embedding
        success, msg = await reset_provider(mock_bot, "embedding")
        assert success is True
        assert is_target_inherited("embedding") is True


def test_engine_defaults_use_container_hosts() -> None:
    """ENGINE_DEFAULTS point to container service names."""
    assert ENGINE_DEFAULTS["omniroute"][0] == "omniroute:20128"
    assert ENGINE_DEFAULTS["omnirouter"][0] == "omniroute:20128"
    assert ENGINE_DEFAULTS["9router"][0] == "9router:20128"
    assert ENGINE_DEFAULTS["ninerouter"][0] == "9router:20128"
    assert ENGINE_DEFAULTS["llamacpp"][0] == "llamacpp:8080"


def test_get_provider_info() -> None:
    """get_provider_info returns formatted diagnostics for each target."""
    chat_info = get_provider_info("chat")
    assert chat_info["target"] == "chat"
    assert chat_info["is_inherited"] is False
    assert "host" in chat_info

    # Verify dashboard_url gating
    with patch("bananabot.router_state.config") as mock_config:
        mock_config.chat = MagicMock(engine="openai", host="api.openai.com", scheme="https", root_url="https://api.openai.com", base_url="https://api.openai.com/v1", api_key="")
        mock_config.model = None
        info_openai = get_provider_info("chat")
        assert info_openai["dashboard_url"] is None

        mock_config.chat = MagicMock(engine="llamacpp", host="llamacpp:8080", scheme="http", root_url="http://llamacpp:8080", base_url="http://llamacpp:8080/v1", api_key="")
        info_llamacpp = get_provider_info("chat")
        assert info_llamacpp["dashboard_url"] is None

    img_info = get_provider_info("image")
    assert img_info["target"] == "image"
    assert img_info["is_inherited"] is True

    emb_info = get_provider_info("embedding")
    assert emb_info["target"] == "embedding"
    assert emb_info["is_inherited"] is True

    with pytest.raises(ValueError, match="Unknown generation target"):
        get_provider_info("unknown")


def test_set_persisted_model_and_apply_persisted() -> None:
    """set_persisted_model updates slots and config; _apply_persisted restores across restarts."""
    with patch("bananabot.router_state.save_persisted_model") as mock_save:
        set_persisted_model("chat", "model-chat-1")
        assert config.model == "model-chat-1"
        assert engine.slots["chat"].active == "model-chat-1"
        mock_save.assert_called_with("chat", "model-chat-1")

        set_persisted_model("image", "model-image-1")
        assert engine.slots["image"].active == "model-image-1"
        mock_save.assert_called_with("image", "model-image-1")

        set_persisted_model("embedding", "model-embed-1")
        assert config.embedding_model == "model-embed-1"
        mock_save.assert_called_with("embedding", "model-embed-1")

    # Simulate restart with persisted models and endpoints
    saved_providers = {
        "image": {
            "inherit": False,
            "engine": "openai",
            "host": "img-host:5555",
            "scheme": "http",
            "api_key": "img-key",
            "model": "persisted-img-model",
        },
        "embedding": {
            "inherit": False,
            "engine": "openai",
            "host": "emb-host:6666",
            "scheme": "http",
            "api_key": "emb-key",
            "model": "persisted-emb-model",
        },
    }
    with patch("bananabot.router_state.load_dict") as mock_load, \
         patch("bananabot.router_state.load_persisted_model") as mock_load_model:
        def fake_load_dict(key: str):
            if key == _PROVIDERS_KEY:
                return saved_providers
            return {}

        def fake_load_model(slot: str):
            if slot == "chat":
                return "persisted-chat-model"
            if slot == "image":
                return "persisted-img-model"
            if slot == "embedding":
                return "persisted-emb-model"
            return None

        mock_load.side_effect = fake_load_dict
        mock_load_model.side_effect = fake_load_model

        _apply_persisted()

        assert config.model == "persisted-chat-model"
        assert engine.slots["chat"].active == "persisted-chat-model"
        assert engine.slots["image"].active == "persisted-img-model"
        assert config.embedding_model == "persisted-emb-model"
        assert config.images.host == "img-host:5555"
        assert config.embeddings.host == "emb-host:6666"


@pytest.mark.asyncio
async def test_provider_diagnostic_probes() -> None:
    """test_provider executes reachability and probe tests for each target."""
    # Chat probe
    from bananabot.engines import GenerationResult
    with (
        patch.object(engine, "is_reachable", new_callable=AsyncMock) as mock_reach,
        patch.object(engine, "generate_response", new_callable=AsyncMock) as mock_gen,
    ):
        mock_reach.return_value = True
        engine.slots["chat"].set_active("test-model")
        mock_gen.return_value = GenerationResult(
            reply="PONG",
            model="test-model",
            used_vision=False,
            token_count=2,
            tokens_per_second=25.0,
            reasoning=None,
            tool_events=[],
            finish_reason="stop",
        )
        ok, msg = await run_test_provider(target="chat")
        assert ok is True
        assert "test-model" in msg

    # Image probe
    with patch("httpx.AsyncClient.get", new_callable=AsyncMock) as mock_get:
        mock_resp = MagicMock()
        mock_resp.status_code = 200
        mock_get.return_value = mock_resp

        ok, msg = await run_test_provider(target="image")
        assert ok is True
        assert "reachable" in msg.lower()

    # Embedding probe
    with patch("bananabot.rag.test_embedding_probe", new_callable=AsyncMock) as mock_probe:
        mock_probe.return_value = (True, "Live vector generated (dim=1536, latency=35ms)")
        ok, msg = await run_test_provider(target="embedding")
        assert ok is True
        assert "dim=1536" in msg
