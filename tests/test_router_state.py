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
from bananabot.ninerouter_engine import NineRouterEngine
from bananabot.openai_engine import OpenAIEngine
from bananabot.router_state import (
    _KEY,
    _apply_persisted,
    reset_router,
    switch_router,
)


@pytest.fixture(autouse=True)
def clean_router_state():
    """Ensure clean config.chat and state between tests."""
    original_chat = config.chat
    original_images = config.images
    original_engine = get_engine("openai")

    # Establish clean baseline
    config.chat = Endpoint(engine="openai", host="localhost:1234", scheme="http", api_key="lm-studio")
    config.images = config.chat
    set_active_engine(original_engine)

    yield

    config.chat = original_chat
    config.images = original_images
    set_active_engine(original_engine)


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
        assert config.chat.host == "localhost:20128"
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
