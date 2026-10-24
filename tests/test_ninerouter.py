"""
Tests for NineRouterEngine and 9Router integration.
"""
from __future__ import annotations

import os
from unittest.mock import AsyncMock, patch

import pytest

os.environ.setdefault("DISCORD_TOKEN", "x")
os.environ.setdefault("ADMIN_USER_ID", "1")

from bananabot.config import config
from bananabot.engines import _ENGINES, get_engine
from bananabot.engines.ninerouter_engine import NineRouterEngine
from bananabot.engines.openai_engine import OpenAIEngine


def test_ninerouter_engine_registration() -> None:
    """Both '9router' and 'ninerouter' resolve to NineRouterEngine."""
    assert "9router" in _ENGINES
    assert "ninerouter" in _ENGINES

    engine1 = get_engine("9router")
    assert isinstance(engine1, NineRouterEngine)

    engine2 = get_engine("ninerouter")
    assert isinstance(engine2, NineRouterEngine)


def test_ninerouter_presentation() -> None:
    engine = NineRouterEngine()
    desc = engine.describe()
    assert "9Router Gateway" in desc
    assert config.chat.base_url in desc

    hint = engine.connection_error_hint()
    assert "9Router" in hint
    assert "dashboard" in hint.lower()
    assert "20128" in hint


def test_ninerouter_dashboard_url() -> None:
    engine = NineRouterEngine()
    url = engine.dashboard_url
    assert url.endswith("/dashboard")
    assert "20129" in url or "1234" in url  # depends on test env config.chat.host

    with patch("bananabot.engines.ninerouter_engine.config") as mock_config:
        mock_config.chat.root_url = "http://9router:20128"
        assert engine.dashboard_url == "http://localhost:20129/dashboard"

        mock_config.chat.root_url = "http://localhost:30000"
        assert engine.dashboard_url == "http://localhost:30000/dashboard"


@pytest.mark.asyncio
async def test_ninerouter_load_model_without_dummy_tokens() -> None:
    """load_model should verify model catalog without sending dummy completions."""
    engine = NineRouterEngine()
    mock_client = AsyncMock()

    with patch.object(engine, "list_available_models", new_callable=AsyncMock) as mock_list:
        mock_list.return_value = ["claude-3-7-sonnet", "gpt-4o", "deepseek-chat"]
        
        # When model is in catalog, loads quietly
        await engine.load_model(mock_client, "claude-3-7-sonnet")
        mock_list.assert_awaited_once_with(mock_client)


@pytest.mark.asyncio
async def test_ninerouter_unload_model() -> None:
    engine = NineRouterEngine()
    msg = await engine.unload_model(None, "claude-3-7-sonnet")
    assert msg is not None
    assert "claude-3-7-sonnet" in msg
    assert "9Router" in msg


@pytest.mark.asyncio
async def test_ninerouter_vision_discovery() -> None:
    """Identifies vision models across provider prefixes and families."""
    engine = NineRouterEngine()
    models = [
        "anthropic/claude-3-7-sonnet",
        "openai/gpt-4o",
        "deepseek/deepseek-chat",
        "google/gemini-2.5-flash",
        "meta/llama-3.3-70b-instruct",
        "qwen/qwen2.5-vl-72b",
    ]

    with patch("bananabot.engines.ninerouter_engine.list_openai_models", new_callable=AsyncMock) as mock_list:
        mock_list.return_value = models
        vision_models = await engine.discover_vision_models(None)

        assert "anthropic/claude-3-7-sonnet" in vision_models
        assert "openai/gpt-4o" in vision_models
        assert "google/gemini-2.5-flash" in vision_models
        assert "qwen/qwen2.5-vl-72b" in vision_models
        assert "deepseek/deepseek-chat" not in vision_models
        assert "meta/llama-3.3-70b-instruct" not in vision_models


@pytest.mark.asyncio
async def test_openai_engine_suggests_9router_on_port_20128(monkeypatch) -> None:
    """OpenAIEngine notices when host is on port 20128 and suggests 9Router."""
    engine = OpenAIEngine()
    
    with patch("bananabot.engines.openai_engine.config") as mock_config, \
         patch("bananabot.engines.openai_engine.log") as mock_log:
        mock_config.chat.host = "localhost:20128"
        mock_config.chat.base_url = "http://localhost:20128/v1"

        await engine._suggest_9router_engine()

        mock_log.info.assert_called_once()
        log_msg = mock_log.info.call_args[0][0]
        assert "9Router" in log_msg
        assert "INFERENCE_ENGINE=9router" in log_msg
