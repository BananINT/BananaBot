"""
Tests for OmniRouteEngine and OmniRoute integration.
"""
from __future__ import annotations

import os
from unittest.mock import AsyncMock, patch

import pytest

os.environ.setdefault("DISCORD_TOKEN", "x")
os.environ.setdefault("ADMIN_USER_ID", "1")

from bananabot.config import config
from bananabot.engines import _ENGINES, get_engine
from bananabot.engines.omniroute_engine import OmniRouteEngine
from bananabot.engines.openai_engine import OpenAIEngine


def test_omniroute_engine_registration() -> None:
    """'omniroute' resolves to OmniRouteEngine in _ENGINES."""
    assert "omniroute" in _ENGINES

    engine = get_engine("omniroute")
    assert isinstance(engine, OmniRouteEngine)


def test_omniroute_presentation() -> None:
    engine = OmniRouteEngine()
    desc = engine.describe()
    assert "OmniRoute Gateway" in desc
    assert config.chat.base_url in desc

    hint = engine.connection_error_hint()
    assert "OmniRoute" in hint
    assert "dashboard" in hint.lower()
    assert "20128" in hint


def test_omniroute_dashboard_url() -> None:
    engine = OmniRouteEngine()
    url = engine.dashboard_url
    assert "20128" in url or "1234" in url  # depends on test env config.chat.host

    with patch("bananabot.engines.omniroute_engine.config") as mock_config:
        mock_config.chat.root_url = "http://omniroute:20128"
        assert engine.dashboard_url == "http://localhost:20128"

        mock_config.chat.root_url = "http://localhost:30000"
        assert engine.dashboard_url == "http://localhost:30000"


@pytest.mark.asyncio
async def test_omniroute_load_model_without_dummy_tokens() -> None:
    """load_model should verify model catalog without sending dummy completions."""
    engine = OmniRouteEngine()
    mock_client = AsyncMock()

    with patch.object(engine, "list_available_models", new_callable=AsyncMock) as mock_list:
        mock_list.return_value = ["claude-3-7-sonnet", "gpt-4o", "deepseek-chat"]

        # When model is in catalog, loads quietly
        await engine.load_model(mock_client, "claude-3-7-sonnet")
        mock_list.assert_awaited_once_with(mock_client)


@pytest.mark.asyncio
async def test_omniroute_unload_model() -> None:
    engine = OmniRouteEngine()
    msg = await engine.unload_model(None, "claude-3-7-sonnet")
    assert msg is not None
    assert "claude-3-7-sonnet" in msg
    assert "OmniRoute" in msg


@pytest.mark.asyncio
async def test_omniroute_vision_discovery() -> None:
    """Identifies vision models across provider prefixes and families."""
    engine = OmniRouteEngine()
    models = [
        "anthropic/claude-3-7-sonnet",
        "openai/gpt-4o",
        "deepseek/deepseek-chat",
        "google/gemini-2.5-flash",
        "meta/llama-3.3-70b-instruct",
        "qwen/qwen2.5-vl-72b",
    ]

    with patch("bananabot.engines.omniroute_engine.list_openai_models", new_callable=AsyncMock) as mock_list:
        mock_list.return_value = models
        vision_models = await engine.discover_vision_models(None)

        assert "anthropic/claude-3-7-sonnet" in vision_models
        assert "openai/gpt-4o" in vision_models
        assert "google/gemini-2.5-flash" in vision_models
        assert "qwen/qwen2.5-vl-72b" in vision_models
        assert "deepseek/deepseek-chat" not in vision_models
        assert "meta/llama-3.3-70b-instruct" not in vision_models


@pytest.mark.asyncio
async def test_openai_engine_suggests_omniroute_or_gateway_on_port_20128() -> None:
    """OpenAIEngine notices when host is on port 20128 and suggests OmniRoute."""
    engine = OpenAIEngine()

    with patch("bananabot.engines.openai_engine.config") as mock_config, \
         patch("bananabot.engines.openai_engine.log") as mock_log:
        mock_config.chat.host = "localhost:20128"
        mock_config.chat.base_url = "http://localhost:20128/v1"

        await engine._suggest_omniroute_engine()

        mock_log.info.assert_called_once()
        log_msg = mock_log.info.call_args[0][0]
        assert "OmniRoute engine" in log_msg
