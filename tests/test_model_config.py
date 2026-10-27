"""
Tests for loaded model in config and persistence across restarts,
as well as verifying Gemini API key auto-seeding is removed from 9Router.
"""
from __future__ import annotations

import os
from pathlib import Path
from unittest.mock import patch

import pytest

os.environ.setdefault("DISCORD_TOKEN", "x")
os.environ.setdefault("ADMIN_USER_ID", "1")

from bananabot.config import Endpoint, config, load_config
from bananabot.engines import ChatSlot, engine
from bananabot.persisted_state import load_persisted_model, save_persisted_model
from bananabot.router_state import _apply_persisted


def test_inference_model_env_ignored(monkeypatch) -> None:
    """Models are not configured via environment variables (INFERENCE_MODEL/MODEL are ignored)."""
    monkeypatch.setenv("INFERENCE_MODEL", "meta-llama/llama-3.3-70b-instruct")
    monkeypatch.setenv("MODEL", "gpt-4o-mini")
    loaded = load_config()
    assert loaded.model is None
    assert loaded.chat.model is None


@pytest.mark.asyncio
async def test_chat_slot_set_active_syncs_config() -> None:
    """Setting active model on ChatSlot updates both config.model and config.chat.model."""
    orig_model = config.model
    orig_chat = config.chat
    try:
        config.chat = Endpoint(engine="openai", host="localhost:1234", scheme="http", api_key="k")
        chat_slot = ChatSlot(engine)

        chat_slot.set_active("claude-3-7-sonnet")
        assert chat_slot.active == "claude-3-7-sonnet"
        assert config.model == "claude-3-7-sonnet"
        assert config.chat.model == "claude-3-7-sonnet"

        # Unload
        await chat_slot.unload()
        assert chat_slot.active is None
        assert config.model is None
        assert config.chat.model is None
    finally:
        config.model = orig_model
        config.chat = orig_chat


def test_persisted_model_io(tmp_path: Path, monkeypatch) -> None:
    """save_persisted_model and load_persisted_model write and read from JSON config file."""
    config_file = tmp_path / "config.json"
    monkeypatch.setenv("CONFIG_PATH", str(config_file))

    assert load_persisted_model("chat") is None

    save_persisted_model("chat", "gemini-2.5-pro")
    assert load_persisted_model("chat") == "gemini-2.5-pro"

    # Clear
    save_persisted_model("chat", None)
    assert load_persisted_model("chat") is None


def test_apply_persisted_restores_model() -> None:
    """_apply_persisted restores saved model onto config.model, config.chat, and slot."""
    orig_model = config.model
    orig_chat = config.chat
    try:
        config.model = None
        config.chat = Endpoint(engine="openai", host="localhost:1234", scheme="http", api_key="k")

        with patch("bananabot.persisted_state._load_all") as mock_load:
            mock_load.return_value = {"model": "qwen2.5-coder-32b"}
            _apply_persisted()

            assert config.model == "qwen2.5-coder-32b"
            assert config.chat.model == "qwen2.5-coder-32b"
            if "chat" in engine.slots:
                assert engine.slots["chat"].active == "qwen2.5-coder-32b"
    finally:
        config.model = orig_model
        config.chat = orig_chat


def test_no_gemini_api_key_autoseed_in_custom_server() -> None:
    """Ensure docker/9router/custom-server.js does not auto-seed GEMINI_API_KEY into SQLite."""
    server_js_path = Path(__file__).resolve().parent.parent / "docker" / "9router" / "custom-server.js"
    assert server_js_path.is_file(), f"Expected {server_js_path} to exist"
    content = server_js_path.read_text(encoding="utf-8")

    assert "GEMINI_API_KEY" not in content, "GEMINI_API_KEY auto-seed reference found in custom-server.js"
    assert "providerConnections" not in content, "providerConnections insertion found in custom-server.js"


def test_log_level_mandatory(monkeypatch) -> None:
    """LOG_LEVEL is a mandatory environment variable."""
    monkeypatch.delenv("LOG_LEVEL", raising=False)
    with pytest.raises(SystemExit):
        load_config()

    monkeypatch.setenv("LOG_LEVEL", "INVALID_LEVEL")
    with pytest.raises(SystemExit):
        load_config()

    monkeypatch.setenv("LOG_LEVEL", "DEBUG")
    cfg = load_config()
    assert cfg.log_level == "DEBUG"
