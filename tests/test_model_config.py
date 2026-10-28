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


def test_attachment_limit_defaults_to_100_mib(monkeypatch):
    # Old environment values must not control this persisted setting.
    monkeypatch.setenv("MAX_ATTACHMENT_BYTES", "1")
    assert load_config().max_attachment_bytes == 100 * 1024 * 1024


def test_attachment_download_cap_can_be_disabled_in_saved_config(tmp_path, monkeypatch):
    import json
    from bananabot import runtime_settings

    monkeypatch.setenv("CONFIG_PATH", str(tmp_path / "config.json"))
    monkeypatch.setenv("MAX_ATTACHMENT_BYTES", "1")
    monkeypatch.setattr(config, "max_attachment_bytes", 100 * 1024 * 1024)
    assert runtime_settings.set_setting("max_attachment_bytes", "0") == ""
    assert config.max_attachment_bytes == 0
    saved = json.loads((tmp_path / "config.json").read_text())
    assert saved["runtime_settings"]["max_attachment_bytes"] == 0
    config.max_attachment_bytes = 123
    runtime_settings._apply_persisted()
    assert config.max_attachment_bytes == 0
    runtime_settings.clear_setting("max_attachment_bytes")
    assert config.max_attachment_bytes == 100 * 1024 * 1024
    saved = json.loads((tmp_path / "config.json").read_text())
    assert "max_attachment_bytes" not in saved["runtime_settings"]


@pytest.mark.parametrize("value", [10 * 1024 * 1024, 500 * 1024 * 1024])
def test_attachment_limit_saved_values_apply_immediately_and_reload(tmp_path, monkeypatch, value):
    from bananabot import runtime_settings

    monkeypatch.setenv("CONFIG_PATH", str(tmp_path / "config.json"))
    monkeypatch.setattr(config, "max_attachment_bytes", 100 * 1024 * 1024)
    assert runtime_settings.set_setting("max_attachment_bytes", str(value)) == ""
    assert config.max_attachment_bytes == value
    config.max_attachment_bytes = 1
    runtime_settings._apply_persisted()
    assert config.max_attachment_bytes == value


@pytest.mark.parametrize("value", [-1, True, "bad", None])
def test_attachment_limit_rejects_invalid_persisted_values(monkeypatch, value):
    from bananabot import runtime_settings

    monkeypatch.setattr(config, "max_attachment_bytes", 100 * 1024 * 1024)
    monkeypatch.setattr(runtime_settings, "load_dict", lambda key: {"max_attachment_bytes": value})
    runtime_settings._apply_persisted()
    assert config.max_attachment_bytes == 100 * 1024 * 1024


def test_attachment_limit_rejects_negative_admin_input(monkeypatch):
    from bananabot import runtime_settings

    monkeypatch.setattr(config, "max_attachment_bytes", 100 * 1024 * 1024)
    assert runtime_settings.set_setting("max_attachment_bytes", "-1")
    assert config.max_attachment_bytes == 100 * 1024 * 1024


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
