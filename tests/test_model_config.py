"""
Tests for loaded model in config and persistence across restarts.
"""
from __future__ import annotations

import os
from pathlib import Path
from unittest.mock import patch

import pytest

os.environ.setdefault("DISCORD_TOKEN", "x")
os.environ.setdefault("ADMIN_USER_ID", "1")

from bananabot.config import config, load_config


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
async def test_chat_model_selection_syncs_config(fresh_targets) -> None:
    """Selecting and clearing the chat model updates config.model and config.chat.model."""
    from bananabot.engines import engine

    with patch.object(engine, "load_model", return_value=None), \
         patch.object(engine, "unload_model", return_value=None):
        ok, _ = await fresh_targets.select_model("chat", "claude-3-7-sonnet")
        assert ok
        assert fresh_targets["chat"].active == "claude-3-7-sonnet"
        assert config.model == "claude-3-7-sonnet"
        assert config.chat.model == "claude-3-7-sonnet"

        ok, _ = await fresh_targets.clear_model("chat")
        assert ok
        assert fresh_targets["chat"].active is None
        assert config.model is None
        assert config.chat.model is None


def test_bindings_survive_a_restart(fresh_targets) -> None:
    """What is saved under model_targets is what load() applies."""
    from bananabot.model_targets import Binding

    fresh_targets._bindings = {"chat": Binding("default", "gemini-2.5-pro")}
    fresh_targets._save()
    fresh_targets._bindings = {}
    fresh_targets.load()
    assert fresh_targets["chat"].active == "gemini-2.5-pro"
    assert config.model == "gemini-2.5-pro"


def test_legacy_model_key_migrates(tmp_path: Path, monkeypatch, fresh_targets) -> None:
    """A config.json from before model_targets keeps its chat model."""
    import json

    config_file = tmp_path / "config.json"
    config_file.write_text(json.dumps({"model": "qwen2.5-coder-32b", "image_model": "flux-dev"}))
    monkeypatch.setenv("CONFIG_PATH", str(config_file))

    fresh_targets.load()
    assert config.model == "qwen2.5-coder-32b"
    assert config.chat.model == "qwen2.5-coder-32b"
    assert fresh_targets["image"].active == "flux-dev"
    saved = json.loads(config_file.read_text())
    assert "model" not in saved and "image_model" not in saved
    assert saved["model_targets"]["chat"]["model"] == "qwen2.5-coder-32b"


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
