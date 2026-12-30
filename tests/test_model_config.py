"""
Tests for loaded model in config and persistence across restarts.
"""
from __future__ import annotations

from unittest.mock import patch

import pytest


from bananabot.settings.config import config, load_config


def test_defaults_ignore_the_environment(monkeypatch):
    before = load_config()
    for name in (
        "MAX_ATTACHMENT_BYTES", "TOOL_TIMEOUT_SECONDS", "CONTEXT_LENGTH", "MAX_PARALLEL_REQUESTS",
        "INFERENCE_HOST", "INFERENCE_MODEL", "EMBEDDING_HOST", "EMBEDDING_MODEL", "IMAGE_HOST", "MODEL",
    ):
        monkeypatch.setenv(name, "77")
    monkeypatch.delenv("LOG_LEVEL", raising=False)
    assert load_config() == before
    assert before.max_attachment_bytes == 100 * 1024 * 1024
    assert before.model is None


def test_clearing_a_setting_restores_the_code_default(tmp_path, monkeypatch):
    from bananabot.settings import runtime_settings

    monkeypatch.setenv("CONFIG_PATH", str(tmp_path / "config.json"))
    monkeypatch.setenv("TOOL_TIMEOUT_SECONDS", "77")
    monkeypatch.setattr(config, "tool_timeout_seconds", 30)
    assert runtime_settings.set_setting("tool_timeout_seconds", "45") == ""
    runtime_settings.clear_setting("tool_timeout_seconds")
    assert config.tool_timeout_seconds == 30


def test_a_saved_float_setting_may_be_a_whole_number(tmp_path, monkeypatch):
    from bananabot.settings import persisted_state, runtime_settings

    monkeypatch.setenv("CONFIG_PATH", str(tmp_path / "config.json"))
    monkeypatch.setattr(config, "banter_chance", 0.015)
    monkeypatch.setattr(config, "max_parallel_requests", 1)
    persisted_state.save_dict("runtime_settings", {"banter_chance": 1, "max_parallel_requests": 3})
    runtime_settings._apply_persisted()
    assert config.banter_chance == 1.0 and config.max_parallel_requests == 3


def test_attachment_download_cap_can_be_disabled_in_saved_config(tmp_path, monkeypatch):
    import json
    from bananabot.settings import runtime_settings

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
    from bananabot.settings import runtime_settings

    monkeypatch.setenv("CONFIG_PATH", str(tmp_path / "config.json"))
    monkeypatch.setattr(config, "max_attachment_bytes", 100 * 1024 * 1024)
    assert runtime_settings.set_setting("max_attachment_bytes", str(value)) == ""
    assert config.max_attachment_bytes == value
    config.max_attachment_bytes = 1
    runtime_settings._apply_persisted()
    assert config.max_attachment_bytes == value


@pytest.mark.parametrize("value", [-1, True, "bad", None])
def test_attachment_limit_rejects_invalid_persisted_values(monkeypatch, value):
    from bananabot.settings import runtime_settings

    monkeypatch.setattr(config, "max_attachment_bytes", 100 * 1024 * 1024)
    monkeypatch.setattr(runtime_settings, "load_dict", lambda key: {"max_attachment_bytes": value})
    runtime_settings._apply_persisted()
    assert config.max_attachment_bytes == 100 * 1024 * 1024


def test_attachment_limit_rejects_negative_admin_input(monkeypatch):
    from bananabot.settings import runtime_settings

    monkeypatch.setattr(config, "max_attachment_bytes", 100 * 1024 * 1024)
    assert runtime_settings.set_setting("max_attachment_bytes", "-1")
    assert config.max_attachment_bytes == 100 * 1024 * 1024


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
    from bananabot.models.model_targets import Binding

    fresh_targets._bindings = {"chat": Binding("default", "gemini-2.5-pro")}
    fresh_targets._save()
    fresh_targets._bindings = {}
    fresh_targets.load()
    assert fresh_targets["chat"].active == "gemini-2.5-pro"
    assert config.model == "gemini-2.5-pro"


