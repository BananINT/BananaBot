"""
tests/test_discussion_state.py — Unit tests for flags persistence and toggling.
"""
from __future__ import annotations

import os
import pytest
from unittest.mock import patch

os.environ.setdefault("DISCORD_TOKEN", "test-token")

from bananabot import flags


def test_discussion_state_defaults_and_toggles():
    flags.set_show_artifacts_enabled(True)
    flags.set_show_tools_enabled(False)
    flags.set_show_thinking_enabled(False)

    with patch("bananabot.persisted_state.save_checked") as mock_save:
        # Default for artifacts is True
        assert flags.is_show_artifacts_enabled() is True
        # Default for tools is False
        assert flags.is_show_tools_enabled() is False
        # Default for thinking is False
        assert flags.is_show_thinking_enabled() is False

        flags.set_show_artifacts_enabled(False)
        assert flags.is_show_artifacts_enabled() is False
        mock_save.assert_called_with("discussion_show_artifacts", False)

        flags.set_show_tools_enabled(True)
        assert flags.is_show_tools_enabled() is True
        mock_save.assert_called_with("discussion_show_tools", True)

        flags.set_show_thinking_enabled(True)
        assert flags.is_show_thinking_enabled() is True
        mock_save.assert_called_with("discussion_show_thinking", True)

    # Restore defaults
    flags.set_show_artifacts_enabled(True)
    flags.set_show_tools_enabled(False)
    flags.set_show_thinking_enabled(False)


def test_a_flag_that_cannot_be_saved_applies_and_says_so(monkeypatch):
    from bananabot import persisted_state

    is_on, set_on = persisted_state.create_persisted_flag("test_unsaved_flag", default=False)

    def fail(*_):
        raise persisted_state.SaveFailed("disk full")

    monkeypatch.setattr(persisted_state, "modify_checked", fail)
    with pytest.raises(persisted_state.SaveFailed, match="On for now only: disk full"):
        set_on(True)
    assert is_on() is True


def test_an_unreadable_config_is_noticed(tmp_path, monkeypatch):
    from bananabot import persisted_state

    monkeypatch.setenv("CONFIG_PATH", str(tmp_path / "config.json"))
    assert not persisted_state.config_unreadable()  # none yet
    (tmp_path / "config.json").write_text("{broken")
    assert persisted_state.config_unreadable()
