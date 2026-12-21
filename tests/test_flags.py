"""
tests/test_discussion_state.py — Unit tests for flags persistence and toggling.
"""
from __future__ import annotations

import os
from unittest.mock import patch

os.environ.setdefault("DISCORD_TOKEN", "test-token")
os.environ.setdefault("ADMIN_USER_ID", "123456789")

from bananabot import flags


def test_discussion_state_defaults_and_toggles():
    flags.set_show_artifacts_enabled(True)
    flags.set_show_tools_enabled(False)
    flags.set_show_thinking_enabled(False)

    with patch("bananabot.persisted_state.save_flag") as mock_save:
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
