"""
tests/test_discussion_state.py — Unit tests for discussion_state persistence and toggling.
"""
from __future__ import annotations

import os
from unittest.mock import patch

os.environ.setdefault("DISCORD_TOKEN", "test-token")
os.environ.setdefault("ADMIN_USER_ID", "123456789")

from bananabot import discussion_state


def test_discussion_state_defaults_and_toggles():
    discussion_state.set_show_artifacts_enabled(True)
    discussion_state.set_show_tools_enabled(False)
    discussion_state.set_show_thinking_enabled(False)

    with patch("bananabot.discussion_state.save_flag") as mock_save:
        # Default for artifacts is True
        assert discussion_state.is_show_artifacts_enabled() is True
        # Default for tools is False
        assert discussion_state.is_show_tools_enabled() is False
        # Default for thinking is False
        assert discussion_state.is_show_thinking_enabled() is False

        discussion_state.set_show_artifacts_enabled(False)
        assert discussion_state.is_show_artifacts_enabled() is False
        mock_save.assert_called_with("discussion_show_artifacts", False)

        discussion_state.set_show_tools_enabled(True)
        assert discussion_state.is_show_tools_enabled() is True
        mock_save.assert_called_with("discussion_show_tools", True)

        discussion_state.set_show_thinking_enabled(True)
        assert discussion_state.is_show_thinking_enabled() is True
        mock_save.assert_called_with("discussion_show_thinking", True)

    # Restore defaults
    discussion_state.set_show_artifacts_enabled(True)
    discussion_state.set_show_tools_enabled(False)
    discussion_state.set_show_thinking_enabled(False)
