"""
tests/test_discussion_trace_generation.py — Unit tests for discussion trace formatting,
generation ordering, and Admin Panel button bindings.
"""
from __future__ import annotations

import os
from unittest.mock import AsyncMock, MagicMock, patch

os.environ.setdefault("DISCORD_TOKEN", "test-token")
os.environ.setdefault("ADMIN_USER_ID", "123456789")

import discord
import pytest

from bananabot import discussion_state
from bananabot.helpers import format_thinking_trace
from bananabot.admin_panel import _ToggleButton


def test_format_thinking_trace_generation_order():
    """Verify that format_thinking_trace displays events in exact generation order."""
    events = [
        {"type": "thinking", "content": "I need to check the current system state."},
        {"type": "artifact", "content": "Le moteur d'embedding est HS, je vais scraper bananint.fr."},
        {"type": "call", "id": "call_1", "name": "sandbox_run_bash", "args": {"command": "curl bananint.fr"}},
        {"type": "result", "id": "call_1", "content": "HTTP 200 OK"},
        {"type": "artifact", "content": "Le site répond correctement, analyse en cours."},
    ]

    formatted = format_thinking_trace(events)

    # All items must be present
    assert "💭 I need to check the current system state." in formatted
    assert "💬 **Artifact:**\n> *Le moteur d'embedding est HS, je vais scraper bananint.fr.*" in formatted
    assert "🔧 **sandbox_run_bash**(command=curl bananint.fr)" in formatted
    assert "HTTP 200 OK" in formatted
    assert "💬 **Artifact:**\n> *Le site répond correctement, analyse en cours.*" in formatted

    # Generation order check
    pos_thinking = formatted.find("I need to check")
    pos_artifact1 = formatted.find("Le moteur d'embedding")
    pos_call = formatted.find("sandbox_run_bash")
    pos_result = formatted.find("HTTP 200 OK")
    pos_artifact2 = formatted.find("Le site répond")

    assert 0 <= pos_thinking < pos_artifact1 < pos_call < pos_result < pos_artifact2


def test_admin_panel_toggle_buttons():
    """Verify that _ToggleButton correctly reflects and toggles discussion trace settings."""
    discussion_state.set_show_artifacts_enabled(True)
    discussion_state.set_show_tools_enabled(False)
    discussion_state.set_show_thinking_enabled(False)

    btn_artifacts = _ToggleButton("show_artifacts")
    assert btn_artifacts.label == "Artifacts: On"
    assert btn_artifacts.style == discord.ButtonStyle.success

    btn_tools = _ToggleButton("show_tools")
    assert btn_tools.label == "Tools: Off"
    assert btn_tools.style == discord.ButtonStyle.secondary

    btn_thinking = _ToggleButton("show_thinking")
    assert btn_thinking.label == "Thinking: Off"
    assert btn_thinking.style == discord.ButtonStyle.secondary
