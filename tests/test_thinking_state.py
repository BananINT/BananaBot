"""
tests/test_thinking_state.py — Unit tests for thinking_state and admin panel thinking toggles.
"""
from __future__ import annotations

import os

os.environ.setdefault("DISCORD_TOKEN", "x")
os.environ.setdefault("ADMIN_USER_ID", "1")

from bananabot.thinking_state import (
    cycle_thinking_mode,
    get_thinking_mode,
    resolve_enable_thinking,
    set_thinking_mode,
)


def test_thinking_mode_cycle():
    # Save original state
    orig = get_thinking_mode()
    try:
        set_thinking_mode("auto")
        assert get_thinking_mode() == "auto"

        next1 = cycle_thinking_mode()
        assert next1 == "on"
        assert get_thinking_mode() == "on"

        next2 = cycle_thinking_mode()
        assert next2 == "off"
        assert get_thinking_mode() == "off"

        next3 = cycle_thinking_mode()
        assert next3 == "auto"
        assert get_thinking_mode() == "auto"
    finally:
        set_thinking_mode(orig)


def test_resolve_enable_thinking_per_request_override():
    orig = get_thinking_mode()
    try:
        set_thinking_mode("off")
        # Per-request overrides should supersede global setting
        assert resolve_enable_thinking(per_request=True) is True
        assert resolve_enable_thinking(per_request=False) is False

        set_thinking_mode("on")
        assert resolve_enable_thinking(per_request=False) is False
        assert resolve_enable_thinking(per_request=True) is True
    finally:
        set_thinking_mode(orig)


def test_resolve_enable_thinking_global_fallback():
    orig = get_thinking_mode()
    try:
        set_thinking_mode("auto")
        assert resolve_enable_thinking(per_request=None) is None

        set_thinking_mode("on")
        assert resolve_enable_thinking(per_request=None) is True

        set_thinking_mode("off")
        assert resolve_enable_thinking(per_request=None) is False
    finally:
        set_thinking_mode(orig)


def test_admin_panel_thinking_toggle_button():
    import discord
    from bananabot.admin_panel import _ToggleButton

    orig = get_thinking_mode()
    try:
        set_thinking_mode("auto")
        btn = _ToggleButton("thinking")
        assert btn.label == "Thinking: Auto"
        assert btn.style == discord.ButtonStyle.secondary

        set_thinking_mode("on")
        btn_on = _ToggleButton("thinking")
        assert btn_on.label == "Thinking: On"
        assert btn_on.style == discord.ButtonStyle.success

        set_thinking_mode("off")
        btn_off = _ToggleButton("thinking")
        assert btn_off.label == "Thinking: Off"
        assert btn_off.style == discord.ButtonStyle.danger
    finally:
        set_thinking_mode(orig)


def test_admin_panel_show_thinking_trace_button():
    from bananabot.admin_panel import _ToggleButton
    from bananabot.discussion_state import is_show_thinking_enabled, set_show_thinking_enabled

    orig = is_show_thinking_enabled()
    try:
        set_show_thinking_enabled(True)
        btn = _ToggleButton("show_thinking")
        assert btn.label == "Thinking trace: On"

        set_show_thinking_enabled(False)
        btn = _ToggleButton("show_thinking")
        assert btn.label == "Thinking trace: Off"
    finally:
        set_show_thinking_enabled(orig)
