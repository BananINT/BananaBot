"""
tests/test_thinking_state.py — Unit tests for thinking_state and admin panel thinking toggles.
"""
from __future__ import annotations

import os

os.environ.setdefault("DISCORD_TOKEN", "x")
os.environ.setdefault("ADMIN_USER_ID", "1")

from bananabot.thinking_state import (
    get_thinking_mode,
    resolve_enable_thinking,
    set_thinking_mode,
)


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


def test_admin_thinking_mode_through_the_registry():
    from bananabot.admin import registry

    orig = get_thinking_mode()
    try:
        for mode in ("auto", "on", "off"):
            registry.set_thinking_mode(mode)
            assert get_thinking_mode() == mode
    finally:
        set_thinking_mode(orig)


def test_admin_switch_show_thinking_trace():
    from bananabot.admin import registry
    from bananabot.flags import is_show_thinking_enabled, set_show_thinking_enabled

    orig = is_show_thinking_enabled()
    switch = registry.find_switch("show_thinking")
    try:
        switch.setter(True)
        assert switch.getter() is True
        switch.setter(False)
        assert switch.getter() is False
    finally:
        set_show_thinking_enabled(orig)
