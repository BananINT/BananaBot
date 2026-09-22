"""
discussion_state.py — runtime defaults for regular discussion traces.

Controls whether regular conversations (mentions, pings, and default /ask invocations)
display thinking artifacts (pre-tool commentary), tool execution logs, and native
thinking traces.

Persisted via `persisted_state.py` into data/config.json so admin selections survive
restarts.
"""
from __future__ import annotations

from bananabot.log import get_logger
from bananabot.persisted_state import load_flag, save_flag

log = get_logger(__name__)

_KEY_SHOW_ARTIFACTS = "discussion_show_artifacts"
_KEY_SHOW_TOOLS = "discussion_show_tools"
_KEY_SHOW_THINKING = "discussion_show_thinking"

# Defaults for regular discussions:
# - Thinking Artifacts: On (user requested visibility of pre-tool commentary by default)
# - Tools: Off (thread-only or opt-in)
# - Thinking: Off (thread-only or opt-in)
_show_artifacts: bool = load_flag(_KEY_SHOW_ARTIFACTS, default=True)
_show_tools: bool = load_flag(_KEY_SHOW_TOOLS, default=False)
_show_thinking: bool = load_flag(_KEY_SHOW_THINKING, default=False)


def is_show_artifacts_enabled() -> bool:
    return _show_artifacts


def set_show_artifacts_enabled(enabled: bool) -> None:
    global _show_artifacts
    _show_artifacts = enabled
    save_flag(_KEY_SHOW_ARTIFACTS, enabled)
    log.info(f"Discussion thinking artifacts {'enabled' if enabled else 'disabled'} by admin.")


def is_show_tools_enabled() -> bool:
    return _show_tools


def set_show_tools_enabled(enabled: bool) -> None:
    global _show_tools
    _show_tools = enabled
    save_flag(_KEY_SHOW_TOOLS, enabled)
    log.info(f"Discussion tool traces {'enabled' if enabled else 'disabled'} by admin.")


def is_show_thinking_enabled() -> bool:
    return _show_thinking


def set_show_thinking_enabled(enabled: bool) -> None:
    global _show_thinking
    _show_thinking = enabled
    save_flag(_KEY_SHOW_THINKING, enabled)
    log.info(f"Discussion thinking traces {'enabled' if enabled else 'disabled'} by admin.")
