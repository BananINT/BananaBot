"""
thinking_state.py — runtime defaults for LLM reasoning/thinking generation.

Controls whether the language model generates reasoning/thinking tokens
before answering across chats, mentions, and default /ask invocations:
  - "auto": defer to the active model's default behavior (enable_thinking=None).
  - "on": explicitly request/force reasoning (enable_thinking=True).
  - "off": explicitly disable reasoning (enable_thinking=False).

Persisted via `persisted_state.py` into data/config.json so admin selections survive
restarts.
"""
from __future__ import annotations

from typing import Literal

from bananabot.log import get_logger
from bananabot.persisted_state import load_str, save_str

log = get_logger(__name__)

ThinkingMode = Literal["auto", "on", "off"]
_KEY_THINKING_MODE = "thinking_mode"
_VALID_MODES: tuple[str, ...] = ("auto", "on", "off")

_raw = load_str(_KEY_THINKING_MODE, default="auto").lower().strip()
_thinking_mode: str = _raw if _raw in _VALID_MODES else "auto"


def get_thinking_mode() -> str:
    """Return the active global thinking mode: 'auto', 'on', or 'off'."""
    return _thinking_mode


def set_thinking_mode(mode: str) -> None:
    """Set and persist the global thinking mode."""
    global _thinking_mode
    normalized = mode.lower().strip()
    if normalized not in _VALID_MODES:
        raise ValueError(f"Invalid thinking mode: '{mode}'. Must be one of {_VALID_MODES}")
    _thinking_mode = normalized
    save_str(_KEY_THINKING_MODE, normalized)
    log.info(f"🧠 Thinking generation set to '{normalized}' by admin.")


def cycle_thinking_mode() -> str:
    """Cycle thinking mode: auto -> on -> off -> auto."""
    order = {"auto": "on", "on": "off", "off": "auto"}
    next_mode = order.get(get_thinking_mode(), "auto")
    set_thinking_mode(next_mode)
    return next_mode


def resolve_enable_thinking(per_request: bool | None) -> bool | None:
    """Resolve the effective `enable_thinking` flag for a request.

    If the request has an explicit override (e.g. `/ask thinking: False`),
    that override takes priority. Otherwise, fall back to the global admin setting:
      - 'on' -> True
      - 'off' -> False
      - 'auto' -> None (defer to backend/model default)
    """
    if per_request is not None:
        return per_request

    mode = get_thinking_mode()
    if mode == "on":
        return True
    if mode == "off":
        return False
    return None
