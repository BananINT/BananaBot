"""
banter_state.py — runtime enable/disable for random channel pop-ins.

Same shape as footer_state's toggle: a flag persisted to disk, checked once
per eligible message in cogs/banter.py, so the admin can turn the bot's
unprompted chiming-in off bot-wide without a restart or a code change.
"""
from __future__ import annotations

from bananabot.log import get_logger
from bananabot.persisted_state import load_flag, save_flag

log = get_logger(__name__)

_STATE_PATH = "data/banter_state.json"

_banter_enabled: bool = load_flag(_STATE_PATH)


def is_banter_enabled() -> bool:
    return _banter_enabled


def set_banter_enabled(enabled: bool) -> None:
    global _banter_enabled
    _banter_enabled = enabled
    save_flag(_STATE_PATH, enabled)
    log.info(f"Random pop-ins {'enabled' if enabled else 'disabled'} by admin.")
