"""
footer_state.py — runtime enable/disable for the attribution footer.

Same shape as mcp_client's and tools/families's admin toggles, on top of the
shared persisted_state helpers: a flag persisted to disk, checked once per
render in helpers.get_footer_text, so the admin can hide the model/token
badge line bot-wide without a restart or a code change.
"""
from __future__ import annotations

from bananabot.log import get_logger
from bananabot.persisted_state import load_flag, save_flag

log = get_logger(__name__)

_STATE_PATH = "data/footer_state.json"

_footer_enabled: bool = load_flag(_STATE_PATH)


def is_footer_enabled() -> bool:
    return _footer_enabled


def set_footer_enabled(enabled: bool) -> None:
    global _footer_enabled
    _footer_enabled = enabled
    save_flag(_STATE_PATH, enabled)
    log.info(f"Attribution footer {'enabled' if enabled else 'disabled'} by admin.")
