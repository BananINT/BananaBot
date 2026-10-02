"""
render_state.py — runtime enable/disable for diagram and math rendering attachments.

Follows the same pattern as footer_state, banter_state, and lockdown_state:
a flag persisted to data/config.json via persisted_state, with in-memory caching.
When disabled, diagrams and math formulas are presented as raw formatted
code blocks in the Discord message rather than rendering into PNG image attachments.
"""
from __future__ import annotations

from bananabot.log import get_logger
from bananabot.persisted_state import load_flag, save_flag

log = get_logger(__name__)

_KEY_MERMAID = "mermaid_rendering_enabled"
_KEY_MATH = "math_rendering_enabled"
_KEY_TABLE = "table_rendering_enabled"
_KEY_MERMAID_TEXT = "mermaid_text_enabled"
_KEY_MATH_TEXT = "math_text_enabled"
_KEY_TABLE_TEXT = "table_text_enabled"

_mermaid_enabled: bool = load_flag(_KEY_MERMAID, default=True)
_math_enabled: bool = load_flag(_KEY_MATH, default=True)
_table_enabled: bool = load_flag(_KEY_TABLE, default=True)
_mermaid_text_enabled: bool = load_flag(_KEY_MERMAID_TEXT, default=True)
_math_text_enabled: bool = load_flag(_KEY_MATH_TEXT, default=True)
_table_text_enabled: bool = load_flag(_KEY_TABLE_TEXT, default=True)


def is_mermaid_rendering_enabled() -> bool:
    return _mermaid_enabled


def set_mermaid_rendering_enabled(enabled: bool) -> None:
    global _mermaid_enabled
    _mermaid_enabled = enabled
    save_flag(_KEY_MERMAID, enabled)
    log.info(f"Mermaid rendering {'enabled' if enabled else 'disabled'} by admin.")


def is_math_rendering_enabled() -> bool:
    return _math_enabled


def set_math_rendering_enabled(enabled: bool) -> None:
    global _math_enabled
    _math_enabled = enabled
    save_flag(_KEY_MATH, enabled)
    log.info(f"Math rendering {'enabled' if enabled else 'disabled'} by admin.")


def is_table_rendering_enabled() -> bool:
    return _table_enabled


def set_table_rendering_enabled(enabled: bool) -> None:
    global _table_enabled
    _table_enabled = enabled
    save_flag(_KEY_TABLE, enabled)
    log.info(f"Table rendering {'enabled' if enabled else 'disabled'} by admin.")


def is_mermaid_text_enabled() -> bool:
    return _mermaid_text_enabled


def set_mermaid_text_enabled(enabled: bool) -> None:
    global _mermaid_text_enabled
    _mermaid_text_enabled = enabled
    save_flag(_KEY_MERMAID_TEXT, enabled)
    log.info(f"Mermaid text {'enabled' if enabled else 'disabled'} by admin.")


def is_math_text_enabled() -> bool:
    return _math_text_enabled


def set_math_text_enabled(enabled: bool) -> None:
    global _math_text_enabled
    _math_text_enabled = enabled
    save_flag(_KEY_MATH_TEXT, enabled)
    log.info(f"Math text {'enabled' if enabled else 'disabled'} by admin.")


def is_table_text_enabled() -> bool:
    return _table_text_enabled


def set_table_text_enabled(enabled: bool) -> None:
    global _table_text_enabled
    _table_text_enabled = enabled
    save_flag(_KEY_TABLE_TEXT, enabled)
    log.info(f"Table text {'enabled' if enabled else 'disabled'} by admin.")

