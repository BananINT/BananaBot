"""
footer_state.py — runtime enable/disable for the attribution footer.
"""
from __future__ import annotations

from bananabot.persisted_state import create_persisted_flag

is_footer_enabled, set_footer_enabled = create_persisted_flag(
    "footer_enabled", default=True, label="Attribution footer"
)
