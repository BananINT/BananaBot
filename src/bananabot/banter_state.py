"""
banter_state.py — runtime enable/disable for random channel pop-ins.
"""
from __future__ import annotations

from bananabot.persisted_state import create_persisted_flag

is_banter_enabled, set_banter_enabled = create_persisted_flag(
    "banter_enabled", default=True, label="Random pop-ins"
)
