"""
lockdown_state.py — runtime kill switch: cancel everything in flight, refuse anything new.
"""
from __future__ import annotations

from bananabot.persisted_state import create_persisted_flag

is_locked, set_locked = create_persisted_flag(
    "lockdown_engaged",
    default=False,
    on_log="Lockdown engaged by admin.",
    off_log="Lockdown lifted by admin.",
)
