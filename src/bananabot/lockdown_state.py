"""
lockdown_state.py — runtime kill switch: cancel everything in flight, refuse
anything new.

Same persisted-flag shape as banter_state/footer_state, checked once at the
top of `generation.run_managed_request` so a locked-down bot rejects a
request before it ever touches the queue, a model, or a tool. Cancelling
what's already running is the admin command's job (cogs/admin.py) — this
module only holds the flag itself.
"""
from __future__ import annotations

from bananabot.log import get_logger
from bananabot.persisted_state import load_flag, save_flag

log = get_logger(__name__)

_STATE_PATH = "data/lockdown_state.json"

_locked: bool = load_flag(_STATE_PATH, default=False)


def is_locked() -> bool:
    return _locked


def set_locked(locked: bool) -> None:
    global _locked
    _locked = locked
    save_flag(_STATE_PATH, locked)
    log.info(f"Lockdown {'engaged' if locked else 'lifted'} by admin.")
