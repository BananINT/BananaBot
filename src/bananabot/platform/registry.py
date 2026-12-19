"""
registry.py — the platform adapters running in this process, by name.

Code that holds only an id ("discord:123", from a saved reminder, say) finds
the adapter that can reach it here instead of importing a platform. A platform
registers its adapter once it can serve (`register`) and withdraws it when it
stops (`unregister`); a new platform plugs in by doing exactly that.

A plain module-level dict: one process, a handful of entries, no locking.
Registering a name again replaces the entry. No platform imports in here.
"""
from __future__ import annotations

from typing import NamedTuple

from bananabot.platform.adapter import PlatformAdapter


class PlatformState(NamedTuple):
    """Why an enabled platform is not running: `kind` is "needs_setup",
    "failed" or "stopped"; `reason` is a one-line, secret-free explanation."""

    kind: str
    reason: str


_ADAPTERS: dict[str, PlatformAdapter] = {}
_STATES: dict[str, PlatformState] = {}
# Platform name -> the neutral command names it serves natively (what its
# `register_commands` returned); absent until it has been announced.
_NATIVE_COMMANDS: dict[str, frozenset[str]] = {}


def register(adapter: PlatformAdapter) -> None:
    _ADAPTERS[adapter.name] = adapter
    declared = getattr(adapter, "native_commands", None)
    if declared is not None:  # a static declaration is in force at once
        set_native_commands(adapter.name, declared)


def unregister(name: str) -> None:
    _ADAPTERS.pop(name, None)
    _NATIVE_COMMANDS.pop(name, None)


def set_state(name: str, kind: str, reason: str) -> None:
    _STATES[name] = PlatformState(kind, reason)


def platform_state(name: str) -> PlatformState | None:
    """Set when an enabled platform stopped or could not start; None otherwise."""
    return _STATES.get(name)


def unhealthy_platforms() -> list[str]:
    """Platforms that need setup or failed (not those that merely stopped)."""
    return [n for n, st in _STATES.items() if st.kind != "stopped"]


def clear_state(name: str) -> None:
    _STATES.pop(name, None)


def set_native_commands(name: str, commands: "set[str] | frozenset[str]") -> None:
    _NATIVE_COMMANDS[name] = frozenset(c.lower() for c in commands)


def native_commands(adapter: PlatformAdapter) -> frozenset[str] | None:
    """Command names the adapter's platform serves natively: what it declared
    (`native_commands`) or its `register_commands` returned. None until one of
    those happened; the core then assumes the platform serves them all."""
    return _NATIVE_COMMANDS.get(adapter.name)


def adapter_for(name_or_id: str) -> PlatformAdapter | None:
    """The running adapter for a platform name ("discord") or for a namespaced
    id ("discord:123"); None when that platform isn't running."""
    return _ADAPTERS.get(str(name_or_id).partition(":")[0])


def adapters() -> list[PlatformAdapter]:
    return list(_ADAPTERS.values())


def is_connected(adapter: PlatformAdapter) -> bool:
    """Whether the adapter can serve right now. Uses the adapter's optional
    `connected` property; without one, it is connected when `self_user`
    resolves."""
    flag = getattr(adapter, "connected", None)
    if flag is not None:
        return bool(flag)
    try:
        adapter.self_user
    except Exception:
        return False
    return True
