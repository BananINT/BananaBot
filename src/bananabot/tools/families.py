"""
tools/families.py — runtime enable/disable for whole families of built-in tools.

Mirrors mcp_client's admin toggle exactly: a *disabled* set persisted to
disk, checked once per request in get_all_tools, so a family that's
unwanted in a given deployment (or just misbehaving) can be turned off
without a restart or a code change. The set is of names disabled rather
than names enabled for the same reason mcp_client's is: a family added
later is live by default, not silently off until someone remembers it
exists.

There is no per-request override the way /ask's `mcp:` selection is one —
these are the tools that ship with the bot, not a server someone plugged
in, so there's no "not the caller's to decide" case to carve out. The
admin's toggle is simply what every request gets.
"""
from __future__ import annotations

import json
import os
from typing import Callable, NamedTuple

from bananabot.log import get_logger

log = get_logger(__name__)

_STATE_PATH = "data/tool_family_state.json"


def _load_disabled() -> set[str]:
    try:
        with open(_STATE_PATH, "r") as f:
            return set(json.load(f).get("disabled", []))
    except FileNotFoundError:
        return set()
    except Exception as exc:
        log.warning(f"Could not read tool family state from {_STATE_PATH}: {exc}")
        return set()


def _save_disabled(disabled: set[str]) -> None:
    try:
        os.makedirs(os.path.dirname(_STATE_PATH) or ".", exist_ok=True)
        with open(_STATE_PATH, "w") as f:
            json.dump({"disabled": sorted(disabled)}, f, indent=2)
    except Exception as exc:
        log.warning(f"Could not persist tool family state to {_STATE_PATH}: {exc}")


_disabled_families: set[str] = _load_disabled()


class FamilyInfo(NamedTuple):
    name: str
    enabled: bool
    tool_count: int


def list_families(families: dict[str, list[Callable]]) -> list[FamilyInfo]:
    """Every known family, in the order `families` defines, with its state."""
    return [
        FamilyInfo(name, name not in _disabled_families, len(tools))
        for name, tools in families.items()
    ]


def is_family_enabled(name: str) -> bool:
    return name not in _disabled_families


def set_family_enabled(name: str, enabled: bool) -> None:
    if enabled:
        _disabled_families.discard(name)
    else:
        _disabled_families.add(name)
    _save_disabled(_disabled_families)
    log.info(f"Tool family '{name}' {'enabled' if enabled else 'disabled'} by admin.")


def enabled_tools(families: dict[str, list[Callable]]) -> list[Callable]:
    """Tools from every family the admin hasn't disabled, families' own order
    preserved and flattened in the order `families` defines."""
    return [
        tool
        for name, tools in families.items()
        if name not in _disabled_families
        for tool in tools
    ]
