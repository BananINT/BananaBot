"""
persisted_state.py — one shared JSON file for every small admin toggle.

MCP servers, tool families, footer/banter/lockdown, and runtime_settings
each used to keep their own data/*.json file — six files for one admin's
worth of settings, none of them named where the others were. All of it
lives in data/config.json now, under one key per setting, so there's
exactly one file to look at (or back up) instead of six.

Each caller still keeps its own module-level cache and its own
domain-specific public API (is_mcp_server_enabled, set_family_enabled,
is_footer_enabled, …) — only the "read/write under a key, treat a missing
one as the default, warn and fall back on any other error" boilerplate is
shared here. A toggle a broken write left unreadable should default to on
rather than take down the request that checks it, which is why every read
here fails soft; a bad write to one key never touches the others, since the
whole file is read, patched at one key, and written back each time.
"""
from __future__ import annotations

import json
import os

from bananabot.log import get_logger

log = get_logger(__name__)

def _config_path() -> str:
    return os.getenv("CONFIG_PATH", "data/config.json")


def _load_all() -> dict:
    path = _config_path()
    try:
        with open(path, "r") as f:
            return json.load(f)
    except FileNotFoundError:
        return {}
    except Exception as exc:
        log.warning(f"Could not read {path}: {exc}")
        return {}


def _save_key(key: str, value) -> None:
    path = _config_path()
    try:
        data = _load_all()
        data[key] = value
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        with open(path, "w") as f:
            json.dump(data, f, indent=2, sort_keys=True)
    except Exception as exc:
        log.warning(f"Could not persist '{key}' to {path}: {exc}")


def load_disabled_set(key: str) -> set[str]:
    """The list stored under `key`, as a set of names — empty if absent."""
    value = _load_all().get(key, [])
    return set(value) if isinstance(value, list) else set()


def save_disabled_set(key: str, disabled: set[str]) -> None:
    _save_key(key, sorted(disabled))


def load_flag(key: str, default: bool = True) -> bool:
    """The bool stored under `key`, `default` if absent or unreadable."""
    return bool(_load_all().get(key, default))


def save_flag(key: str, value: bool) -> None:
    _save_key(key, value)


def load_dict(key: str) -> dict:
    """The dict stored under `key`, empty if absent."""
    value = _load_all().get(key, {})
    return dict(value) if isinstance(value, dict) else {}


def save_dict(key: str, value: dict) -> None:
    _save_key(key, value)
