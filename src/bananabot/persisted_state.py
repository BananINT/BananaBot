"""
persisted_state.py — shared JSON-file persistence for small admin toggles.

MCP servers, tool families, and the attribution footer each keep their own
module-level cache and their own domain-specific public API
(is_mcp_server_enabled, set_family_enabled, is_footer_enabled, …) — only the
"read/write a small JSON file, treat a missing one as the default, warn and
fall back on any other error" boilerplate is shared. A toggle a broken write
left unreadable should default to on rather than take down the request that
checks it, which is why every read here fails soft.
"""
from __future__ import annotations

import json
import os

from bananabot.log import get_logger

log = get_logger(__name__)


def load_disabled_set(path: str) -> set[str]:
    """A `{"disabled": [...]}` file as a set of names, empty if absent."""
    try:
        with open(path, "r") as f:
            return set(json.load(f).get("disabled", []))
    except FileNotFoundError:
        return set()
    except Exception as exc:
        log.warning(f"Could not read state from {path}: {exc}")
        return set()


def save_disabled_set(path: str, disabled: set[str]) -> None:
    try:
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        with open(path, "w") as f:
            json.dump({"disabled": sorted(disabled)}, f, indent=2)
    except Exception as exc:
        log.warning(f"Could not persist state to {path}: {exc}")


def load_flag(path: str, key: str = "enabled", default: bool = True) -> bool:
    """A `{key: bool}` file's flag, `default` if absent or unreadable."""
    try:
        with open(path, "r") as f:
            return bool(json.load(f).get(key, default))
    except FileNotFoundError:
        return default
    except Exception as exc:
        log.warning(f"Could not read state from {path}: {exc}")
        return default


def save_flag(path: str, value: bool, key: str = "enabled") -> None:
    try:
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        with open(path, "w") as f:
            json.dump({key: value}, f, indent=2)
    except Exception as exc:
        log.warning(f"Could not persist state to {path}: {exc}")
