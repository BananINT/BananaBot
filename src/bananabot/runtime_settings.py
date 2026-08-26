"""
runtime_settings.py — admin-tunable numeric knobs, editable without a restart.

Everything listed in SETTINGS started as an env var read once at startup by
config.py. config.py is still what produces the value on a fresh install (or
after data/runtime_settings.json is deleted) — this module only overlays a
persisted override on top of it, then keeps `config`'s attribute and the
override file in sync on every write from here on. Every existing
`config.foo` read site sees a change immediately; nothing about how they read
config changed.

Deliberately a fixed table, not reflection over the Config dataclass: a field
becomes editable here because it's listed, never by accident just because it
exists on Config. Two categories are excluded on purpose:
  - Bootstrap/secrets/connection info (DISCORD_TOKEN, ADMIN_USER_ID,
    INFERENCE_*/EMBEDDING_*/IMAGE_*, DB paths, MUSIC_MANIFEST_URL) — needed to
    even reach Discord, or not something that belongs passing through a
    Discord interaction.
  - max_parallel_requests — RequestManager (generation.py) builds its
    asyncio.Semaphore from this once at import time; asyncio.Semaphore has no
    resize operation, so writing config.max_parallel_requests after that
    would silently do nothing. Left as an env-only, restart-required setting
    rather than offering a control that doesn't actually take effect.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass
from typing import Union

from bananabot.config import config
from bananabot.log import get_logger

log = get_logger(__name__)

_STATE_PATH = "data/runtime_settings.json"


@dataclass(frozen=True)
class Setting:
    attr: str  # Config attribute name
    label: str  # shown in the admin panel
    kind: type  # int or float
    minimum: float
    maximum: float
    env_var: str  # display only — config.py already read it


SETTINGS: dict[str, Setting] = {
    "context_length": Setting(
        "context_length", "Context length (tokens)", int, 512, 1_000_000, "CONTEXT_LENGTH"
    ),
    "stream_idle_timeout_seconds": Setting(
        "stream_idle_timeout_seconds", "Stream idle timeout (s)", int, 5, 3600,
        "STREAM_IDLE_TIMEOUT_SECONDS",
    ),
    "tool_timeout_seconds": Setting(
        "tool_timeout_seconds", "Tool timeout (s)", int, 5, 600, "TOOL_TIMEOUT_SECONDS"
    ),
    "rate_limit_requests": Setting(
        "rate_limit_requests", "Rate limit (requests)", int, 1, 1000, "RATE_LIMIT_REQUESTS"
    ),
    "rate_limit_window_seconds": Setting(
        "rate_limit_window_seconds", "Rate limit window (s)", int, 1, 86400,
        "RATE_LIMIT_WINDOW_SECONDS",
    ),
    "scrollback_blob_messages": Setting(
        "scrollback_blob_messages", "Scrollback blob messages", int, 0, 50,
        "SCROLLBACK_BLOB_MESSAGES",
    ),
    "squeeze_code_chars": Setting(
        "squeeze_code_chars", "Squeeze code chars", int, 100, 4000, "SQUEEZE_CODE_CHARS"
    ),
    "banter_chance": Setting(
        "banter_chance", "Banter chance (0-1)", float, 0.0, 1.0, "BANTER_CHANCE"
    ),
    "banter_min_messages": Setting(
        "banter_min_messages", "Banter min messages", int, 0, 1000, "BANTER_MIN_MESSAGES"
    ),
    "banter_cooldown_seconds": Setting(
        "banter_cooldown_seconds", "Banter cooldown (s)", int, 0, 86400, "BANTER_COOLDOWN_SECONDS"
    ),
}


def _load_overrides() -> dict:
    try:
        with open(_STATE_PATH, "r") as f:
            return json.load(f)
    except FileNotFoundError:
        return {}
    except Exception as exc:
        log.warning(f"Could not read runtime settings from {_STATE_PATH}: {exc}")
        return {}


def _save_overrides(overrides: dict) -> None:
    try:
        os.makedirs(os.path.dirname(_STATE_PATH) or ".", exist_ok=True)
        with open(_STATE_PATH, "w") as f:
            json.dump(overrides, f, indent=2)
    except Exception as exc:
        log.warning(f"Could not persist runtime settings to {_STATE_PATH}: {exc}")


def _apply_persisted() -> None:
    """Overlay data/runtime_settings.json onto the config singleton. Runs once
    at import time below — anything not in the file keeps whatever config.py's
    own env/default logic already produced."""
    overrides = _load_overrides()
    for name, value in overrides.items():
        setting = SETTINGS.get(name)
        if setting is None:
            continue
        try:
            setattr(config, setting.attr, setting.kind(value))
        except (TypeError, ValueError):
            log.warning(f"Ignoring bad persisted value for '{name}': {value!r}")


def current(name: str) -> Union[int, float]:
    return getattr(config, SETTINGS[name].attr)


def set_setting(name: str, raw_value: str) -> str:
    """Parse, validate, persist, and apply one setting.

    Returns an error string on failure, empty string on success — a plain
    return rather than an exception because both callers (the panel's
    modals) just need one line to show the user, not a traceback.
    """
    setting = SETTINGS.get(name)
    if setting is None:
        return f"Unknown setting '{name}'."

    try:
        value = setting.kind(raw_value)
    except (TypeError, ValueError):
        return f"{setting.label} must be a number."

    if not (setting.minimum <= value <= setting.maximum):
        return f"{setting.label} must be between {setting.minimum} and {setting.maximum}."

    setattr(config, setting.attr, value)

    overrides = _load_overrides()
    overrides[name] = value
    _save_overrides(overrides)

    log.info(f"Runtime setting '{name}' set to {value} by admin.")
    return ""


_apply_persisted()
