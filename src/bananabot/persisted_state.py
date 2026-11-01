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
from typing import Callable

from bananabot.log import get_logger

log = get_logger(__name__)


def create_persisted_flag(
    key: str,
    default: bool = True,
    *,
    label: str = "",
    on_log: str | None = None,
    off_log: str | None = None,
) -> tuple[Callable[[], bool], Callable[[bool], None]]:
    """Create a pair of cached (getter, setter) functions bound to a persisted boolean flag."""
    cached: bool = load_flag(key, default=default)

    def is_enabled() -> bool:
        return cached

    def set_enabled(val: bool) -> None:
        nonlocal cached
        cached = val
        save_flag(key, val)
        if on_log is not None or off_log is not None:
            msg = on_log if val else off_log
            if msg:
                log.info(msg)
        elif label:
            log.info(f"{label} {'enabled' if val else 'disabled'} by admin.")

    return is_enabled, set_enabled

def _config_path() -> str:
    if "CONFIG_PATH" in os.environ:
        return os.environ["CONFIG_PATH"]
    if os.path.exists("/app/config"):
        return "/app/config/config.json"
    return "data/config.json"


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


def load_str(key: str, default: str = "") -> str:
    """The string stored under `key`, `default` if absent or unreadable."""
    val = _load_all().get(key, default)
    return str(val) if isinstance(val, str) else default


def save_str(key: str, value: str) -> None:
    _save_key(key, str(value))


def load_dict(key: str) -> dict:
    """The dict stored under `key`, empty if absent."""
    value = _load_all().get(key, {})
    return dict(value) if isinstance(value, dict) else {}


def save_dict(key: str, value: dict) -> None:
    _save_key(key, value)


def load_persisted_model(slot: str = "chat") -> str | None:
    """The loaded model persisted across restarts, or None for the given slot."""
    data = _load_all()
    if slot == "chat":
        m = data.get("model")
        if isinstance(m, str) and m.strip():
            return m.strip()
        if isinstance(m, dict) and m.get("model"):
            return str(m["model"]).strip()
        router = data.get("router")
        if isinstance(router, dict) and router.get("model"):
            return str(router["model"]).strip()
        providers = data.get("providers")
        if isinstance(providers, dict) and isinstance(providers.get("chat"), dict) and providers["chat"].get("model"):
            return str(providers["chat"]["model"]).strip()
        return None
    if slot == "image":
        providers = data.get("providers")
        if isinstance(providers, dict) and isinstance(providers.get("image"), dict) and providers["image"].get("model"):
            return str(providers["image"]["model"]).strip()
        img = data.get("image_model")
        if isinstance(img, str) and img.strip():
            return img.strip()
        return None
    if slot == "embedding":
        providers = data.get("providers")
        if isinstance(providers, dict) and isinstance(providers.get("embedding"), dict) and providers["embedding"].get("model"):
            return str(providers["embedding"]["model"]).strip()
        emb = data.get("embedding_model")
        if isinstance(emb, str) and emb.strip():
            return emb.strip()
        return None
    if slot == "transcription":
        providers = data.get("providers")
        if isinstance(providers, dict) and isinstance(providers.get("transcription"), dict) and providers["transcription"].get("model"):
            return str(providers["transcription"]["model"]).strip()
        return None
    return None


def save_persisted_model(slot_or_model: str | None = "chat", model: str | None = None) -> None:
    """Persist the loaded model to data/config.json for a slot or default chat."""
    if slot_or_model in ("chat", "image", "embedding", "transcription"):
        slot = slot_or_model
        target_model = model
    else:
        slot = "chat"
        target_model = slot_or_model

    data = _load_all()
    providers = data.setdefault("providers", {})
    if not isinstance(providers, dict):
        providers = {}
        data["providers"] = providers

    slot_data = providers.setdefault(slot, {})
    if not isinstance(slot_data, dict):
        slot_data = {}
        providers[slot] = slot_data

    if target_model is None:
        slot_data.pop("model", None)
        if slot == "chat":
            data.pop("model", None)
            if "router" in data and isinstance(data["router"], dict):
                data["router"].pop("model", None)
        elif slot == "image":
            data.pop("image_model", None)
        elif slot == "embedding":
            data.pop("embedding_model", None)
    else:
        slot_data["model"] = target_model
        if slot == "chat":
            data["model"] = target_model
            if "router" in data and isinstance(data["router"], dict):
                data["router"]["model"] = target_model
        elif slot == "image":
            data["image_model"] = target_model
        elif slot == "embedding":
            data["embedding_model"] = target_model

    path = _config_path()
    try:
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        with open(path, "w") as f:
            json.dump(data, f, indent=2, sort_keys=True)
    except Exception as exc:
        log.warning(f"Could not persist {slot} model to {path}: {exc}")
