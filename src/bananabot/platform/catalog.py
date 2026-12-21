"""
catalog.py — the platforms this bot knows how to run, and which of them do.

A platform is described by a `PlatformSpec`: its name, label, a factory that
builds its adapter, and the credentials it needs. Each platform keeps its spec
in its own package (`platform/<name>/spec.py`, exposing `SPEC`); adding a
platform is one entry in `_PLATFORM_MODULES` below. Specs are imported on first
use, so a platform nobody enabled is never loaded beyond its spec.

Two persisted settings (data/config.json), both with code defaults:

  - `enabled_platforms`: names of the platforms to run (default: `DEFAULT_ENABLED`).
    Unknown names are logged and skipped; an empty result falls back to the
    default. Read at startup, so a change applies on restart.
  - `platform_credentials`: `{platform: {key: value}}`. A credential resolves
    to the persisted value. Only while its key has *never been written* does a
    deployment from before the admin page get its value from `_LEGACY_ENV`;
    once the key exists (a value, or "" written by Clear) the environment is
    not read again, so clearing restores the code default (unset).

Credential values are never logged and never returned by anything but
`credential`, which the platform's own adapter calls.
"""
from __future__ import annotations

import importlib
import os
from dataclasses import dataclass
from typing import Callable

from bananabot import persisted_state
from bananabot.platform import accounts as platform_accounts
from bananabot.platform import registry
from bananabot.log import get_logger
from bananabot.platform.adapter import PlatformAdapter

log = get_logger(__name__)

DEFAULT_ENABLED: tuple[str, ...] = ("discord",)

_ENABLED_KEY = "enabled_platforms"
_CREDENTIALS_KEY = "platform_credentials"

# One entry per platform: a module exposing `SPEC`.
_PLATFORM_MODULES: tuple[str, ...] = (
    "bananabot.platform.discord.spec",
    "bananabot.platform.instagram.spec",
)

MAX_CREDENTIAL_CHARS = 1000


# Legacy only, never extend (AGENTS.md: no new environment configuration): the
# one variable a deployment from before the admin page already has. A new
# platform keeps its credential in config.json alone.
_LEGACY_ENV: dict[tuple[str, str], str] = {("discord", "token"): "DISCORD_TOKEN"}


@dataclass(frozen=True)
class CredentialSpec:
    key: str  # stable name inside the platform, e.g. "token"
    label: str  # shown on the admin page
    required: bool = True  # the platform cannot start without it


@dataclass(frozen=True)
class PlatformSpec:
    name: str
    label: str
    factory: Callable[[], PlatformAdapter]
    credentials: tuple[CredentialSpec, ...] = ()
    # Canonical form of a native user id (raises ValueError if it cannot be
    # one), applied when an admin is added; None accepts any non-blank id.
    normalize_user_id: Callable[[str], str] | None = None
    # For a platform where the bot runs as a chosen account (platform/accounts.py):
    # how one is connected. The admin page draws its onboarding from this.
    accounts: platform_accounts.AccountSetup | None = None


_SPECS: dict[str, PlatformSpec] = {}
_loaded = False


def register(spec: PlatformSpec) -> None:
    _SPECS[spec.name] = spec


def specs() -> dict[str, PlatformSpec]:
    """Every known platform by name (the live table: tests may patch it)."""
    global _loaded
    if not _loaded:
        _loaded = True
        for module in _PLATFORM_MODULES:
            try:
                register(importlib.import_module(module).SPEC)
            except Exception as exc:
                log.error(f"Could not load platform spec {module}: {exc}")
    return _SPECS


def spec_for(name: str) -> PlatformSpec | None:
    return specs().get(name)


# ── Enabled platforms ─────────────────────────────────────────────────────────

def _resolve(names: list | None, *, warn: bool) -> list[str]:
    """The platforms to run for a persisted `names` value: those that exist (in
    the catalogue's order), else the default."""
    known = specs()
    if names is None:
        return [n for n in DEFAULT_ENABLED if n in known] or list(DEFAULT_ENABLED)
    names = [n for n in names if isinstance(n, str)]
    if warn:
        for name in names:
            if name not in known:
                log.warning(f"Ignoring unknown platform {name!r} in {_ENABLED_KEY}.")
    chosen = [n for n in known if n in set(names)]
    if not chosen:
        if warn:
            log.warning(f"No usable platform in {_ENABLED_KEY}; using the default {list(DEFAULT_ENABLED)}.")
        return list(DEFAULT_ENABLED)
    return chosen


def _raw_names() -> list | None:
    raw = persisted_state._load_all().get(_ENABLED_KEY)
    return raw if isinstance(raw, list) else None


def enabled_platforms() -> list[str]:
    """The platforms to run: the persisted names that exist, else the default.
    Unknown names are logged and skipped."""
    return _resolve(_raw_names(), warn=True)


def set_platform_enabled(name: str, enabled: bool) -> None:
    """Persist one platform on or off. The last enabled platform cannot be
    switched off (the bot would have nothing to run), and a platform whose
    required credentials are unset cannot be switched on. Read, change and
    verify happen under the config file's write lock."""
    if name not in specs():
        raise ValueError(f"Unknown platform {name!r}.")

    def change(raw):
        current = set(_resolve(raw if isinstance(raw, list) else None, warn=False))
        if enabled:
            if name not in current:
                missing = missing_credentials(name)
                if missing:
                    raise ValueError(f"Set {', '.join(missing)} for {specs()[name].label} before enabling it.")
            current.add(name)
        else:
            current.discard(name)
        if not current:
            raise ValueError("At least one platform must stay enabled.")
        return sorted(current)

    persisted_state.modify_checked(_ENABLED_KEY, change)
    log.info(f"Platform {name} {'enabled' if enabled else 'disabled'} by admin (applies on restart).")


def reset_enabled() -> None:
    """Restore the default set."""
    persisted_state.remove_checked(_ENABLED_KEY)


def platform_state(name: str) -> registry.PlatformState | None:
    """Why an enabled platform is not running (needs setup / failed / stopped)."""
    return registry.platform_state(name)


# ── Credentials ───────────────────────────────────────────────────────────────

def _spec_credential(platform: str, key: str) -> CredentialSpec:
    spec = spec_for(platform)
    if spec is not None:
        for cred in spec.credentials:
            if cred.key == key:
                return cred
    raise ValueError(f"Unknown credential {platform}/{key}.")


def _stored(platform: str, key: str) -> str | None:
    """The persisted value: None when the key was never written, "" when it was
    cleared."""
    entry = persisted_state.load_dict(_CREDENTIALS_KEY).get(platform)
    if not isinstance(entry, dict) or key not in entry:
        return None
    value = entry[key]
    return value.strip() if isinstance(value, str) else ""


def _legacy(platform: str, key: str) -> str:
    var = _LEGACY_ENV.get((platform, key))
    return os.getenv(var, "").strip() if var else ""


def credential(platform: str, key: str) -> str | None:
    """The credential's value, or None when unset."""
    _spec_credential(platform, key)
    stored = _stored(platform, key)
    value = _legacy(platform, key) if stored is None else stored
    return value or None


def credential_source(platform: str, key: str) -> str:
    """Where the credential comes from, without revealing it: "config" (set on
    the admin page), "legacy" (only the old environment variable provides it) or
    "unset"."""
    _spec_credential(platform, key)
    stored = _stored(platform, key)
    if stored is None:
        return "legacy" if _legacy(platform, key) else "unset"
    return "config" if stored else "unset"


def missing_credentials(platform: str) -> list[str]:
    """What has to be set before the platform can run: the labels of the
    required credentials that are unset, and the account to run as."""
    spec = spec_for(platform)
    if spec is None:
        return []
    missing = [c.label for c in spec.credentials if c.required and credential(platform, c.key) is None]
    if spec.accounts is not None and platform_accounts.active(platform) is None:
        missing.append("an account")
    return missing


def secret_values(platform: str) -> list[str]:
    """Every secret stored for the platform, for scrubbing them out of text."""
    spec = spec_for(platform)
    if spec is None:
        return []
    values = [credential(platform, c.key) for c in spec.credentials]
    if spec.accounts is not None:
        values += platform_accounts.secrets(platform)
    return [v for v in values if v]


def _write_credential(platform: str, key: str, value: str) -> None:
    def change(stored):
        stored = dict(stored) if isinstance(stored, dict) else {}
        entry = stored.get(platform)
        entry = dict(entry) if isinstance(entry, dict) else {}
        entry[key] = value
        stored[platform] = entry
        return stored

    persisted_state.modify_checked(_CREDENTIALS_KEY, change)


def set_credential(platform: str, key: str, value: str) -> None:
    _spec_credential(platform, key)
    value = value.strip()
    if not value:
        raise ValueError("Enter a value, or use Clear.")
    if len(value) > MAX_CREDENTIAL_CHARS or any(ord(c) < 32 or ord(c) == 127 for c in value):
        raise ValueError("That value is not valid.")
    _write_credential(platform, key, value)
    log.info(f"Credential {platform}/{key} set by admin.")


def clear_credential(platform: str, key: str) -> None:
    """Make the credential unset. An explicit empty value is stored, so the
    legacy environment variable is not consulted again."""
    _spec_credential(platform, key)
    _write_credential(platform, key, "")
    log.info(f"Credential {platform}/{key} cleared by admin.")
