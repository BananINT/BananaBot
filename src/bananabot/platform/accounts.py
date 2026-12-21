"""
accounts.py — platforms where the bot runs as one of several accounts.

Some platforms have no bot user of their own (Instagram): the operator connects
one or more real accounts, each with its own access token, and picks the one
the bot answers as. Such a platform describes how in an `AccountSetup` on its
`PlatformSpec`; the admin page draws the onboarding from it
(`admin/web/accounts.py`), with no platform-specific page code.

Persisted in data/config.json as `platform_accounts`:

    {platform: {"active": id,
                "accounts": {id: {"name", "secret", "added_at", "renewed_at"}},
                "people": [username, ...]}}

`people` is who the bot answers there. These accounts can be messaged by anyone
in the world, while whoever is answered reaches the same tools and memories as
a member of a Discord server, so the default is nobody.

Secrets are never logged, and only `active_secret` / `secrets` return one.
"""
from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any, Awaitable, Callable

from bananabot import persisted_state
from bananabot.log import get_logger

log = get_logger(__name__)

_KEY = "platform_accounts"

MAX_SECRET_CHARS = 1000
MAX_PEOPLE = 500
MAX_NAME_CHARS = 100


@dataclass(frozen=True)
class AccountInfo:
    """Who a secret belongs to, as the platform itself reports it."""

    id: str  # native id, stable across renames
    name: str


@dataclass(frozen=True)
class SetupStep:
    """One thing the operator does on the platform's side before connecting."""

    title: str
    text: str
    link: str = ""  # an https URL, opened in a new tab
    link_label: str = ""


@dataclass(frozen=True)
class AccountSetup:
    # Asks the platform whose secret this is and whether it can be used; raises
    # ValueError with a message for the operator when it cannot.
    verify: Callable[[str], Awaitable[AccountInfo]]
    secret_label: str = "Access token"
    steps: tuple[SetupStep, ...] = ()
    notes: tuple[str, ...] = ()  # what the platform will not let the bot do


@dataclass(frozen=True)
class Account:
    """A connected account, without its secret."""

    id: str
    name: str
    added_at: float
    renewed_at: float
    active: bool


# ── Reading ───────────────────────────────────────────────────────────────────

def _clean(entry: Any) -> dict:
    """A platform's entry with every part in its expected shape, whatever a
    hand-edited file holds."""
    entry = entry if isinstance(entry, dict) else {}
    accounts = entry.get("accounts")
    accounts = {
        str(k): v for k, v in (accounts if isinstance(accounts, dict) else {}).items()
        if isinstance(v, dict) and isinstance(v.get("secret"), str) and v["secret"]
    }
    people = entry.get("people")
    active = entry.get("active")
    return {
        "active": active if active in accounts else "",
        "accounts": accounts,
        "people": [p for p in (people if isinstance(people, list) else []) if isinstance(p, str)],
    }


def _entry(platform: str) -> dict:
    return _clean(persisted_state.load_dict(_KEY).get(platform))


def _number(value: Any) -> float:
    return float(value) if isinstance(value, (int, float)) and not isinstance(value, bool) else 0.0


def accounts(platform: str) -> list[Account]:
    """Every connected account, by name."""
    entry = _entry(platform)
    found = [
        Account(
            id=aid, name=str(a.get("name") or aid), added_at=_number(a.get("added_at")),
            renewed_at=_number(a.get("renewed_at")), active=aid == entry["active"],
        )
        for aid, a in entry["accounts"].items()
    ]
    return sorted(found, key=lambda a: a.name.casefold())


def active(platform: str) -> Account | None:
    """The account the bot runs as, or None when none was chosen."""
    return next((a for a in accounts(platform) if a.active), None)


def active_secret(platform: str) -> str | None:
    entry = _entry(platform)
    account = entry["accounts"].get(entry["active"])
    return account["secret"] if account else None


def secrets(platform: str) -> list[str]:
    """Every stored secret, so messages can be scrubbed of them."""
    return [a["secret"] for a in _entry(platform)["accounts"].values()]


def people(platform: str) -> list[str]:
    """Usernames the bot answers, lower case."""
    return _entry(platform)["people"]


def is_allowed(platform: str, username: str) -> bool:
    return bool(username) and username.casefold() in people(platform)


# ── Changing ──────────────────────────────────────────────────────────────────

def _modify(platform: str, change: Callable[[dict], None]) -> None:
    def apply(raw):
        stored = dict(raw) if isinstance(raw, dict) else {}
        entry = _clean(stored.get(platform))
        change(entry)
        stored[platform] = entry
        return stored

    persisted_state.modify_checked(_KEY, apply)


def check_secret(secret: str) -> str:
    """`secret` trimmed, or ValueError when it cannot be one."""
    secret = secret.strip()
    if not secret:
        raise ValueError("Paste the access token first.")
    if len(secret) > MAX_SECRET_CHARS or any(ord(c) <= 32 or ord(c) >= 127 for c in secret):
        raise ValueError("That does not look like an access token.")
    return secret


def connect(platform: str, info: AccountInfo, secret: str) -> bool:
    """Store a verified account (again, to replace its secret). The first one
    becomes the active one; returns whether this account is active."""
    secret = check_secret(secret)
    now = time.time()
    outcome = {"active": False}

    def change(entry: dict) -> None:
        entry["accounts"][info.id] = {
            "name": info.name, "secret": secret, "added_at": now, "renewed_at": now,
        }
        entry["active"] = entry["active"] or info.id
        outcome["active"] = entry["active"] == info.id

    _modify(platform, change)
    log.info(f"{platform}: account @{info.name} connected by admin.")
    return outcome["active"]


def select(platform: str, account_id: str) -> None:
    def change(entry: dict) -> None:
        if account_id not in entry["accounts"]:
            raise ValueError("That account is not connected.")
        entry["active"] = account_id

    _modify(platform, change)
    log.info(f"{platform}: active account changed by admin (applies on restart).")


def remove(platform: str, account_id: str) -> None:
    """Forget an account and its secret. Removing the active one leaves none
    chosen: another account is never put to use without being picked."""
    def change(entry: dict) -> None:
        if entry["accounts"].pop(account_id, None) is None:
            raise ValueError("That account is not connected.")
        if entry["active"] == account_id:
            entry["active"] = ""

    _modify(platform, change)
    log.info(f"{platform}: an account was removed by admin.")


def renew(platform: str, account_id: str, old_secret: str, new_secret: str) -> bool:
    """Store a renewed secret, unless the operator replaced or removed the
    account in the meantime. Returns whether it was stored."""
    stored = {"ok": False}

    def change(entry: dict) -> None:
        account = entry["accounts"].get(account_id)
        if account is not None and account["secret"] == old_secret:
            entry["accounts"][account_id] = {**account, "secret": new_secret, "renewed_at": time.time()}
            stored["ok"] = True

    _modify(platform, change)
    return stored["ok"]


def set_people(platform: str, text: str) -> list[str]:
    """Replace who the bot answers, from usernames separated by spaces, commas
    or new lines (a leading @ is dropped). Returns the stored list."""
    names: list[str] = []
    for raw in text.replace(",", " ").split():
        name = raw.lstrip("@").casefold()
        if not name or len(name) > MAX_NAME_CHARS or not all(c.isalnum() or c in "._-" for c in name):
            raise ValueError(f"{raw[:MAX_NAME_CHARS]!r} is not a username.")
        if name not in names:
            names.append(name)
    if len(names) > MAX_PEOPLE:
        raise ValueError(f"At most {MAX_PEOPLE} people can be listed.")
    _modify(platform, lambda entry: entry.__setitem__("people", names))
    log.info(f"{platform}: {len(names)} people are answered (set by admin).")
    return names
