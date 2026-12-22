"""
account.py — the admin: one account, created in the dashboard, on no platform.

The admin signs in to the web admin page with a name and a password. Their chat
identities ("discord:123", "instagram:456") are *linked* to the account, and a
linked chat is what `permissions.is_admin` answers for: admin commands and
approvals work there.

  - `admin_account`: {"name", "password_hash"} (salted scrypt), absent until
    the account is created on /setup.
  - `admin_setup_code`: what /setup asks for, so that a stranger on the network
    cannot claim a new bot. `python -m bananabot.admin` prints it; it is
    deleted once used.
  - `admin_chats`: {namespaced id: display name}. A chat is linked by sending
    the bot `!link CODE` in a private message, with a one-time code from the
    Account page: having the code proves it is the admin, the message says
    which identity is theirs, on any platform.

All in config.json, re-read when it changes (the CLI is another process).
"""
from __future__ import annotations

import base64
import hashlib
import hmac
import secrets
import time

from bananabot import persisted_state
from bananabot.field_error import FieldError
from bananabot.log import get_logger
from bananabot.persisted_state import config_signature

log = get_logger(__name__)

_ACCOUNT_KEY = "admin_account"
_CODE_KEY = "admin_setup_code"
_CHATS_KEY = "admin_chats"
# What admins were before the account existed: dropped once taken over.
_OLD_KEYS = ("web_admin_token", "web_admin_password_hash")
_OLD_ADMINS_KEY = "admin_ids"

PASSWORD_MIN_LENGTH = 12
NAME_MAX_LENGTH = 40
LINK_CODE_SECONDS = 600
_SCRYPT_N, _SCRYPT_R, _SCRYPT_P, _SCRYPT_LEN = 2**14, 8, 1, 32
_CODE_ALPHABET = "ABCDEFGHJKLMNPQRSTUVWXYZ23456789"  # no 0/O or 1/I

# (signature, account, chats): one snapshot of config.json.
_cache: tuple[tuple, dict, dict[str, str]] | None = None
# (code, time it expires): the one link code in force, in memory only.
_link: tuple[str, float] | None = None


def _snapshot() -> tuple[tuple, dict, dict[str, str]]:
    global _cache
    signature = config_signature()
    if _cache is None or _cache[0] != signature:
        data = persisted_state._load_all()
        _cache = (signature, _clean_account(data.get(_ACCOUNT_KEY)), _clean_chats(data.get(_CHATS_KEY)))
    return _cache


def _clean_account(raw: object) -> dict:
    if isinstance(raw, dict) and all(isinstance(raw.get(k), str) and raw[k] for k in ("name", "password_hash")):
        return raw
    return {}


def _clean_chats(raw: object) -> dict[str, str]:
    return {k: str(v or "") for k, v in raw.items() if ":" in k} if isinstance(raw, dict) else {}


def reset_cache() -> None:
    """Forget the snapshot and the link code (tests point config at a fresh file)."""
    global _cache, _link
    _cache = _link = None


# ── The account ───────────────────────────────────────────────────────────────

def exists() -> bool:
    return bool(_snapshot()[1])


def name() -> str:
    return _snapshot()[1].get("name", "")


def fingerprint() -> str:
    """Changes with the password (its hash is salted), so a session tied to it
    ends when the password is changed or the account is reset."""
    return hashlib.sha256(_snapshot()[1].get("password_hash", "").encode()).hexdigest()


def _hash_password(password: str) -> str:
    if len(password) < PASSWORD_MIN_LENGTH:
        raise FieldError("new_password", f"The password must be at least {PASSWORD_MIN_LENGTH} characters.")
    salt = secrets.token_bytes(16)
    digest = hashlib.scrypt(password.encode(), salt=salt, n=_SCRYPT_N, r=_SCRYPT_R, p=_SCRYPT_P, dklen=_SCRYPT_LEN)
    salt_b64, digest_b64 = (base64.b64encode(b).decode() for b in (salt, digest))
    return f"scrypt${_SCRYPT_N}${_SCRYPT_R}${_SCRYPT_P}${salt_b64}${digest_b64}"


def _check_name(value: str) -> str:
    value = value.strip()
    if not value or len(value) > NAME_MAX_LENGTH:
        raise FieldError("name", f"Choose a name of 1 to {NAME_MAX_LENGTH} characters.")
    return value


def create(admin_name: str, password: str) -> None:
    """Create the account; ValueError if there is one already. Slow (scrypt)."""
    account = {"name": _check_name(admin_name), "password_hash": _hash_password(password)}

    def change(current: object) -> dict:
        if _clean_account(current):
            raise ValueError("The admin account already exists.")
        return account

    persisted_state.modify_checked(_ACCOUNT_KEY, change)
    persisted_state.replace_keys({}, removed=(_CODE_KEY, *_OLD_KEYS))
    log.info("The admin account was created.")


def update(admin_name: str, password: str = "") -> None:
    """Change the name, and the password unless it is blank. Slow (scrypt)."""
    changed = {"name": _check_name(admin_name)}
    if password:
        changed["password_hash"] = _hash_password(password)

    def change(current: object) -> dict:
        account = _clean_account(current)
        if not account:
            raise ValueError("There is no admin account.")
        return {**account, **changed}

    persisted_state.modify_checked(_ACCOUNT_KEY, change)
    log.info("The admin account was changed.")


def verify(admin_name: str, password: str) -> bool:
    """Whether these sign in. Slow (scrypt), and as slow for a wrong name."""
    account = _snapshot()[1]
    try:
        _, n, r, p, salt, expected = account["password_hash"].split("$")
        digest = hashlib.scrypt(
            password.encode(), salt=base64.b64decode(salt), n=int(n), r=int(r), p=int(p), dklen=_SCRYPT_LEN
        )
        right_password = hmac.compare_digest(digest, base64.b64decode(expected))
    except (KeyError, ValueError):
        return False
    right_name = hmac.compare_digest(
        admin_name.strip().casefold().encode(), account["name"].casefold().encode()
    )
    return right_name and right_password


def reset() -> str:
    """Forget the name and password (linked chats stay); returns the setup code
    for creating the account again. For an admin locked out, from the CLI."""
    code = secrets.token_urlsafe(16)
    persisted_state.save_checked(_CODE_KEY, code)
    persisted_state.remove_checked(_ACCOUNT_KEY)
    return code


def setup_code() -> str:
    """What /setup asks for; made and saved on first call."""
    code = persisted_state.load_str(_CODE_KEY)
    if not code:
        code = secrets.token_urlsafe(16)
        persisted_state.save_checked(_CODE_KEY, code)
    return code


def check_setup_code(submitted: str) -> bool:
    return not exists() and hmac.compare_digest(submitted.strip().encode(), setup_code().encode())


# ── Linked chats ──────────────────────────────────────────────────────────────

def chats() -> dict[str, str]:
    """The admin's chat identities: {namespaced id: display name}."""
    return dict(_snapshot()[2])


def is_linked(user_id: str) -> bool:
    return user_id in _snapshot()[2]


def new_link_code() -> str:
    """Make a one-time link code, replacing any earlier one."""
    global _link
    _link = ("".join(secrets.choice(_CODE_ALPHABET) for _ in range(10)), time.monotonic() + LINK_CODE_SECONDS)
    return _link[0]


def link_code() -> str:
    """The link code in force, "" when there is none."""
    return _link[0] if _link is not None and time.monotonic() < _link[1] else ""


def redeem_link_code(submitted: str, user_id: str, user_name: str = "") -> bool:
    """Link `user_id` if `submitted` is the code in force, which is then spent."""
    global _link
    code = link_code()
    if not code or not hmac.compare_digest(submitted.strip().upper().encode(), code.encode()):
        return False
    _link = None
    persisted_state.modify_checked(_CHATS_KEY, lambda raw: {**_clean_chats(raw), user_id: user_name})
    log.info(f"{user_id} was linked to the admin account.")
    return True


def unlink(user_id: str) -> None:
    def change(raw: object) -> dict:
        linked = _clean_chats(raw)
        if linked.pop(user_id, None) is None:
            raise ValueError("That chat is not linked.")
        return linked

    persisted_state.modify_checked(_CHATS_KEY, change)
    log.info(f"{user_id} was unlinked from the admin account.")


def import_old_admins() -> None:
    """Once, at the first start with accounts: the admins of before (the
    `admin_ids` list and ADMIN_USER_ID) become linked chats, so nobody loses
    access on the upgrade. Neither is read again after that."""
    import os

    if persisted_state.has_key(_CHATS_KEY):
        return
    old = persisted_state._load_all().get(_OLD_ADMINS_KEY)
    ids = [i for i in old if isinstance(i, str) and ":" in i] if isinstance(old, list) else []
    variable = os.getenv("ADMIN_USER_ID", "").strip()
    if variable.isdigit():
        ids.append(f"discord:{int(variable)}")
    if ids:
        persisted_state.replace_keys({_CHATS_KEY: dict.fromkeys(ids, "")}, removed=(_OLD_ADMINS_KEY,))
    if persisted_state.has_key(_CHATS_KEY):
        log.info(f"Linked {len(set(ids))} existing admin(s) to the admin account.")
