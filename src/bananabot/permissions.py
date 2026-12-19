"""
permissions.py — Role checks.

Admins are namespaced ids ("discord:123", "telegram:456") persisted under
`admin_ids` in config.json (code default: none) and edited on the web admin's
Settings page. The legacy ADMIN_USER_ID setting still counts as the Discord
admin `discord:<n>`, so a deployment that has it keeps its admin with no
change; that one cannot be removed from the page. Admins are the only users
allowed to load/unload models and to curate the knowledge base — everyone
else just uses whatever is loaded and whatever the bot has been told.
"""
from __future__ import annotations

import re

import discord

from bananabot import persisted_state
from bananabot.config import config
from bananabot.log import get_logger
from bananabot.platform.model import ensure_id, make_id, split_id

log = get_logger(__name__)

_KEY = "admin_ids"
_PLATFORM_RE = re.compile(r"[a-z0-9_-]+")


def normalize_admin_id(raw: object) -> str:
    """A canonical namespaced id (platform lowercased), or ValueError saying
    what is wrong."""
    text = raw.strip() if isinstance(raw, str) else ""
    try:
        platform, native = split_id(text)
    except ValueError:
        raise ValueError("Use a namespaced id such as discord:123456789.") from None
    platform = platform.lower()
    if not _PLATFORM_RE.fullmatch(platform) or not native.strip() or any(c.isspace() for c in native):
        raise ValueError("Use a namespaced id such as discord:123456789.")
    return make_id(platform, native)


_cache: tuple[tuple, list[str]] | None = None


def _parse(raw: object) -> list[str]:
    """The valid, canonical admin ids in a persisted list. A platform this build
    knows gets its own id form (`normalize_user_id`); an id for one it does not
    know is kept as normalised. Malformed entries are skipped."""
    from bananabot.platform import catalog

    found: list[str] = []
    for entry in raw if isinstance(raw, list) else []:
        try:
            pid = normalize_admin_id(entry)
            platform, native = split_id(pid)
            spec = catalog.specs().get(platform)
            if spec is not None and spec.normalize_user_id is not None:
                pid = make_id(platform, spec.normalize_user_id(native))
        except ValueError:
            log.warning(f"Ignoring invalid admin id {entry!r} in {_KEY}.")
            continue
        if pid not in found:
            found.append(pid)
    return found


def persisted_admins() -> list[str]:
    """The admins saved on the admin page. Parsed once per change of config.json
    (by this process or another), not on every call."""
    global _cache
    sig = persisted_state.config_signature()
    if _cache is None or _cache[0] != sig:
        _cache = (sig, _parse(persisted_state._load_all().get(_KEY)))
    return list(_cache[1])


def legacy_admin() -> str | None:
    """The ADMIN_USER_ID admin as `discord:<n>`, if that setting exists."""
    legacy = getattr(config, "admin_user_id", None)
    return make_id("discord", legacy) if legacy is not None else None


def invalid_legacy_admin() -> str:
    """The raw ADMIN_USER_ID when it is set but is not a number (it is ignored)."""
    import os

    raw = os.getenv("ADMIN_USER_ID", "").strip()
    return raw if raw and getattr(config, "admin_user_id", None) is None else ""


def effective_admins() -> set[str]:
    admins = set(persisted_admins())
    legacy = legacy_admin()
    if legacy:
        admins.add(legacy)
    return admins


def _canonical(raw: object) -> str:
    """`normalize_admin_id` plus the platform's own id form, when it has one."""
    from bananabot.platform import catalog

    pid = normalize_admin_id(raw)
    platform, native = split_id(pid)
    spec = catalog.specs().get(platform)
    if spec is not None and spec.normalize_user_id is not None:
        pid = make_id(platform, spec.normalize_user_id(native))
    return pid


def add_admin(raw: str) -> str:
    """Persist one more admin; returns its canonical id. Raises ValueError."""
    from bananabot.platform import catalog

    pid = normalize_admin_id(raw)
    platform = split_id(pid)[0]
    if platform not in catalog.specs():
        known = ", ".join(sorted(catalog.specs()))
        raise ValueError(f"Unknown platform {platform!r}; known: {known}.")
    pid = _canonical(pid)
    if pid == legacy_admin():
        raise ValueError(f"{pid} is already an admin (from legacy config).")

    def change(raw):
        current = _parse(raw)
        if pid in current:
            raise ValueError(f"{pid} is already an admin.")
        return sorted({*current, pid})

    persisted_state.modify_checked(_KEY, change)
    log.info(f"Admin {pid} added by admin.")
    return pid


def remove_admin(raw: str) -> str:
    """Remove a persisted admin. The legacy one cannot be removed here."""
    try:
        pid = _canonical(raw)
    except ValueError:
        pid = normalize_admin_id(raw)

    def change(stored):
        current = _parse(stored)
        if pid not in current:
            if pid == legacy_admin():
                raise ValueError(f"{pid} comes from legacy config and cannot be removed here.")
            raise ValueError(f"{pid} is not an admin.")
        return sorted(set(current) - {pid})

    persisted_state.modify_checked(_KEY, change)
    log.info(f"Admin {pid} removed by admin.")
    return pid


def is_admin(user_id: int | str) -> bool:
    """Whether this user is an admin.

    Accepts a bare Discord id (int; `ensure_id` documents that default) or a
    namespaced id; the platform part is case-insensitive.
    """
    try:
        pid = _canonical(ensure_id(user_id))
    except ValueError:
        return False
    return pid in effective_admins()


async def deny_non_admin(interaction: discord.Interaction) -> bool:
    """Reject a non-admin with an ephemeral notice. True if it was rejected.

    A plain guard rather than an `app_commands.check`: a failing check raises
    CheckFailure, and with no error handler registered the caller just sees
    Discord's generic "interaction failed" instead of being told why.
    """
    if is_admin(interaction.user.id):
        return False
    await interaction.response.send_message("🚫 Admin only.", ephemeral=True)
    return True
