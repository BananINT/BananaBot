"""
convert.py — `discord.py` objects to the neutral model.

Everything uses `getattr` with a default rather than isinstance checks: the
tests (and a few callers) hand in lightweight fakes, and a conversion that
raises on a missing optional attribute would turn a cosmetic gap into a
failed request.
"""
from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

import discord

from bananabot.platform.discord import PLATFORM
from bananabot.interfaces.messages import (
    Attachment,
    Conversation,
    Message,
    User,
    ensure_id,
    make_id,
)


def to_user(user: Any) -> User:
    name = (
        getattr(user, "display_name", None)
        or getattr(user, "name", None)
        or str(getattr(user, "id", ""))
    )
    return User(
        id=make_id(PLATFORM, user.id),
        name=name,
        is_bot=bool(getattr(user, "bot", False)),
    )


def _is_nsfw(channel: Any) -> bool:
    """`is_nsfw()` when the channel has one, else the `nsfw` attribute; False
    on any failure (SFW is the safe default, and what the old check returned)."""
    try:
        method = getattr(channel, "is_nsfw", None)
        if callable(method):
            return bool(method())
        return bool(getattr(channel, "nsfw", False))
    except Exception:
        return False


def to_conversation(channel: Any) -> Conversation:
    """A DM, a thread (which knows its parent), or anything else as a group."""
    if channel is None:  # a fake or a partial object with no channel at all
        return Conversation(make_id(PLATFORM, 0), "group")
    cid = make_id(PLATFORM, getattr(channel, "id", 0))
    name = getattr(channel, "name", None) or ""
    parent_id = getattr(channel, "parent_id", None)
    nsfw = _is_nsfw(channel)
    # discord.Thread is the only channel type with both a parent and an owner.
    if parent_id is not None and hasattr(channel, "owner_id"):
        return Conversation(cid, "thread", make_id(PLATFORM, parent_id), name, nsfw)
    if getattr(channel, "guild", "x") is None:
        return Conversation(cid, "dm", None, name, nsfw)
    return Conversation(cid, "group", None, name, nsfw)


def to_attachment(attachment: Any) -> Attachment:
    """A neutral attachment whose `fetch` is the existing download path.

    The download goes through `attachments._download` (size cap, shared
    session, chunked read) rather than `discord.Attachment.read()`, so the
    cap and the error messages stay exactly what they were. `raw` keeps the
    original for the few Discord-only callers.
    """
    if isinstance(attachment, Attachment):
        return attachment

    neutral: Attachment

    async def fetch() -> bytes:
        from bananabot.pipeline.attachments import _download

        return await _download(neutral)

    is_voice = getattr(attachment, "is_voice_message", None)
    duration = getattr(attachment, "duration", None)
    neutral = Attachment(
        id=str(getattr(attachment, "id", "") or ""),
        filename=attachment.filename,
        content_type=getattr(attachment, "content_type", None) or "",
        size=int(getattr(attachment, "size", 0) or 0),
        url=getattr(attachment, "url", "") or "",
        is_voice=bool(is_voice()) if callable(is_voice) else False,
        duration=float(duration) if isinstance(duration, (int, float)) else None,
        raw=attachment,
        _fetch=fetch,
    )
    return neutral


def to_message(
    message: Any, *, bot_id: int | str | None = None, _with_parent: bool = True
) -> Message:
    """`bot_id` (native or namespaced) says which author is us, which decides
    whether embeds are rendered into `extras`: ours carry footers that must
    not re-enter as context."""
    from bananabot.platform.discord.extras import message_extras

    edited = getattr(message, "edited_at", None)
    own = False
    if bot_id is not None:
        own = make_id(PLATFORM, message.author.id) == ensure_id(bot_id, PLATFORM)
    reference = getattr(message, "reference", None)
    reply_id = getattr(reference, "message_id", None) if reference else None
    created = getattr(message, "created_at", None) or datetime.now(timezone.utc)
    resolved = getattr(reference, "resolved", None) if reference else None
    parent = (
        to_message(resolved, bot_id=bot_id, _with_parent=False)
        if _with_parent and isinstance(resolved, discord.Message)
        else None
    )
    return Message(
        id=make_id(PLATFORM, getattr(message, "id", 0)),
        conversation=to_conversation(message.channel),
        author=to_user(message.author),
        text=getattr(message, "clean_content", None) or getattr(message, "content", "") or "",
        created_at=created,
        mentions=tuple(to_user(m) for m in getattr(message, "mentions", None) or ()),
        reply_to=make_id(PLATFORM, reply_id) if reply_id else None,
        attachments=tuple(to_attachment(a) for a in getattr(message, "attachments", None) or ()),
        extras=message_extras(message, own=own),
        edited_at=edited if isinstance(edited, datetime) else None,
        reply_parent=parent,
        raw=message,
    )
