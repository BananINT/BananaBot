"""
tools/attachment_lookup.py — the one way a tool finds a channel attachment.

Every attachment tag the model sees carries the attachment's Discord id
(`<IMAGE image.png id=1234…></IMAGE>`, see context.Blob), and that id is the
handle tools take. A filename is not one: Discord names every pasted
screenshot `image.png`, so "the image.png" in a busy channel is a dozen
different pictures, and a lookup that quietly picks the newest of them
answers about the wrong one with full confidence.

A filename is still accepted, because models do pass one — but only when it
names exactly one attachment in reach. Otherwise the error lists the
candidates with their ids, posters and times, so the next call can be exact.

recall_attachment, ocr_image, sandbox_load_discord_file and remember all
used to carry their own copy of this search, with different depths and
different matching rules, so one name could resolve to different files
depending on which tool asked.
"""
from __future__ import annotations

import re
from typing import Any, NamedTuple

import discord

from bananabot.log import get_logger

log = get_logger(__name__)

# Deep enough to reach past the ambient window the model was shown
# (context.DEFAULT_AMBIENT_MESSAGES) and anything recall_history paged in;
# bounded so a bogus id doesn't walk the entire channel.
HISTORY_SEARCH_LIMIT = 200

# Candidates listed in an error. Enough to choose between, short enough that
# the error doesn't become the biggest thing in the turn.
MAX_LISTED = 8

# A Discord snowflake: 17–20 digits, wherever it sits in what was passed —
# a bare id, `id=…`, or the whole tag copied out of the prompt.
_SNOWFLAKE = re.compile(r"(?<!\d)(\d{17,20})(?!\d)")

_IMAGE_EXTS = (".png", ".jpg", ".jpeg", ".gif", ".webp", ".bmp")


class Found(NamedTuple):
    attachment: discord.Attachment
    message: discord.Message


def is_image(attachment: discord.Attachment) -> bool:
    ctype = (attachment.content_type or "").lower()
    return ctype.startswith("image/") or attachment.filename.lower().endswith(_IMAGE_EXTS)


def poster(message: discord.Message) -> str:
    return getattr(getattr(message, "author", None), "display_name", "") or "unknown"


def _describe(found: Found) -> str:
    """`id=… image.png (Alice, <t:…:R>)` — enough to pick one by."""
    when = getattr(found.message, "created_at", None)
    stamp = f", <t:{int(when.timestamp())}:R>" if when else ""
    return f"id={found.attachment.id} {found.attachment.filename} ({poster(found.message)}{stamp})"


def _clean_name(raw: str) -> str:
    cleaned = (raw or "").strip().strip("\"'`").strip("<>").strip()
    for prefix in ("IMAGE ", "FILE ", "AUDIO "):
        if cleaned.startswith(prefix):
            cleaned = cleaned[len(prefix):].strip()
    if cleaned.startswith("name="):
        cleaned = cleaned[5:].strip("\"'")
    return "" if cleaned in ("IMAGE", "FILE", "AUDIO") else cleaned


async def find_attachment(channel: Any, ref: str) -> Found | str:
    """The attachment `ref` names, or an error string to hand the model as-is.

    `ref` is an attachment id (or a message id, when that message carries
    exactly one attachment). A filename resolves only if it is unambiguous.
    """
    if channel is None:
        return "Error: no channel to search from here."

    raw = str(ref or "").strip()
    if not raw:
        return "Error: no attachment given — pass the id from the attachment's tag."

    if (match := _SNOWFLAKE.search(raw)) is not None:
        return await _find_by_id(channel, int(match.group(1)))
    return await _find_by_name(channel, _clean_name(raw))


def _seen_by_this_request() -> list[Any]:
    from bananabot.platform.discord.request import current_discord as current

    unique = {m.id: m for m in current().seen.values()}
    return sorted(unique.values(), key=lambda m: m.id, reverse=True)


async def _find_by_id(channel: Any, wanted: int) -> Found | str:
    from bananabot.platform.discord.request import current_discord as current

    if (message := current().seen.get(wanted)) is not None:
        if message.id == wanted and len(message.attachments) == 1:
            return Found(message.attachments[0], message)
        for att in message.attachments:
            if att.id == wanted:
                return Found(att, message)
    recent: list[Found] = []
    try:
        async for message in channel.history(limit=HISTORY_SEARCH_LIMIT):
            if message.id == wanted and len(message.attachments) == 1:
                return Found(message.attachments[0], message)
            for att in message.attachments:
                if att.id == wanted:
                    return Found(att, message)
                if len(recent) < MAX_LISTED:
                    recent.append(Found(att, message))
    except Exception as exc:
        log.warning(f"Attachment lookup failed searching history: {exc}")
        return f"Error searching the channel for attachment {wanted}: {exc}"

    listing = "; ".join(_describe(f) for f in recent)
    return (
        f"Error: no attachment with id {wanted} in the last {HISTORY_SEARCH_LIMIT} messages."
        + (f" Recent attachments: {listing}." if listing else "")
    )


async def _find_by_name(channel: Any, name: str) -> Found | str:
    if not name:
        return "Error: no attachment given — pass the id from the attachment's tag."

    lower = name.lower()
    exact: list[Found] = []
    loose: list[Found] = []
    recent: list[Found] = []

    async def candidates():
        for message in _seen_by_this_request():
            yield message
        async for message in channel.history(limit=HISTORY_SEARCH_LIMIT):
            yield message

    counted: set[int] = set()
    try:
        async for message in candidates():
            for att in message.attachments:
                if att.id in counted:
                    continue
                counted.add(att.id)
                found = Found(att, message)
                att_lower = att.filename.lower()
                if att_lower == lower:
                    exact.append(found)
                elif lower in att_lower:
                    loose.append(found)
                if len(recent) < MAX_LISTED:
                    recent.append(found)
    except Exception as exc:
        log.warning(f"Attachment lookup failed searching history: {exc}")
        return f"Error searching the channel for '{name}': {exc}"

    matches = exact or loose
    if len(matches) == 1:
        return matches[0]
    if matches:
        listing = "; ".join(_describe(f) for f in matches[:MAX_LISTED])
        return (
            f"Error: {len(matches)} attachments match '{name}', so the name can't say which. "
            f"Call again with the id of the one you mean: {listing}."
        )

    listing = "; ".join(_describe(f) for f in recent)
    return (
        f"Error: no attachment matching '{name}' in the last {HISTORY_SEARCH_LIMIT} messages."
        + (f" Recent attachments: {listing}." if listing else "")
    )
