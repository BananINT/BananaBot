"""convert.py — Instagram's message JSON to the neutral model, and text sizing."""
from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

from bananabot.platform.instagram import PLATFORM
from bananabot.platform.instagram.api import parse_time
from bananabot.interfaces.messages import Attachment, Conversation, Message, User, make_id

# "Message text must be UTF-8 and be a 1000 bytes or less."
MAX_TEXT_BYTES = 1000

_EXTENSIONS = {"image": ".jpg", "video": ".mp4", "audio": ".m4a"}


def conversation_for(person_id: str, name: str = "") -> Conversation:
    """The DM with one person. It is named by *their* id, not Instagram's
    conversation id: that is what a message is sent to, so a stored id (a
    reminder's, say) is enough to write to them."""
    return Conversation(id=make_id(PLATFORM, person_id), kind="dm", name=name)


def _attachments(message_id: str, raw: Any) -> tuple[Attachment, ...]:
    rows = raw.get("data") if isinstance(raw, dict) else None
    found: list[Attachment] = []
    for n, row in enumerate(rows if isinstance(rows, list) else []):
        if not isinstance(row, dict):
            continue
        url = str(row.get("file_url") or "")
        mime = str(row.get("mime_type") or "")
        for key, kind in (("image_data", "image/jpeg"), ("video_data", "video/mp4")):
            data = row.get(key)
            if isinstance(data, dict) and data.get("url"):
                url, mime = str(data["url"]), mime or kind
        if not url.startswith("https://"):
            continue
        family = mime.split("/")[0]
        size = row.get("size")
        found.append(Attachment(
            id=f"{make_id(PLATFORM, message_id)}/{n}",
            filename=str(row.get("name") or f"{family or 'file'}{n + 1}{_EXTENSIONS.get(family, '')}"),
            content_type=mime, size=size if isinstance(size, int) else 0, url=url,
            is_voice=family == "audio",
        ))
    return tuple(found)


def to_message(raw: dict, *, me: User, own_ids: frozenset[str]) -> Message | None:
    """One message from the Conversations API, or None when it does not say who
    wrote it (Instagram withholds deleted and unavailable messages that way)."""
    sender = raw.get("from")
    sender_id = str(sender.get("id") or "") if isinstance(sender, dict) else ""
    if not sender_id:
        return None
    name = str(sender.get("username") or sender_id)
    ours = sender_id in own_ids or name.casefold() == me.name.casefold()
    if ours:
        to = raw.get("to")
        rows = to.get("data") if isinstance(to, dict) else None
        other = rows[0] if isinstance(rows, list) and rows and isinstance(rows[0], dict) else {}
        person, person_name = str(other.get("id") or ""), str(other.get("username") or "")
        if not person:
            return None
        author = me
    else:
        person, person_name = sender_id, name
        author = User(make_id(PLATFORM, sender_id), name)
    text = raw.get("message")
    return Message(
        id=make_id(PLATFORM, raw["id"]),
        conversation=conversation_for(person, person_name),
        author=author,
        text=text if isinstance(text, str) else "",
        created_at=parse_time(raw.get("created_time")) or datetime.now(timezone.utc),
        attachments=_attachments(str(raw["id"]), raw.get("attachments")),
        raw=raw,
    )


def split_text(text: str, limit: int = MAX_TEXT_BYTES) -> list[str]:
    """`text` in pieces of at most `limit` UTF-8 bytes, cut at a line or word
    end where there is one. The core sizes messages in characters; accents and
    emoji take several bytes each."""
    pieces: list[str] = []
    rest = text.strip()
    while len(rest.encode("utf-8")) > limit:
        head = rest.encode("utf-8")[:limit].decode("utf-8", "ignore")
        cut = max(head.rfind("\n"), head.rfind(" "))
        if cut < len(head) // 2:
            cut = len(head)
        pieces.append(rest[:cut].rstrip())
        rest = rest[cut:].lstrip()
    if rest:
        pieces.append(rest)
    return [p for p in pieces if p]
