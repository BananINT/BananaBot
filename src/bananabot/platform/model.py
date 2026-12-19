"""
model.py — the neutral shapes the core reads instead of `discord.Message`.

Frozen dataclasses: a message record is something that happened, and the core
has no business mutating it. Whatever the platform's own object offers beyond
these fields rides along in `raw`, so a platform-specific tool can still reach
it — explicitly, and only there.

## Ids

Every id the core holds is a *namespaced string*, `"discord:123"`. Two
platforms can legitimately hand out the same number, and the core keys locks,
rate-limit buckets and context anchors by id; without a namespace one
platform's channel 5 would queue behind another's. Platform adapters convert
at the boundary (`make_id` going in, `native_int` coming out); persisted data
(the reminders database, config) keeps its native integers and is converted
where it is read.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Awaitable, Callable, Literal

ConversationKind = Literal["dm", "group", "thread"]


# ── Ids ───────────────────────────────────────────────────────────────────────

def make_id(platform: str, native: int | str) -> str:
    """`make_id("discord", 123)` -> `"discord:123"`."""
    return f"{platform}:{native}"


def ensure_id(value: int | str, platform: str = "discord") -> str:
    """A namespaced id from either form: a bare int is taken to be a native id
    on `platform` (Discord, for every existing caller), a string is assumed to
    be namespaced already. This is what lets in-memory keys move to namespaced
    ids without touching each of the callers that still hold an int. The
    default is Discord on purpose, because those callers are Discord's; new
    code passes a namespaced string (or `platform`) rather than a bare int."""
    return make_id(platform, value) if isinstance(value, int) else value


def split_id(pid: str) -> tuple[str, str]:
    """`"discord:123"` -> `("discord", "123")`. Raises on a bare, unnamespaced id."""
    platform, sep, native = pid.partition(":")
    if not sep or not platform or not native:
        raise ValueError(f"not a namespaced id: {pid!r}")
    return platform, native


def native_int(pid: str) -> int:
    """The integer inside a namespaced id, for platforms whose ids are ints
    (Discord). Raises ValueError when it isn't one."""
    return int(split_id(pid)[1])


# ── Entities ──────────────────────────────────────────────────────────────────

@dataclass(frozen=True)
class User:
    id: str
    name: str
    is_bot: bool = False


@dataclass(frozen=True)
class Conversation:
    """A place messages are exchanged: a DM, a channel/group, or a thread
    inside one. `parent_id` is the enclosing conversation for a thread."""

    id: str
    kind: ConversationKind
    parent_id: str | None = None
    name: str = ""
    # Age-restricted place; False (SFW) when unknown, so a platform without
    # the notion never unlocks adult content by accident.
    nsfw: bool = False


@dataclass(frozen=True)
class MessageRef:
    """Enough to point at a message again (to reply to it, edit it)."""

    id: str
    conversation_id: str


@dataclass(frozen=True)
class Attachment:
    """A file on a message.

    `fetch` is the platform's way of getting the bytes — an authenticated
    download, a CDN URL, whatever — stored as a callable so the core never has
    to know which. It enforces nothing: the size cap is the core's policy
    (`attachments._download`), applied before and while reading.
    `url` is kept for platforms where it is also the download address and for
    log-free display; it may be empty.
    """

    id: str
    filename: str
    content_type: str = ""
    size: int = 0
    url: str = ""
    is_voice: bool = False
    duration: float | None = None
    raw: Any = field(default=None, compare=False, repr=False)
    _fetch: Callable[[], Awaitable[bytes]] | None = field(
        default=None, compare=False, repr=False
    )

    async def fetch(self) -> bytes:
        if self._fetch is None:
            raise RuntimeError(f"attachment {self.filename} has no fetch hook")
        return await self._fetch()


@dataclass(frozen=True)
class Message:
    id: str
    conversation: Conversation
    author: User
    text: str
    created_at: datetime
    mentions: tuple[User, ...] = ()
    reply_to: str | None = None
    attachments: tuple[Attachment, ...] = ()
    # What `text` leaves out — a poll's live counts, another bot's rich embed —
    # rendered to text when the message was read, since neither can be asked
    # for again later. Already specific to who is reading: our own embeds are
    # left out (see platform.discord.extras).
    extras: str = ""
    edited_at: datetime | None = None
    # The message `reply_to` points at, when the platform delivered it along
    # with this one (Discord resolves it from cache) — saves a fetch. One level
    # only: the parent's own `reply_parent` is left empty.
    reply_parent: Message | None = field(default=None, compare=False, repr=False)
    raw: Any = field(default=None, compare=False, repr=False)
