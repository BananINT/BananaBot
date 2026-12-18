"""
request.py — the neutral per-request context.

A tool call is a bare function call with model-supplied arguments, so a tool
that needs to know who asked, where, or which platform it is running on can't
get that from its own parameters. `bind_request()` sets it for the duration of
one generation and `current_request()` reads it, the same way
reminder_tools.origin binds who asked.

Everything here is platform-neutral: namespaced ids, `User`/`Conversation`.
What only one platform can use (live SDK objects: a channel to send into, a
guild to look members up in) rides along in `native`, an opaque handle that
the platform's own tools unwrap (see `platform.discord.request`). A tool that
only needs "who asked" or "is there a conversation" never touches it.

A ContextVar rather than a module global, because generations for different
conversations run concurrently on the one engine and a tool run for one must
not see another's.
"""
from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import Any, Iterator

from bananabot.platform.adapter import PlatformAdapter
from bananabot.platform.capabilities import capabilities_of
from bananabot.platform.model import Conversation, User


@dataclass
class RequestContext:
    adapter: PlatformAdapter | None = None
    conversation: Conversation | None = None
    requester: User | None = None
    # Namespaced id of the message the request is anchored on; moves when a
    # history tool pages backwards.
    anchor_message_id: str | None = None
    # Messages this request's own lookups (search, catch-up, read_message)
    # returned with attachments, by message id and by attachment id. The
    # attachment tools look here first. Per request: what one requester was
    # allowed to see never leaks into another's lookups.
    seen: dict[Any, Any] = field(default_factory=dict)
    # Platform-specific handle object, for tools that only make sense there.
    native: Any = None

    @property
    def platform(self) -> str | None:
        return self.adapter.name if self.adapter is not None else None

    @property
    def requester_id_str(self) -> str:
        return self.requester.id if self.requester is not None else ""

    @property
    def capabilities(self) -> frozenset[str]:
        return capabilities_of(self.adapter) if self.adapter is not None else frozenset()


_NONE = RequestContext()
_CONTEXT: ContextVar[RequestContext] = ContextVar("bananabot_request_context", default=_NONE)


@contextmanager
def bind_request(ctx: RequestContext) -> Iterator[RequestContext]:
    token = _CONTEXT.set(ctx)
    try:
        yield ctx
    finally:
        _CONTEXT.reset(token)


def current_request() -> RequestContext:
    """The bound context, or a shared empty one when nothing is bound. Treat
    the empty one as read-only (`is_bound()` tells them apart)."""
    return _CONTEXT.get()


def is_bound() -> bool:
    return _CONTEXT.get() is not _NONE


def update_anchor(new_id: str) -> None:
    """Move the anchor in the current context (e.g. after paging history
    backwards). Mutates the shared object so tasks that inherited it see it."""
    ctx = _CONTEXT.get()
    if ctx is not _NONE:
        ctx.anchor_message_id = new_id


# What the image tools assumed before there was a platform to ask.
_DEFAULT_UPLOAD_BYTES = 10 * 1024 * 1024


def upload_limit(ctx: RequestContext | None = None) -> int:
    """Largest file the current conversation will accept, in bytes.

    Asks the adapter for a per-conversation figure (`upload_limit_for`, since
    e.g. a boosted Discord server allows more), then its flat
    `limits.max_upload_bytes`, then 10 MB when nothing is bound.
    """
    ctx = ctx or current_request()
    adapter = ctx.adapter
    if adapter is None:
        return _DEFAULT_UPLOAD_BYTES
    per_conversation = getattr(adapter, "upload_limit_for", None)
    if callable(per_conversation) and ctx.conversation is not None:
        return int(per_conversation(ctx.conversation))
    limits = getattr(adapter, "limits", None)
    return int(getattr(limits, "max_upload_bytes", _DEFAULT_UPLOAD_BYTES))
