"""
The context of the request being generated: who asked, where, and on which
platform. A tool call gets only model-supplied arguments, so tools read it
with `current_request()`.

It is a ContextVar because generations for different conversations run
concurrently and a tool run for one must not see another's.
"""
from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import Any, Iterator

from bananabot.interfaces.adapter import PlatformAdapter
from bananabot.interfaces.messages import Conversation, PlatformObject, User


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
    native: PlatformObject | None = None

    @property
    def platform(self) -> str | None:
        return self.adapter.name if self.adapter is not None else None

    @property
    def requester_id_str(self) -> str:
        return self.requester.id if self.requester is not None else ""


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
