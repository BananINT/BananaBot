"""
How one request's answer gets back to the conversation: unlike
`PlatformAdapter.send`, it may go through the interaction that asked, is edited
while the model streams, may hang a trace thread off its first message, and
reports failures privately.

What callers may rely on:

  - `send_first` / `send_next` always work.
  - `capabilities` uses the same names as the adapter's.
  - `can_edit` False: the live view runs buffered; nothing goes out while the
    model streams and each finished page is sent exactly once at the end.
  - `can_thread` False (no threads, or none in this conversation, as in a
    Discord DM): the trace is not posted.

A sink implementing only the abstract methods is a complete, plain reply path.
"""
from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Iterator, Protocol

from bananabot.interfaces.adapter import Content, Limits, PlatformAdapter
from bananabot.interfaces.messages import Conversation, MessageRef, PlatformObject, User
from bananabot.interfaces.request import RequestContext, bind_request

log = logging.getLogger(__name__)

# How much of a message a page may *commit*, below the hard cap: room for the
# trailing status line while streaming and for the footer at finalize.
CHUNK_MARGIN = 100


@dataclass(frozen=True)
class SentMessage:
    """A message the sink sent: a neutral pointer plus the platform's own
    object (`raw`) for the hooks and tools that are platform-specific."""

    ref: MessageRef
    raw: PlatformObject | None = None


class MessageGone(Exception):
    """Raised by `ReplySink.edit` when the message being edited no longer
    exists (deleted mid-generation). The caller sends a fresh one instead."""


class EmptyMessageRejected(Exception):
    """Raised by `send_first`/`send_next` when the platform refused the
    message for being empty. The caller retries with a placeholder."""


class CancelledOperation(Protocol):
    """A cancelled generation: who asked for it and who stopped it (ids are
    native ints or namespaced strings)."""

    requester_id: int | str
    requester_name: str
    aborted_by_id: int | str | None
    aborted_by_name: str


class ReplySink(ABC):
    """Where one request's reply goes."""

    limits: Limits
    # Capability names (see `capabilities.CAPABILITIES` in platform/). A sink that
    # sets none is the plain case: no edits, no threads.
    capabilities: frozenset[str] = frozenset()
    # Whether this particular conversation can hold a thread, on a platform
    # that has them at all. Only meaningful together with "Threads".
    thread_here: bool = True
    requester: User | None = None
    conversation: Conversation
    adapter: PlatformAdapter | None = None
    # The bot's name on this platform (what the guild renamed it to, say), for
    # the opening notice and the transcript; empty = use the default.
    bot_name: str = ""
    # Whether the platform already shows its own "working on it" indicator for
    # this request (a Discord interaction's "thinking" bubble), so none is
    # started. False: a typing loop is run.
    shows_progress: bool = False

    # ── What the platform can do ──────────────────────────────────────────

    @property
    def can_edit(self) -> bool:
        return "Editable" in self.capabilities

    @property
    def can_thread(self) -> bool:
        return "Threads" in self.capabilities and self.thread_here

    # ── Sizes ─────────────────────────────────────────────────────────────

    @property
    def hard_limit(self) -> int:
        """Longest message the platform will take."""
        return self.limits.max_message_len

    @property
    def chunk_limit(self) -> int:
        """Longest a page may commit while streaming; see `CHUNK_MARGIN`."""
        return self.limits.max_message_len - CHUNK_MARGIN

    # ── Keys the request machinery still files things under ───────────────

    @property
    def channel_key(self) -> int | str:
        """What the queue, the op registry and the persona lookup key this
        conversation by. A platform whose ids were always ints (Discord) keeps
        returning the int those callers have always been given; anything else
        gets the namespaced string, which `ensure_id` passes through."""
        return self.conversation.id

    @property
    def requester_key(self) -> int | str:
        return self.requester.id if self.requester is not None else ""

    @property
    def anchor_native_id(self) -> int:
        """The id of the message this request answers, when the history
        window doesn't supply an anchor of its own (0 = none)."""
        return 0

    # ── Sending ───────────────────────────────────────────────────────────

    @abstractmethod
    async def send_first(self, content: Content) -> SentMessage:
        """The reply's first message. May raise `EmptyMessageRejected`."""

    @abstractmethod
    async def send_next(self, content: Content) -> SentMessage:
        """Any message after the first. May raise `EmptyMessageRejected`."""

    async def edit(self, sent: SentMessage, content: Content) -> SentMessage:
        """Replace a sent message's text (and add its files). Transient
        failures are the sink's to swallow — the next edit supersedes this
        one; `MessageGone` is the one the caller has to act on. Only called
        when `can_edit`."""
        raise NotImplementedError

    def format_outgoing(self, text: str) -> str:
        """The platform's last touch on outgoing text: resolving mentions,
        escaping its own markup. Identity unless the platform has some."""
        return text

    async def typing_loop(self) -> None:
        """Keep a typing indicator alive until cancelled. Run as a task; the
        default has no indicator and returns at once."""
        return

    # ── Beyond the reply ──────────────────────────────────────────────────

    async def post_trace(self, first: SentMessage, name: str, text: str) -> None:
        """Attach the reasoning / tool-call trace to the reply.

        Only asked when `can_thread`. The default — for a platform that can't
        — drops it: the trace is a convenience, and a platform with no threads
        has no unobtrusive place to put a wall of log text (the inline tool
        block, when tools are shown, already covers the one part people ask
        for there). A sink may override this to post it however suits.
        """
        log.debug(f"No thread support; dropping the trace '{name}'.")

    async def notice_private(self, text: str) -> None:
        """Tell the requester something only they should see, falling back
        to the conversation if there is no private route."""
        raise NotImplementedError

    async def notice_ephemeral(self, text: str) -> None:
        """A notice visible to the requester inside the reply itself, for a
        platform that has such a thing (Discord ephemeral followups). The
        default does nothing."""

    async def notify_cancelled(self, op: CancelledOperation) -> None:
        """Tell the people involved that `op` was cancelled."""

    async def report_error(self, text: str, *, started: bool) -> None:
        """Report a failed request. `started` is whether any of the reply is
        already out, i.e. whether the failure can still take the place of it."""
        await self.notice_private(text)

    def environment_note(self) -> str:
        """A line for the system prompt saying where this is happening
        (channel, server). Empty when the platform has nothing to say."""
        return ""

    @contextmanager
    def bind_request(self, anchor_message_id: int = 0) -> Iterator[RequestContext]:
        """Bind the per-request context tools read (`current_request()`) for
        the duration of a generation. The default binds the neutral parts
        only; a platform adds its live handles to `native`."""
        with bind_request(
            RequestContext(adapter=self.adapter, conversation=self.conversation, requester=self.requester)
        ) as ctx:
            yield ctx
