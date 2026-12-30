"""
reply.py — how one request's answer gets back to the conversation.

`PlatformAdapter.send` is "say something somewhere". A *reply* is more than
that: it answers one particular request, so it may have to go through the
interaction that asked (Discord's original response / followups), it is edited
while the model streams, it may hang a trace thread off its first message, and
a failure is reported privately to whoever asked. All of that used to be
written against `discord.Interaction | discord.Message` inside generation.py
and live_view.py. A `ReplySink` is the one object those two talk to instead;
the platform supplies it (`platform.discord.reply.DiscordReplySink`) and
nothing above it needs to know which platform it is.

What the core may rely on from every sink, and what it must ask first:

  - `send_first` / `send_next` always work: the first message of the reply and
    each one after it.
  - `capabilities` — the same capability names the adapter reports
    (`platform.capabilities.capabilities_of`); the one vocabulary for what the
    platform can do. `can_edit` and `can_thread` are read off it:
  - `can_edit` — "Editable" in `capabilities`: can a sent message be changed?
    When False the live view runs *buffered*: nothing goes out while the model
    streams, and each finished page is sent exactly once at the end (see
    `LiveView`).
  - `can_thread` — "Threads" in `capabilities` *and* this conversation having
    somewhere to put one (a Discord DM does not): can a side thread hang off
    the reply's first message? When False the trace is not posted
    (`post_trace`'s default drops it).

Everything else has a safe default, so a sink that implements only the three
abstract methods is a complete — if plain — reply path.
"""
from __future__ import annotations

import asyncio
from abc import ABC, abstractmethod
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Awaitable, Callable, Iterator

from bananabot.log import get_logger
from bananabot.platform.adapter import Content, Limits
from bananabot.platform.model import Conversation, MessageRef, User
from bananabot.platform.request import RequestContext, bind_request

log = get_logger(__name__)

# How much of a message a page may *commit*, below the hard cap: room for the
# trailing status line while streaming and for the footer at finalize.
CHUNK_MARGIN = 100


@dataclass(frozen=True)
class SentMessage:
    """A message the sink sent: a neutral pointer plus the platform's own
    object (`raw`) for the hooks and tools that are platform-specific."""

    ref: MessageRef
    raw: Any = None


class MessageGone(Exception):
    """Raised by `ReplySink.edit` when the message being edited no longer
    exists (deleted mid-generation). The caller sends a fresh one instead."""


class EmptyMessageRejected(Exception):
    """Raised by `send_first`/`send_next` when the platform refused the
    message for being empty. The caller retries with a placeholder."""


class ReplySink(ABC):
    """Where one request's reply goes. See the module docstring."""

    limits: Limits
    # Capability names (see `platform.capabilities.CAPABILITIES`). A sink that
    # sets none is the plain case: no edits, no threads.
    capabilities: frozenset[str] = frozenset()
    # Whether this particular conversation can hold a thread, on a platform
    # that has them at all. Only meaningful together with "Threads".
    thread_here: bool = True
    requester: User | None = None
    conversation: Conversation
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

    async def notify_cancelled(self, op: Any) -> None:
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
            RequestContext(conversation=self.conversation, requester=self.requester)
        ) as ctx:
            yield ctx


# Streaming edits land many times a second; the record only needs the text the
# message ends up with, so an edit is written at most this often per message
# (the latest text wins and the last edit is always written).
EDIT_WRITE_SECONDS = 1.0


class _Flush:
    """One debounced write of an edited message into the record."""

    __slots__ = ("write", "task", "writing")

    def __init__(self, write: Callable[[], Awaitable[None]]) -> None:
        self.write = write
        self.task: asyncio.Task | None = None
        self.writing = False  # past the sleep: a write is already under way


# Every debounced write still waiting, across all sinks, so shutdown can find
# them (`drain_recordings`).
_flushes: set[_Flush] = set()


async def drain_recordings() -> None:
    """Write every pending debounced edit now, ending the waits. Called at
    shutdown so the last text of a streamed reply is not lost to the delay;
    a write already under way is let finish. Never raises."""
    pending = list(_flushes)
    for flush in pending:
        if not flush.writing and flush.task is not None:
            flush.task.cancel()
    for flush in pending:
        if not flush.writing:
            try:
                await flush.write()
            except Exception as exc:
                log.debug(f"Could not write a pending edit: {exc}")
    tasks = [f.task for f in pending if f.task is not None]
    if tasks:
        await asyncio.gather(*tasks, return_exceptions=True)


async def record_sent(
    adapter: object, conversation: "Conversation", ref: MessageRef, text: str,
    *, hidden: bool = False,
) -> None:
    """Write a message we sent into the record, for a platform without
    `History` (a no-op for one with it). Never raises."""
    from bananabot.platform import record
    from bananabot.platform.capabilities import History
    from bananabot.platform.model import Conversation, Message

    if isinstance(adapter, History) or not record.enabled():
        return
    try:
        if conversation.id != ref.conversation_id:
            conversation = Conversation(ref.conversation_id, conversation.kind)
        await record.record(
            Message(
                id=ref.id,
                conversation=conversation,
                author=adapter.self_user,  # type: ignore[attr-defined]
                text=text,
                created_at=datetime.now(timezone.utc),
            ),
            hidden=hidden,
        )
    except Exception as exc:
        log.debug(f"Could not record our message: {exc}")


def recording(sink: ReplySink, adapter: object, *, hidden: bool = False) -> ReplySink:
    """Make `sink` write what it sends into the message record, when the
    platform cannot be asked for its history (no `History`): without this the
    bot's own replies would be missing from the context it is later given.

    A platform with `History` is returned untouched (its history already
    holds our replies; on Discord the gateway cog records them). Sends are
    written at once; edits are coalesced (`EDIT_WRITE_SECONDS`) so only the
    final text is stored. Idempotent. `hidden` keeps what is sent out of the
    model's history (the answer to a `!name` command).
    """
    from bananabot.platform.capabilities import History

    if (
        isinstance(adapter, History)
        or getattr(sink, "_records_replies", False)
        or not all(hasattr(sink, n) for n in ("send_first", "send_next", "edit"))
    ):
        return sink

    pending: dict[str, tuple[SentMessage, str]] = {}
    flushers: dict[str, _Flush] = {}

    async def write(key: str) -> None:
        flushers.pop(key, None)
        entry = pending.pop(key, None)
        if entry is not None:
            await record_sent(adapter, sink.conversation, entry[0].ref, entry[1], hidden=hidden)

    async def flush(key: str, handle: _Flush) -> None:
        await asyncio.sleep(EDIT_WRITE_SECONDS)
        handle.writing = True
        await write(key)

    def wrap(name: str, content_index: int, *, coalesce: bool) -> None:
        original = getattr(sink, name)

        async def wrapped(*args, **kwargs):
            sent = await original(*args, **kwargs)
            content = args[content_index] if len(args) > content_index else kwargs.get("content")
            if isinstance(sent, SentMessage) and isinstance(content, Content):
                if coalesce:
                    pending[sent.ref.id] = (sent, content.text)
                    if sent.ref.id not in flushers:
                        key = sent.ref.id
                        handle = _Flush(lambda key=key: write(key))
                        handle.task = asyncio.get_running_loop().create_task(flush(key, handle))
                        flushers[key] = handle
                        _flushes.add(handle)
                        handle.task.add_done_callback(lambda _t, h=handle: _flushes.discard(h))
                else:
                    pending.pop(sent.ref.id, None)
                    await record_sent(adapter, sink.conversation, sent.ref, content.text, hidden=hidden)
            return sent

        setattr(sink, name, wrapped)

    wrap("send_first", 0, coalesce=False)
    wrap("send_next", 0, coalesce=False)
    wrap("edit", 1, coalesce=True)
    sink._records_replies = True  # type: ignore[attr-defined]
    return sink
