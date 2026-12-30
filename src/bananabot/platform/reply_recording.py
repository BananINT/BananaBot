"""
Writes what the bot sends into the message record, for platforms whose history
cannot be asked for.
"""
from __future__ import annotations

import asyncio
from datetime import datetime, timezone
from typing import TYPE_CHECKING, Awaitable, Callable, ContextManager

from bananabot.interfaces.adapter import Content, Limits, PlatformAdapter
from bananabot.interfaces.capabilities import History
from bananabot.interfaces.messages import Conversation, MessageRef, User
from bananabot.interfaces.reply import CancelledOperation, ReplySink, SentMessage
from bananabot.log import get_logger

if TYPE_CHECKING:
    from bananabot.interfaces.request import RequestContext

log = get_logger(__name__)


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
    from bananabot.interfaces.messages import Message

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


class _RecordingSink(ReplySink):
    """Delegates everything to `inner`, and records what is sent or edited."""

    def __init__(self, inner: ReplySink, record_as: object, *, hidden: bool) -> None:
        self.inner = inner
        self._record_as = record_as
        self._hidden = hidden
        self._pending: dict[str, tuple[SentMessage, str]] = {}
        self._flushers: dict[str, _Flush] = {}

    # ── Recording ─────────────────────────────────────────────────────────

    async def send_first(self, content: Content) -> SentMessage:
        return await self._record_now(await self.inner.send_first(content), content)

    async def send_next(self, content: Content) -> SentMessage:
        return await self._record_now(await self.inner.send_next(content), content)

    async def edit(self, sent: SentMessage, content: Content) -> SentMessage:
        edited = await self.inner.edit(sent, content)
        key = edited.ref.id
        self._pending[key] = (edited, content.text)
        if key not in self._flushers:
            handle = _Flush(lambda: self._write(key))
            handle.task = asyncio.get_running_loop().create_task(self._flush(key, handle))
            self._flushers[key] = handle
            _flushes.add(handle)
            handle.task.add_done_callback(lambda _t: _flushes.discard(handle))
        return edited

    async def _record_now(self, sent: SentMessage, content: Content) -> SentMessage:
        self._pending.pop(sent.ref.id, None)
        await record_sent(
            self._record_as, self.inner.conversation, sent.ref, content.text, hidden=self._hidden
        )
        return sent

    async def _write(self, key: str) -> None:
        self._flushers.pop(key, None)
        entry = self._pending.pop(key, None)
        if entry is not None:
            await record_sent(
                self._record_as, self.inner.conversation, entry[0].ref, entry[1], hidden=self._hidden
            )

    async def _flush(self, key: str, handle: _Flush) -> None:
        await asyncio.sleep(EDIT_WRITE_SECONDS)
        handle.writing = True
        await self._write(key)

    # ── Delegation: every other public member of `ReplySink` ──────────────

    @property
    def limits(self) -> Limits:
        return self.inner.limits

    @property
    def capabilities(self) -> frozenset[str]:
        return self.inner.capabilities

    @property
    def thread_here(self) -> bool:
        return self.inner.thread_here

    @property
    def requester(self) -> User | None:
        return self.inner.requester

    @property
    def conversation(self) -> Conversation:
        return self.inner.conversation

    @property
    def adapter(self) -> PlatformAdapter | None:
        return self.inner.adapter

    @property
    def bot_name(self) -> str:
        return self.inner.bot_name

    @property
    def shows_progress(self) -> bool:
        return self.inner.shows_progress

    @property
    def can_edit(self) -> bool:
        return self.inner.can_edit

    @property
    def can_thread(self) -> bool:
        return self.inner.can_thread

    @property
    def hard_limit(self) -> int:
        return self.inner.hard_limit

    @property
    def chunk_limit(self) -> int:
        return self.inner.chunk_limit

    @property
    def channel_key(self) -> int | str:
        return self.inner.channel_key

    @property
    def requester_key(self) -> int | str:
        return self.inner.requester_key

    @property
    def anchor_native_id(self) -> int:
        return self.inner.anchor_native_id

    def format_outgoing(self, text: str) -> str:
        return self.inner.format_outgoing(text)

    async def typing_loop(self) -> None:
        await self.inner.typing_loop()

    async def post_trace(self, first: SentMessage, name: str, text: str) -> None:
        await self.inner.post_trace(first, name, text)

    async def notice_private(self, text: str) -> None:
        await self.inner.notice_private(text)

    async def notice_ephemeral(self, text: str) -> None:
        await self.inner.notice_ephemeral(text)

    async def notify_cancelled(self, op: CancelledOperation) -> None:
        await self.inner.notify_cancelled(op)

    async def report_error(self, text: str, *, started: bool) -> None:
        await self.inner.report_error(text, started=started)

    def environment_note(self) -> str:
        return self.inner.environment_note()

    def bind_request(self, anchor_message_id: int = 0) -> ContextManager["RequestContext"]:
        return self.inner.bind_request(anchor_message_id=anchor_message_id)


def recording(sink: ReplySink, adapter: object, *, hidden: bool = False) -> ReplySink:
    """A sink that writes what `sink` sends into the message record, when the
    platform cannot be asked for its history (no `History`): without this the
    bot's own replies would be missing from the context it is later given.

    With `History`, `sink` itself is returned (its history already holds our
    replies; on Discord the gateway cog records them). Sends are written at
    once; edits are coalesced (`EDIT_WRITE_SECONDS`) so only the final text is
    stored. Idempotent. `hidden` keeps what is sent out of the model's history
    (the answer to a `!name` command).
    """
    if (
        isinstance(adapter, History)
        or isinstance(sink, _RecordingSink)
        or not isinstance(sink, ReplySink)
    ):
        return sink
    return _RecordingSink(sink, adapter, hidden=hidden)
