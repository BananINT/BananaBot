"""
reply_recording.py — writes what the bot sends into the message record, for
platforms whose history cannot be asked for.
"""
from __future__ import annotations

import asyncio
from datetime import datetime, timezone
from typing import Awaitable, Callable

from bananabot.interfaces.adapter import Content
from bananabot.interfaces.messages import Conversation, MessageRef
from bananabot.interfaces.reply import ReplySink, SentMessage
from bananabot.log import get_logger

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
    from bananabot.interfaces.capabilities import History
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
    from bananabot.interfaces.capabilities import History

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
