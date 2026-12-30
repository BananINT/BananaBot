"""
reply_details.py — what is known about how one reply was generated.

The footer shows a line of it and the details card all of it. It is metadata
only (never message text, tool arguments or reasoning), so it is kept even
when the message record is turned off, in the record's own database and under
the same retention in days.

A field is None when nobody told us: 0 never stands for "unknown".

Nothing here may break a reply: the async API logs and swallows failures.
"""
from __future__ import annotations

import asyncio
import contextlib
import time
from contextvars import ContextVar
from typing import Any, Iterable, Iterator

from bananabot.platform import record
from bananabot.interfaces.messages import make_id
from bananabot.interfaces.engine import ReplyDetails


def tools_from_events(events: list[dict] | None) -> list[dict]:
    """The tool calls of a trace (see StreamAccumulator), each with how its
    result turned out."""
    results = [e for e in events or [] if e.get("type") == "result"]
    tools = []
    for call in (e for e in events or [] if e.get("type") == "call"):
        # Ids can repeat ("unknown"), so each result is used once.
        found = next((i for i, r in enumerate(results) if r.get("id") == call.get("id")), None)
        result = results.pop(found) if found is not None else {}
        tools.append({
            "name": result.get("name") or call.get("name") or "unknown",
            "seconds": result.get("seconds"),
            "failed": result.get("failed"),
        })
    return tools


# ── Callbacks that render a reply themselves ──────────────────────────────────
#
# on_finalize_callback's signature has no room for the details or for the id of
# the message it ends up sending, so both cross through here.

_finalizing: ContextVar[tuple[ReplyDetails, list[str]] | None] = ContextVar(
    "reply_details_finalizing", default=None
)


@contextlib.contextmanager
def finalizing(details: ReplyDetails | None) -> Iterator[list[str]]:
    """Make `details` available to the callback run inside, and collect the
    ids it reports through `note_sent`."""
    ids: list[str] = []
    token = _finalizing.set((details, ids) if details is not None else None)
    try:
        yield ids
    finally:
        _finalizing.reset(token)


def current() -> ReplyDetails | None:
    """The details of the reply now being finalized, if any."""
    state = _finalizing.get()
    return state[0] if state else None


def message_id(message: Any) -> str | None:
    """The namespaced id of a Discord message object, if it is one."""
    native = getattr(message, "id", None)
    return make_id("discord", native) if isinstance(native, int) else None


def note_sent(message: Any) -> None:
    """A finalize callback reporting the Discord message holding its reply."""
    state = _finalizing.get()
    pid = message_id(message)
    if state and pid and pid not in state[1]:
        state[1].append(pid)


# ── Storage ───────────────────────────────────────────────────────────────────

def _save_sync(message_ids: list[str], conversation_id: str, data: str) -> None:
    now = time.time()
    with record._db() as conn, conn:
        conn.executemany(
            "INSERT OR REPLACE INTO reply_details "
            "(message_id, conversation_id, created_at, data) VALUES (?, ?, ?, ?)",
            [(mid, conversation_id, now, data) for mid in message_ids],
        )


def _fetch_sync(where: str, value: str) -> ReplyDetails | None:
    with record._db() as conn:
        row = conn.execute(
            f"SELECT data FROM reply_details WHERE {where} = ? "
            "ORDER BY created_at DESC, rowid DESC LIMIT 1",
            (value,),
        ).fetchone()
    return ReplyDetails.from_json(row["data"]) if row else None


async def save(
    message_ids: Iterable[str], conversation_id: str, details: ReplyDetails
) -> None:
    """Store `details` under every message the reply was sent as."""
    ids = list(message_ids)
    if not ids:
        return
    try:
        await asyncio.to_thread(_save_sync, ids, conversation_id, details.to_json())
    except Exception as exc:
        record._failed("Reply details: could not store", exc)


async def load(message_id: str) -> ReplyDetails | None:
    try:
        return await asyncio.to_thread(_fetch_sync, "message_id", message_id)
    except Exception as exc:
        record._failed(f"Reply details: could not read {message_id}", exc)
        return None


async def latest(conversation_id: str) -> ReplyDetails | None:
    """The details of the newest reply in a conversation."""
    try:
        return await asyncio.to_thread(_fetch_sync, "conversation_id", conversation_id)
    except Exception as exc:
        record._failed(f"Reply details: could not read {conversation_id}", exc)
        return None
