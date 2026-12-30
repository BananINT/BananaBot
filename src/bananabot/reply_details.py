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
import json
import time
from contextvars import ContextVar
from dataclasses import asdict, dataclass, field, fields
from typing import Any, Iterable, Iterator

from bananabot.platform import record
from bananabot.platform.model import make_id

# Below this a rate is mostly timing noise: a reply that arrived in one burst
# would read as thousands of tokens a second.
MIN_RATE_SECONDS = 0.5


@dataclass
class ReplyDetails:
    requested_model: str | None = None
    served_model: str | None = None  # as the backend named the one that answered
    backend: str | None = None
    persona: str | None = None
    persona_is_default: bool | None = None
    note: str | None = None  # the footer's extra_info
    # What the prompt held in the *last* round. Each round re-sends the
    # conversation, so a sum over rounds would count it several times.
    input_tokens: int | None = None
    cached_tokens: int | None = None  # of input_tokens
    thinking_tokens: int | None = None  # of output_tokens
    thinking_estimated: bool = False
    output_tokens: int | None = None  # summed over rounds
    output_estimated: bool = False  # true if any round went unreported
    queue_seconds: float | None = None
    first_token_seconds: float | None = None  # from the engine starting
    generation_seconds: float | None = None  # streaming only, tools excluded
    total_seconds: float | None = None  # request received to reply complete
    reported_tps: float | None = None  # the backend's rate, when it covers it all
    # One entry per call, in order: {"name", "seconds", "failed"}.
    tools: list[dict] = field(default_factory=list)
    rounds: int | None = None
    context_limit: int | None = None
    dropped_messages: int | None = None
    temperature: float | None = None  # only when it was sent
    thinking_enabled: bool | None = None  # as requested; None left to the model
    stop_reason: str | None = None
    used_vision: bool | None = None
    reasoned: bool | None = None

    @property
    def tokens_per_second(self) -> float | None:
        if self.reported_tps is not None:
            return self.reported_tps
        if self.output_tokens is None or (self.generation_seconds or 0) < MIN_RATE_SECONDS:
            return None
        return self.output_tokens / self.generation_seconds

    def to_json(self) -> str:
        return json.dumps(asdict(self), ensure_ascii=False)

    @classmethod
    def from_json(cls, text: str) -> "ReplyDetails":
        data = json.loads(text)
        known = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in data.items() if k in known})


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
