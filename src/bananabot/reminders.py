"""
reminders.py — the queue behind `set_reminder`, in one local SQLite file.

A reminder outlives the request that created it, which is the whole problem
it has to solve. "In ten minutes" is an `asyncio.sleep` and nothing else; "at
nine tomorrow" is eighteen hours during which the process will very likely be
restarted at least once, and a sleeping task does not survive that. So the
delay is written down as an absolute due time and the bot polls for what has
come due (cogs/reminders.py), rather than each reminder holding a task open.

Two consequences worth stating, because both are visible from Discord:

  - **Firing is not to the second.** A reminder comes due somewhere inside
    one poll interval of its due time, and one that fell during a restart
    fires on the next tick after boot, however late that is. The delivery
    prompt says how late, so the bot can own it rather than pretending.
  - **A claim is one-way.** `claim_due` stamps `fired_at` in the same
    transaction that selects the row, so a reminder is handed out exactly
    once even if two ticks overlap or delivery crashes half-way. Losing one
    reminder to a crash is a bad minute; re-firing one on every tick forever
    is a bad channel.

Rows are kept after firing (briefly — see `_RETENTION_SECONDS`) so that
"did it actually go out?" has an answer that isn't the log.
"""
from __future__ import annotations

import os
import sqlite3
import time
from dataclasses import dataclass
from typing import Optional

from bananabot.config import config
from bananabot.log import get_logger

log = get_logger(__name__)

_SCHEMA_VERSION = 2

# How long a fired reminder stays on disk before the next claim sweeps it up.
# Long enough to answer a "you never reminded me" the same week; short enough
# that the file stays a scratch queue rather than an archive.
_RETENTION_SECONDS = 7 * 24 * 3600

# Nothing may be scheduled further out than this. Not a policy about how long
# a person may want to remember something — it's that a due date in 2049 is
# always a model that mistook a unit, and the failure is invisible until the
# reminder simply never arrives.
MAX_DELAY_SECONDS = 365 * 24 * 3600

# Below this, "remind me" and "tell me now" are the same request, and the poll
# interval (cogs/reminders.POLL_SECONDS) makes the distinction meaningless
# anyway — a delay shorter than a tick is a delay of one tick.
MIN_DELAY_SECONDS = 30

# A recurring reminder gets a floor of its own, well above the one-shot floor.
# Nothing anyone genuinely wants repeats faster than this, and a reminder that
# fires every thirty seconds forever is not a reminder, it is a channel nobody
# can use — set once, by anyone, and stopped only by someone who knows
# `/reminders cancel` exists.
MIN_REPEAT_SECONDS = 5 * 60


@dataclass(frozen=True)
class Reminder:
    id: int
    channel_id: int
    user_id: int
    user_name: str
    note: str
    created_at: float  # unix seconds
    due_at: float
    # Minutes between firings, or None for a reminder that happens once. A
    # recurring one is never marked fired — `claim_due` moves its due date
    # forward instead — so it keeps its id for as long as it runs, and
    # `/reminders cancel` on the number the bot first quoted keeps working a
    # month later.
    repeat_minutes: float | None = None

    @property
    def repeats(self) -> bool:
        return bool(self.repeat_minutes)


# ── Connection ────────────────────────────────────────────────────────────────

def _connect() -> sqlite3.Connection:
    db_dir = os.path.dirname(config.reminder_db_path)
    if db_dir:
        os.makedirs(db_dir, exist_ok=True)

    conn = sqlite3.connect(config.reminder_db_path)
    conn.row_factory = sqlite3.Row
    _migrate(conn)
    return conn


def _migrate(conn: sqlite3.Connection) -> None:
    """Apply schema migrations up to _SCHEMA_VERSION, gated by PRAGMA user_version."""
    current = conn.execute("PRAGMA user_version").fetchone()[0]

    if current < 1:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS reminders (
                id INTEGER PRIMARY KEY,
                channel_id INTEGER NOT NULL,
                user_id INTEGER NOT NULL,
                user_name TEXT NOT NULL,
                note TEXT NOT NULL,
                created_at REAL NOT NULL,
                due_at REAL NOT NULL,
                fired_at REAL
            );

            -- Every poll asks the same question: what is unfired and due?
            CREATE INDEX IF NOT EXISTS reminders_pending
                ON reminders (due_at) WHERE fired_at IS NULL;
            """
        )
        conn.execute("PRAGMA user_version = 1")
        conn.commit()

    if current < 2:
        # Recurring reminders. NULL is the whole of the old behaviour — fire
        # once — so nothing already on disk changes meaning.
        conn.execute("ALTER TABLE reminders ADD COLUMN repeat_minutes REAL")
        conn.execute("PRAGMA user_version = 2")
        conn.commit()


def _row(r: sqlite3.Row) -> Reminder:
    return Reminder(
        id=r["id"],
        channel_id=r["channel_id"],
        user_id=r["user_id"],
        user_name=r["user_name"],
        note=r["note"],
        created_at=r["created_at"],
        due_at=r["due_at"],
        repeat_minutes=r["repeat_minutes"],
    )


# ── Public API ────────────────────────────────────────────────────────────────

def schedule(
    *,
    channel_id: int,
    user_id: int,
    user_name: str,
    note: str,
    due_at: float,
    repeat_minutes: float | None = None,
) -> Reminder:
    """Write one reminder down. Returns it, with the id the tool reports back."""
    now = time.time()
    conn = _connect()
    try:
        cur = conn.execute(
            "INSERT INTO reminders "
            "(channel_id, user_id, user_name, note, created_at, due_at, repeat_minutes) "
            "VALUES (?, ?, ?, ?, ?, ?, ?)",
            (channel_id, user_id, user_name, note, now, due_at, repeat_minutes),
        )
        conn.commit()
        return Reminder(
            id=cur.lastrowid,
            channel_id=channel_id,
            user_id=user_id,
            user_name=user_name,
            note=note,
            created_at=now,
            due_at=due_at,
            repeat_minutes=repeat_minutes,
        )
    finally:
        conn.close()


def count_due(now: Optional[float] = None) -> int:
    """How many reminders are ready to fire, claiming none of them.

    The poll loop asks this first so that it can decline to claim at all when
    it couldn't deliver anyway — a reminder claimed while no model is loaded
    would be marked fired and never arrive.
    """
    now = time.time() if now is None else now
    conn = _connect()
    try:
        return conn.execute(
            "SELECT COUNT(*) FROM reminders WHERE fired_at IS NULL AND due_at <= ?",
            (now,),
        ).fetchone()[0]
    finally:
        conn.close()


def next_occurrence(due_at: float, repeat_minutes: float, now: float) -> float:
    """When a recurring reminder is next due, strictly after `now`.

    Stepping by whole periods from the original due time rather than from
    `now`, so a daily 09:00 reminder stays at 09:00 instead of drifting a poll
    interval later every day.

    Skipping the missed ones rather than working through them is the point: a
    bot that was off for three days owes you one "walk the dog", not three
    delivered back to back.
    """
    periods = (now - due_at) // (repeat_minutes * 60) + 1
    return due_at + periods * repeat_minutes * 60


def claim_due(now: Optional[float] = None, limit: int = 10) -> list[Reminder]:
    """Take everything due, in the same breath as marking it taken.

    `BEGIN IMMEDIATE` around the select and the update is what makes the claim
    atomic: a reminder handed to a caller here is never handed to another one,
    so a slow delivery overlapping the next poll can't double-post.

    A one-shot reminder is marked fired and is finished. A recurring one is
    never marked at all — its due date moves forward instead, which takes it
    out of this query just as effectively and leaves it in `pending()` where
    it belongs, still under the id it was created with.

    `limit` bounds a backlog after downtime — twenty reminders coming due
    during a restart should trickle back into the channel over a few ticks
    rather than arriving as one wall of pings.
    """
    now = time.time() if now is None else now
    conn = _connect()
    try:
        conn.execute("BEGIN IMMEDIATE")
        rows = conn.execute(
            "SELECT * FROM reminders WHERE fired_at IS NULL AND due_at <= ? "
            "ORDER BY due_at LIMIT ?",
            (now, limit),
        ).fetchall()
        for r in rows:
            if r["repeat_minutes"]:
                conn.execute(
                    "UPDATE reminders SET due_at = ? WHERE id = ?",
                    (next_occurrence(r["due_at"], r["repeat_minutes"], now), r["id"]),
                )
            else:
                conn.execute(
                    "UPDATE reminders SET fired_at = ? WHERE id = ?", (now, r["id"])
                )
        # Cheap enough to ride along with the poll, and it keeps the file from
        # growing without bound in a bot nobody is watching.
        conn.execute(
            "DELETE FROM reminders WHERE fired_at IS NOT NULL AND fired_at < ?",
            (now - _RETENTION_SECONDS,),
        )
        conn.commit()
        return [_row(r) for r in rows]
    finally:
        conn.close()


def pending(
    *, user_id: Optional[int] = None, channel_id: Optional[int] = None
) -> list[Reminder]:
    """Everything still waiting, soonest first, optionally for one person or
    one channel."""
    clauses = ["fired_at IS NULL"]
    params: list[object] = []
    if user_id is not None:
        clauses.append("user_id = ?")
        params.append(user_id)
    if channel_id is not None:
        clauses.append("channel_id = ?")
        params.append(channel_id)

    conn = _connect()
    try:
        rows = conn.execute(
            f"SELECT * FROM reminders WHERE {' AND '.join(clauses)} ORDER BY due_at",
            params,
        ).fetchall()
        return [_row(r) for r in rows]
    finally:
        conn.close()


def cancel(reminder_id: int, *, user_id: Optional[int] = None) -> bool:
    """Drop a pending reminder. False if there was no such thing to drop.

    `user_id` scopes the delete rather than being checked beforehand, so
    "someone else's id" and "no such id" are one answer and neither confirms
    that the other person's reminder exists.
    """
    conn = _connect()
    try:
        sql = "DELETE FROM reminders WHERE id = ? AND fired_at IS NULL"
        params: list[object] = [reminder_id]
        if user_id is not None:
            sql += " AND user_id = ?"
            params.append(user_id)
        deleted = conn.execute(sql, params).rowcount
        conn.commit()
        return deleted > 0
    finally:
        conn.close()
