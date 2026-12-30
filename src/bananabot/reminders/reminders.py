"""
reminders.py — the queue behind `set_reminder`, in one local SQLite file.

A reminder outlives the request that created it, which is the whole problem
it has to solve. "In ten minutes" is an `asyncio.sleep` and nothing else; "at
nine tomorrow" is eighteen hours during which the process will very likely be
restarted at least once, and a sleeping task does not survive that. So the
delay is written down as an absolute due time and the bot polls for what has
come due (platform/discord/cogs/reminders.py), rather than each reminder holding a task open.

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
import shutil
import sqlite3
import time
from dataclasses import dataclass
from typing import Iterable, Optional

from bananabot.settings.config import config
from bananabot.log import get_logger
from bananabot.interfaces.messages import ensure_id, split_id

log = get_logger(__name__)

_SCHEMA_VERSION = 3

# A delivery that keeps failing is retried with a growing delay, then given
# up on: a channel that rejects every send must not be retried forever.
MAX_DELIVERY_ATTEMPTS = 5
_BACKOFF_BASE_SECONDS = 60
_BACKOFF_MAX_SECONDS = 3600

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
# interval (reminder_scheduler.POLL_SECONDS) makes the distinction meaningless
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
    # Namespaced ids ("discord:123"): which platform a reminder belongs to is
    # part of the id, so delivery finds the right adapter from the row alone.
    channel_id: str
    user_id: str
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
    # Failed deliveries so far (see `release`); 0 for a reminder that has
    # never been retried.
    attempts: int = 0
    # "dm" / "group" / "thread" as the requesting platform reported it, or None
    # when unknown (rows from before it was stored).
    conversation_kind: str | None = None

    @property
    def repeats(self) -> bool:
        return bool(self.repeat_minutes)


def _norm_id(value: int | str) -> str:
    """A namespaced id with its platform in lowercase. A bare int is a Discord
    id; a string must already be `platform:native` (ValueError otherwise)."""
    platform, native = split_id(ensure_id(value))
    return f"{platform.lower()}:{native}"


# ── Connection ────────────────────────────────────────────────────────────────

def _connect() -> sqlite3.Connection:
    db_dir = os.path.dirname(config.reminder_db_path)
    if db_dir:
        os.makedirs(db_dir, exist_ok=True)

    conn = sqlite3.connect(config.reminder_db_path)
    conn.row_factory = sqlite3.Row
    try:
        _migrate(conn)
    except BaseException:
        conn.close()
        raise
    return conn


def _migrate(conn: sqlite3.Connection) -> None:
    """Apply schema migrations up to _SCHEMA_VERSION, gated by PRAGMA user_version."""
    current = conn.execute("PRAGMA user_version").fetchone()[0]
    if current >= _SCHEMA_VERSION:
        return
    if current > 0:
        _backup_before_migration(current)

    # One writer at a time, and the version is read again once we hold the
    # lock: a second process that opened the file at the same moment must find
    # the work done rather than redo it over the first one's result.
    conn.execute("BEGIN IMMEDIATE")
    try:
        current = conn.execute("PRAGMA user_version").fetchone()[0]

        if current < 1:
            conn.execute(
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
                )
                """
            )
            # Every poll asks the same question: what is unfired and due?
            conn.execute(
                "CREATE INDEX IF NOT EXISTS reminders_pending "
                "ON reminders (due_at) WHERE fired_at IS NULL"
            )

        if current < 2:
            # Recurring reminders. NULL is the whole of the old behaviour —
            # fire once — so nothing already on disk changes meaning.
            conn.execute("ALTER TABLE reminders ADD COLUMN repeat_minutes REAL")

        if current < 3:
            # Channel and user become namespaced text ids. Every row on disk so
            # far is a Discord one, so an integer id `n` becomes "discord:n"; a
            # value that is already text is kept (the CASE makes a re-run
            # harmless).
            conn.execute(
                """
                CREATE TABLE reminders_v3 (
                    id INTEGER PRIMARY KEY,
                    channel_id TEXT NOT NULL,
                    user_id TEXT NOT NULL,
                    user_name TEXT NOT NULL,
                    note TEXT NOT NULL,
                    created_at REAL NOT NULL,
                    due_at REAL NOT NULL,
                    fired_at REAL,
                    repeat_minutes REAL,
                    attempts INTEGER NOT NULL DEFAULT 0,
                    conversation_kind TEXT
                )
                """
            )
            # A re-run over a table that already has the v3 columns keeps them.
            have = {r[1] for r in conn.execute("PRAGMA table_info(reminders)")}
            attempts = "attempts" if "attempts" in have else "0"
            kind = "conversation_kind" if "conversation_kind" in have else "NULL"
            conn.execute(
                f"""
                INSERT INTO reminders_v3
                    (id, channel_id, user_id, user_name, note, created_at, due_at,
                     fired_at, repeat_minutes, attempts, conversation_kind)
                    SELECT id,
                           CASE WHEN typeof(channel_id) = 'integer'
                                THEN 'discord:' || channel_id ELSE channel_id END,
                           CASE WHEN typeof(user_id) = 'integer'
                                THEN 'discord:' || user_id ELSE user_id END,
                           user_name, note, created_at, due_at, fired_at, repeat_minutes,
                           {attempts}, {kind}
                    FROM reminders
                """
            )
            conn.execute("DROP TABLE reminders")
            conn.execute("ALTER TABLE reminders_v3 RENAME TO reminders")
            conn.execute(
                "CREATE INDEX IF NOT EXISTS reminders_pending "
                "ON reminders (due_at) WHERE fired_at IS NULL"
            )
            conn.execute(f"PRAGMA user_version = {_SCHEMA_VERSION}")
        conn.commit()
    except BaseException:
        conn.rollback()
        raise


def _backup_before_migration(version: int) -> None:
    """Keep the pre-migration file as `<db>.v{version}.bak` (once: an existing backup
    is the older, so it stays). Nothing for an in-memory or missing file."""
    path = config.reminder_db_path
    if not path or path == ":memory:" or not os.path.isfile(path):
        return
    backup = path + f".v{version}.bak"
    if os.path.exists(backup):
        return
    try:
        shutil.copyfile(path, backup)
        log.info(f"Reminder database is being migrated; the old file is kept as {backup}")
    except OSError as exc:
        log.warning(f"Could not back up the reminder database before migrating: {exc}")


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
        attempts=r["attempts"],
        conversation_kind=r["conversation_kind"],
    )


# ── Public API ────────────────────────────────────────────────────────────────

def schedule(
    *,
    channel_id: int | str,
    user_id: int | str,
    user_name: str,
    note: str,
    due_at: float,
    repeat_minutes: float | None = None,
    conversation_kind: str | None = None,
) -> Reminder:
    """Write one reminder down. Returns it, with the id the tool reports back."""
    now = time.time()
    channel_id, user_id = _norm_id(channel_id), _norm_id(user_id)
    conn = _connect()
    try:
        cur = conn.execute(
            "INSERT INTO reminders "
            "(channel_id, user_id, user_name, note, created_at, due_at, repeat_minutes, "
            "conversation_kind) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            (channel_id, user_id, user_name, note, now, due_at, repeat_minutes,
             conversation_kind),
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
            conversation_kind=conversation_kind,
        )
    finally:
        conn.close()


def _platform_filter(platforms: Optional[Iterable[str]]) -> tuple[str, list[object]]:
    """SQL restricting to reminders whose channel is on one of `platforms`
    (None: no restriction). A platform nobody is running can't deliver, so its
    reminders must stay unclaimed rather than be marked fired and lost.
    An exact prefix compare, so a name never matches by wildcard."""
    if platforms is None:
        return "", []
    prefixes = [f"{n.lower()}:" for n in platforms]
    if not prefixes:
        return " AND 0", []
    clause = " OR ".join("substr(channel_id, 1, ?) = ?" for _ in prefixes)
    params: list[object] = []
    for prefix in prefixes:
        params += [len(prefix), prefix]
    return f" AND ({clause})", params


def count_due(
    now: Optional[float] = None, platforms: Optional[Iterable[str]] = None
) -> int:
    """How many reminders are ready to fire, claiming none of them.

    The poll loop asks this first so that it can decline to claim at all when
    it couldn't deliver anyway — a reminder claimed while no model is loaded
    would be marked fired and never arrive.
    """
    now = time.time() if now is None else now
    extra, extra_params = _platform_filter(platforms)
    conn = _connect()
    try:
        return conn.execute(
            "SELECT COUNT(*) FROM reminders WHERE fired_at IS NULL AND due_at <= ?" + extra,
            (now, *extra_params),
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


def claim_due(
    now: Optional[float] = None,
    limit: int = 10,
    platforms: Optional[Iterable[str]] = None,
) -> list[Reminder]:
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

    `platforms` limits the claim to reminders on platforms that are running;
    the others stay pending until their platform is back.
    """
    now = time.time() if now is None else now
    extra, extra_params = _platform_filter(platforms)
    conn = _connect()
    try:
        conn.execute("BEGIN IMMEDIATE")
        rows = conn.execute(
            "SELECT * FROM reminders WHERE fired_at IS NULL AND due_at <= ?" + extra +
            " ORDER BY due_at LIMIT ?",
            (now, *extra_params, limit),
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


def release(reminder: Reminder, *, count_attempt: bool = True) -> None:
    """Hand a claimed reminder back to the queue after a delivery that didn't
    happen. `reminder` is as `claim_due` returned it, so `due_at` is the
    pre-claim date.

    `count_attempt=False` is for a delivery that wasn't the reminder's fault
    (the platform was shutting down): the pre-claim date comes back as it was,
    which for a recurring reminder is the occurrence the claim had moved past.

    Otherwise this is one failed attempt. It is retried after a growing delay
    (a minute, doubling, at most an hour) and, after MAX_DELIVERY_ATTEMPTS,
    given up on: a one-shot is marked fired, a recurring one moves on to its
    next occurrence as a claim would have moved it. A retried recurring
    reminder keeps its later times relative to the retry, not the original."""
    now = time.time()
    conn = _connect()
    try:
        conn.execute("BEGIN IMMEDIATE")
        row = conn.execute(
            "SELECT attempts FROM reminders WHERE id = ?", (reminder.id,)
        ).fetchone()
        if row is None:  # cancelled in the meantime
            conn.rollback()
            return
        if not count_attempt:
            conn.execute(
                "UPDATE reminders SET fired_at = NULL, due_at = ? WHERE id = ?",
                (reminder.due_at, reminder.id),
            )
        else:
            attempts = row["attempts"] + 1
            if attempts >= MAX_DELIVERY_ATTEMPTS:
                log.error(
                    f"Reminder #{reminder.id} could not be delivered after "
                    f"{attempts} attempts; giving up on this one."
                )
                if reminder.repeats:
                    conn.execute(
                        "UPDATE reminders SET attempts = 0, fired_at = NULL, due_at = ? "
                        "WHERE id = ?",
                        (next_occurrence(reminder.due_at, reminder.repeat_minutes, now), reminder.id),
                    )
                else:
                    conn.execute(
                        "UPDATE reminders SET attempts = ?, fired_at = ? WHERE id = ?",
                        (attempts, now, reminder.id),
                    )
            else:
                delay = min(_BACKOFF_BASE_SECONDS * 2 ** (attempts - 1), _BACKOFF_MAX_SECONDS)
                conn.execute(
                    "UPDATE reminders SET attempts = ?, fired_at = NULL, due_at = ? WHERE id = ?",
                    (attempts, now + delay, reminder.id),
                )
        conn.commit()
    except BaseException:
        conn.rollback()
        raise
    finally:
        conn.close()


def mark_delivered(reminder: Reminder) -> None:
    """A delivery went out: forget any failed attempts before it."""
    if not reminder.attempts:
        return
    conn = _connect()
    try:
        conn.execute("UPDATE reminders SET attempts = 0 WHERE id = ?", (reminder.id,))
        conn.commit()
    finally:
        conn.close()


def pending(
    *, user_id: Optional[int | str] = None, channel_id: Optional[int | str] = None
) -> list[Reminder]:
    """Everything still waiting, soonest first, optionally for one person or
    one channel."""
    clauses = ["fired_at IS NULL"]
    params: list[object] = []
    if user_id is not None:
        clauses.append("user_id = ?")
        params.append(_norm_id(user_id))
    if channel_id is not None:
        clauses.append("channel_id = ?")
        params.append(_norm_id(channel_id))

    conn = _connect()
    try:
        rows = conn.execute(
            f"SELECT * FROM reminders WHERE {' AND '.join(clauses)} ORDER BY due_at",
            params,
        ).fetchall()
        return [_row(r) for r in rows]
    finally:
        conn.close()


def cancel(reminder_id: int, *, user_id: Optional[int | str] = None) -> bool:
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
            params.append(_norm_id(user_id))
        deleted = conn.execute(sql, params).rowcount
        conn.commit()
        return deleted > 0
    finally:
        conn.close()
