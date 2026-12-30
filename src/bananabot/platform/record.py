"""
record.py — the message record: every message the bot has seen, in SQLite.

Discord is still read live (`channel.history`), because that is the only way
edits, deletions and a poll's current vote counts are right. The record is not
a replacement for that. It is:

  - a write-through of every message the bot sees (the gateway cog and every
    history fetch), so
  - a platform with no history API can be served from it, and
  - a failed history fetch degrades to "what we remember" instead of an empty
    window.

It is deliberately small and bounded: at most `message_record_per_conversation`
messages per conversation (0 turns it off) and none older than
`message_record_retention_days`. Both are runtime settings. Mentions are not
stored — `text` is already the resolved `clean_content` — and neither are
attachment bytes, only enough to download them again (their url).

The same database holds `reply_details` (see reply_details.py): metadata only,
so it is written even with recording off, and swept after the same days.

The file lives beside the config (`messages.db`), i.e. in the persistent
volume in the container. One connection is kept open and shared (under a
lock) by the worker threads; it is reopened when the path changes, so a test
that points CONFIG_PATH somewhere else gets its own database.

Nothing here may break a reply: the async API logs and swallows failures.
"""
from __future__ import annotations

import asyncio
import contextlib
import json
import os
import sqlite3
import threading
import time
from datetime import datetime, timezone
from typing import Iterable

from bananabot.settings.config import config
from bananabot.log import get_logger
from bananabot.interfaces.messages import (
    Attachment,
    Conversation,
    Message,
    User,
    split_id,
)

log = get_logger(__name__)

_SCHEMA_VERSION = 2

# Retention is swept at most this often, process-wide. The per-conversation cap
# is cheap (indexed) and applied on every insert; the age sweep scans.
_AGE_SWEEP_SECONDS = 300
_last_age_sweep = 0.0


# ── Connection ────────────────────────────────────────────────────────────────

def db_path() -> str:
    from bananabot.settings import persisted_state

    return os.path.join(os.path.dirname(persisted_state._config_path()), "messages.db")


_conn: sqlite3.Connection | None = None
_conn_path: str | None = None
_conn_lock = threading.Lock()
_shut_down = False


class RecordClosed(RuntimeError):
    """The record was shut down; the async API drops the write or read."""


def _failed(what: str, exc: Exception) -> None:
    """Log a failed record operation. A write that arrives after shutdown is
    expected (a late edit during teardown), so that is only debug noise."""
    (log.debug if isinstance(exc, RecordClosed) else log.warning)(f"{what}: {exc}")


def _open(path: str) -> sqlite3.Connection:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    conn = sqlite3.connect(path, timeout=10, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    try:
        conn.execute("PRAGMA journal_mode=WAL")
    except sqlite3.DatabaseError:
        pass
    _migrate(conn)
    return conn


@contextlib.contextmanager
def _db():
    """The shared connection, held exclusively for the block. Opened (and
    migrated) once per path instead of once per message."""
    global _conn, _conn_path
    path = db_path()
    with _conn_lock:
        if _shut_down:
            raise RecordClosed("the message record is shut down")
        if _conn is None or _conn_path != path:
            _close_locked()
            _conn = _open(path)
            _conn_path = path
        yield _conn


def close() -> None:
    """Close the shared connection (shutdown, tests)."""
    with _conn_lock:
        _close_locked()


def shutdown() -> None:
    """Close the shared connection for good: later reads and writes are
    dropped instead of silently reopening it. `reopen` undoes it (tests)."""
    global _shut_down
    with _conn_lock:
        _shut_down = True
        _close_locked()


def reopen() -> None:
    """Allow the record to be opened again after `shutdown`."""
    global _shut_down
    with _conn_lock:
        _shut_down = False


def _close_locked() -> None:
    global _conn, _conn_path
    if _conn is not None:
        try:
            _conn.close()
        except sqlite3.Error:
            pass
    _conn, _conn_path = None, None


def _migrate(conn: sqlite3.Connection) -> None:
    """Apply schema migrations up to _SCHEMA_VERSION, gated by PRAGMA user_version."""
    current = conn.execute("PRAGMA user_version").fetchone()[0]
    if current < 1:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS messages (
                platform TEXT NOT NULL,
                conversation_id TEXT NOT NULL,
                message_id TEXT NOT NULL,
                conversation_kind TEXT NOT NULL DEFAULT 'group',
                conversation_parent_id TEXT,
                conversation_name TEXT NOT NULL DEFAULT '',
                author_id TEXT NOT NULL,
                author_name TEXT NOT NULL,
                author_is_bot INTEGER NOT NULL DEFAULT 0,
                text TEXT NOT NULL DEFAULT '',
                extras TEXT NOT NULL DEFAULT '',
                reply_to TEXT,
                attachments_json TEXT NOT NULL DEFAULT '[]',
                created_at REAL NOT NULL,
                edited_at REAL,
                deleted INTEGER NOT NULL DEFAULT 0,
                PRIMARY KEY (conversation_id, message_id)
            );
            CREATE INDEX IF NOT EXISTS messages_by_time
                ON messages (conversation_id, created_at);
            CREATE INDEX IF NOT EXISTS messages_age ON messages (created_at);
            """
        )
    if current < 2:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS reply_details (
                message_id TEXT PRIMARY KEY,
                conversation_id TEXT NOT NULL,
                created_at REAL NOT NULL,
                data TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS reply_details_latest
                ON reply_details (conversation_id, created_at);
            CREATE INDEX IF NOT EXISTS reply_details_age ON reply_details (created_at);
            """
        )
    if current < _SCHEMA_VERSION:
        conn.execute(f"PRAGMA user_version = {_SCHEMA_VERSION}")
        conn.commit()


# ── Conversion ────────────────────────────────────────────────────────────────

def _ts(value: datetime | None) -> float | None:
    if value is None:
        return None
    if value.tzinfo is None:
        value = value.replace(tzinfo=timezone.utc)
    return value.timestamp()


def _dt(value: float | None) -> datetime | None:
    return None if value is None else datetime.fromtimestamp(value, timezone.utc)


def _attachments_json(attachments: Iterable[Attachment]) -> str:
    return json.dumps(
        [
            {
                "id": a.id,
                "filename": a.filename,
                "content_type": a.content_type,
                "size": a.size,
                "url": a.url,
                "is_voice": a.is_voice,
                "duration": a.duration,
            }
            for a in attachments
        ]
    )


def _attachment(data: dict) -> Attachment:
    """A neutral attachment whose bytes come from its url, through the same
    capped download path as a live one (`attachments._download`)."""

    async def fetch() -> bytes:
        from bananabot.pipeline.attachments import _download

        return await _download(neutral)

    neutral = Attachment(
        id=str(data.get("id") or ""),
        filename=data.get("filename") or "",
        content_type=data.get("content_type") or "",
        size=int(data.get("size") or 0),
        url=data.get("url") or "",
        is_voice=bool(data.get("is_voice")),
        duration=data.get("duration"),
        _fetch=fetch,
    )
    return neutral


def _row_to_message(row: sqlite3.Row) -> Message:
    try:
        attachments = tuple(_attachment(a) for a in json.loads(row["attachments_json"]))
    except (ValueError, TypeError):
        attachments = ()
    return Message(
        id=row["message_id"],
        conversation=Conversation(
            row["conversation_id"],
            row["conversation_kind"],
            row["conversation_parent_id"],
            row["conversation_name"],
        ),
        author=User(row["author_id"], row["author_name"], bool(row["author_is_bot"])),
        text=row["text"],
        created_at=_dt(row["created_at"]),
        reply_to=row["reply_to"],
        attachments=attachments,
        extras=row["extras"],
        edited_at=_dt(row["edited_at"]),
    )


# ── Synchronous core ──────────────────────────────────────────────────────────

_UPSERT = """
INSERT INTO messages (
    platform, conversation_id, message_id, conversation_kind,
    conversation_parent_id, conversation_name, author_id, author_name,
    author_is_bot, text, extras, reply_to, attachments_json, created_at,
    edited_at, deleted
) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 0)
ON CONFLICT (conversation_id, message_id) DO UPDATE SET
    author_name = excluded.author_name,
    text = excluded.text,
    extras = excluded.extras,
    reply_to = excluded.reply_to,
    attachments_json = excluded.attachments_json,
    edited_at = COALESCE(excluded.edited_at, messages.edited_at)
"""
# `deleted` is deliberately not in the update: a stale write-through that lands
# after the delete event must not resurrect the message.


# `deleted` is 2 for a hidden message: left out like a deleted one, and told
# apart from it here. A hidden message of ours can be read back from the platform under another id
# (nothing says the id a send returned is the one its history uses), so the
# copy is recognised by its text: the whole of it, or a piece the platform cut
# it into. The minimum length keeps a short real reply from matching by chance.
_ECHO_SECONDS = 300
_ECHO_PIECE_CHARS = 20


def _is_hidden_echo(conn: sqlite3.Connection, m: Message) -> bool:
    text = m.text.strip()
    if m.raw is None or not m.author.is_bot or not text:
        return False  # not one of ours read back from a platform
    if conn.execute(
        "SELECT 1 FROM messages WHERE conversation_id = ? AND message_id = ?",
        (m.conversation.id, m.id),
    ).fetchone():
        return False
    return conn.execute(
        "SELECT 1 FROM messages WHERE conversation_id = ? AND author_id = ? AND deleted = 2 "
        "AND ABS(created_at - ?) < ? AND (text = ? OR (length(?) >= ? AND instr(text, ?) > 0))",
        (m.conversation.id, m.author.id, _ts(m.created_at), _ECHO_SECONDS,
         text, text, _ECHO_PIECE_CHARS, text),
    ).fetchone() is not None


def _record_sync(
    messages: list[Message], per_conversation: int, retention_days: int, hidden: bool = False
) -> None:
    global _last_age_sweep
    with _db() as conn, conn:
        for m in messages:
            hide = hidden or _is_hidden_echo(conn, m)
            conn.execute(
                _UPSERT,
                (
                    split_id(m.conversation.id)[0],
                    m.conversation.id,
                    m.id,
                    m.conversation.kind,
                    m.conversation.parent_id,
                    m.conversation.name,
                    m.author.id,
                    m.author.name,
                    int(m.author.is_bot),
                    m.text,
                    m.extras,
                    m.reply_to,
                    _attachments_json(m.attachments),
                    _ts(m.created_at) or time.time(),
                    _ts(m.edited_at),
                ),
            )
            if hide:
                conn.execute(
                    "UPDATE messages SET deleted = 2 WHERE conversation_id = ? AND message_id = ?",
                    (m.conversation.id, m.id),
                )
        for cid in {m.conversation.id for m in messages}:
            conn.execute(
                """
                DELETE FROM messages WHERE conversation_id = ? AND rowid NOT IN (
                    SELECT rowid FROM messages WHERE conversation_id = ?
                    ORDER BY created_at DESC, rowid DESC LIMIT ?
                )
                """,
                (cid, cid, per_conversation),
            )
        now = time.time()
        if now - _last_age_sweep >= _AGE_SWEEP_SECONDS:
            _last_age_sweep = now
            _sweep_ages(conn, retention_days)


def _sweep_ages(conn: sqlite3.Connection, retention_days: int) -> int:
    """Delete what is past the retention; returns how many messages went."""
    cutoff = (time.time() - retention_days * 86400,)
    conn.execute("DELETE FROM reply_details WHERE created_at < ?", cutoff)
    return conn.execute("DELETE FROM messages WHERE created_at < ?", cutoff).rowcount


def _update_sync(sql: str, params: tuple) -> None:
    with _db() as conn, conn:
        conn.execute(sql, params)


def _recent_sync(conversation_id: str, limit: int, before: datetime | None) -> list[Message]:
    with _db() as conn:
        sql = "SELECT * FROM messages WHERE conversation_id = ? AND deleted = 0"
        params: list = [conversation_id]
        if before is not None:
            sql += " AND created_at < ?"
            params.append(_ts(before))
        sql += " ORDER BY created_at DESC, rowid DESC LIMIT ?"
        params.append(limit)
        rows = conn.execute(sql, params).fetchall()
    return [_row_to_message(r) for r in reversed(rows)]


def _get_sync(conversation_id: str, message_id: str) -> Message | None:
    with _db() as conn:
        row = conn.execute(
            "SELECT * FROM messages WHERE conversation_id = ? AND message_id = ? AND deleted = 0",
            (conversation_id, message_id),
        ).fetchone()
    return _row_to_message(row) if row else None


# ── Async API ─────────────────────────────────────────────────────────────────

def _direct_sync(platform: str) -> list[Conversation]:
    with _db() as conn:
        rows = conn.execute(
            "SELECT conversation_id, MAX(conversation_name) AS name FROM messages"
            " WHERE platform = ? AND conversation_kind = 'dm' GROUP BY conversation_id"
            " HAVING name != '' ORDER BY MAX(created_at) DESC",
            (platform,),
        ).fetchall()
    return [Conversation(r["conversation_id"], "dm", name=r["name"]) for r in rows]


def _sweep_sync(retention_days: int) -> int:
    if not os.path.exists(db_path()):
        return 0  # never create the file just to sweep it
    with _db() as conn, conn:
        return _sweep_ages(conn, retention_days)


async def sweep() -> int:
    """Delete messages past the retention, whether or not recording is on.

    The age sweep in `_record_sync` only runs while messages keep arriving,
    so with recording turned off (0) what was stored would stay forever. The
    `bootstrap.run` calls this at startup and then periodically."""
    try:
        return await asyncio.to_thread(_sweep_sync, config.message_record_retention_days)
    except Exception as exc:
        _failed("Message record: retention sweep failed", exc)
        return 0


def enabled() -> bool:
    return config.message_record_per_conversation > 0


async def record(message: Message, *, hidden: bool = False) -> None:
    """Insert or update one message. A `hidden` one (a command, or its answer)
    is never read back, not even when the platform delivers it again."""
    await record_many([message], hidden=hidden)


async def record_many(messages: Iterable[Message], *, hidden: bool = False) -> None:
    messages = list(messages)
    if not messages or not enabled():
        return
    try:
        await asyncio.to_thread(
            _record_sync,
            messages,
            config.message_record_per_conversation,
            config.message_record_retention_days,
            hidden,
        )
    except Exception as exc:
        _failed(f"Message record: could not store {len(messages)} message(s)", exc)


async def mark_edited(
    conversation_id: str, message_id: str, text: str, extras: str | None = None
) -> None:
    """New text (and extras, when known — None keeps what was stored)."""
    if not enabled():
        return
    try:
        await asyncio.to_thread(
            _update_sync,
            "UPDATE messages SET text = ?, extras = COALESCE(?, extras), edited_at = ? "
            "WHERE conversation_id = ? AND message_id = ?",
            (text, extras, time.time(), conversation_id, message_id),
        )
    except Exception as exc:
        _failed(f"Message record: could not mark {message_id} edited", exc)


async def mark_deleted(conversation_id: str, message_id: str) -> None:
    await mark_bulk_deleted(conversation_id, [message_id])


async def mark_bulk_deleted(conversation_id: str, message_ids: Iterable[str]) -> None:
    ids = list(message_ids)
    if not ids:
        return
    try:
        await asyncio.to_thread(
            _update_sync,
            f"UPDATE messages SET deleted = 1 WHERE conversation_id = ? "
            f"AND message_id IN ({','.join('?' * len(ids))})",
            (conversation_id, *ids),
        )
    except Exception as exc:
        _failed("Message record: could not mark messages deleted", exc)


async def recent(
    conversation_id: str, limit: int, before: datetime | None = None
) -> list[Message]:
    """The newest `limit` live messages, oldest first. Empty on any failure."""
    if limit <= 0:
        return []
    try:
        return await asyncio.to_thread(_recent_sync, conversation_id, limit, before)
    except Exception as exc:
        _failed(f"Message record: could not read {conversation_id}", exc)
        return []


async def direct_conversations(platform: str) -> list[Conversation]:
    """The named one-to-one conversations on record, latest first."""
    try:
        return await asyncio.to_thread(_direct_sync, platform)
    except Exception as exc:
        _failed("Message record: could not list conversations", exc)
        return []


async def get(conversation_id: str, message_id: str) -> Message | None:
    try:
        return await asyncio.to_thread(_get_sync, conversation_id, message_id)
    except Exception as exc:
        _failed(f"Message record: could not read {message_id}", exc)
        return None
