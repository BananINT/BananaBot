"""
rag.py — Long-term knowledge base backed by sqlite-vec.

One local SQLite file holds everything: the raw text chunks, their vector
embeddings (via the sqlite-vec extension), and an audit log of who
added/removed what and when. Schema changes are tracked with SQLite's
built-in PRAGMA user_version so the DB can evolve without hand-editing.

The embedding model that produced each vector is recorded per-chunk and in
a `meta` table, since switching EMBEDDING_MODEL later means old vectors are
no longer comparable to new ones — the DB won't stop you, but
`embedding_status()` tells you which chunks need re-embedding.
"""
from __future__ import annotations

import os
import sqlite3
import time
from dataclasses import dataclass
from typing import Any, Optional

import sqlite_vec
from openai import AsyncOpenAI

from bananabot.config import config
from bananabot.log import get_logger

log = get_logger(__name__)

_SCHEMA_VERSION = 1

_embedding_client: Optional[AsyncOpenAI] = None
_embedding_dim: Optional[int] = None


# ── Connection ────────────────────────────────────────────────────────────────

def _connect() -> sqlite3.Connection:
    db_dir = os.path.dirname(config.rag_db_path)
    if db_dir:
        os.makedirs(db_dir, exist_ok=True)

    conn = sqlite3.connect(config.rag_db_path)
    conn.enable_load_extension(True)
    sqlite_vec.load(conn)
    conn.enable_load_extension(False)
    conn.row_factory = sqlite3.Row
    return conn


def _migrate(conn: sqlite3.Connection, dim: int) -> None:
    """Apply schema migrations up to _SCHEMA_VERSION, gated by PRAGMA user_version."""
    current = conn.execute("PRAGMA user_version").fetchone()[0]

    if current < 1:
        conn.executescript(
            f"""
            CREATE TABLE IF NOT EXISTS meta (
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS chunks (
                id INTEGER PRIMARY KEY,
                content TEXT NOT NULL,
                source TEXT,
                actor TEXT,
                embedding_model TEXT NOT NULL,
                created_at TEXT NOT NULL
            );

            CREATE VIRTUAL TABLE IF NOT EXISTS vec_chunks USING vec0(
                embedding float[{dim}]
            );

            CREATE TABLE IF NOT EXISTS audit_log (
                id INTEGER PRIMARY KEY,
                ts TEXT NOT NULL,
                action TEXT NOT NULL,      -- 'add' | 'edit' | 'forget'
                chunk_id INTEGER,
                actor TEXT,
                content_snapshot TEXT
            );
            """
        )
        conn.execute("PRAGMA user_version = 1")
        conn.commit()


def _get_meta(conn: sqlite3.Connection, key: str) -> Optional[str]:
    row = conn.execute("SELECT value FROM meta WHERE key = ?", (key,)).fetchone()
    return row["value"] if row else None


def _set_meta(conn: sqlite3.Connection, key: str, value: str) -> None:
    conn.execute(
        "INSERT INTO meta (key, value) VALUES (?, ?) "
        "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
        (key, value),
    )


# ── Embeddings ────────────────────────────────────────────────────────────────

def _get_embedding_client() -> AsyncOpenAI:
    """The client for /v1/embeddings, which is not necessarily the chat one.

    Embeddings are always OpenAI-shaped regardless of INFERENCE_ENGINE, but
    the endpoint that serves them may be a different machine entirely: Unsloth
    Studio and Anthropic host no embedding models, so a deployment using
    either for chat has to point EMBEDDING_HOST at something that does.
    """
    global _embedding_client
    if _embedding_client is None:
        _embedding_client = AsyncOpenAI(
            api_key=config.embeddings.api_key,
            base_url=config.embeddings.base_url,
            timeout=60.0,
        )
        if (config.embeddings != config.chat):
            log.info(f"Embeddings endpoint: {config.embeddings.base_url}")
    return _embedding_client


class EmbeddingUnavailable(RuntimeError):
    """The embeddings endpoint isn't serving the configured model.

    Raised in place of the raw client error so the cog can tell the user what
    to fix — the usual cause is a chat-only backend being asked for
    embeddings, which reports itself as a plain 404 on an unknown model.
    """


async def embed_text(text: str) -> list[float]:
    """Embed a single string via the configured OpenAI-compatible endpoint."""
    client = _get_embedding_client()
    try:
        response = await client.embeddings.create(
            model=config.embedding_model, input=text
        )
    except Exception as exc:
        raise EmbeddingUnavailable(
            f"Could not embed text with '{config.embedding_model}' at "
            f"{config.embeddings.base_url}: {exc}"
            + (
                ""
                if (config.embeddings != config.chat)
                else " — if this backend serves no embedding models, point "
                "EMBEDDING_HOST at one that does (LM Studio, Ollama, …)."
            )
        ) from exc
    return response.data[0].embedding


# ── Public API ────────────────────────────────────────────────────────────────

# `k` for "no limit". Spelled as a sentinel rather than a huge number because
# it reaches the caller from a slash-command argument and a tool argument, and
# both need one documented value to mean "everything you have".
ALL_RESULTS = -1


@dataclass
class KnowledgeMatch:
    id: int
    content: str
    source: Optional[str]
    distance: float


async def add_knowledge(content: str, source: str | None = None, actor: str | None = None) -> int:
    """Embed and store a chunk of text. Returns the new chunk id."""
    vector = await embed_text(content)
    dim = len(vector)

    conn = _connect()
    try:
        _migrate(conn, dim)

        stored_model = _get_meta(conn, "embedding_model")
        stored_dim = _get_meta(conn, "embedding_dim")
        if stored_model is None:
            _set_meta(conn, "embedding_model", config.embedding_model)
            _set_meta(conn, "embedding_dim", str(dim))
        elif stored_dim is not None and int(stored_dim) != dim:
            raise ValueError(
                f"Embedding dimension mismatch: DB was built with '{stored_model}' "
                f"({stored_dim}-dim) but current EMBEDDING_MODEL '{config.embedding_model}' "
                f"produced {dim}-dim vectors. Re-embed existing chunks before mixing models."
            )

        now = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        cur = conn.execute(
            "INSERT INTO chunks (content, source, actor, embedding_model, created_at) "
            "VALUES (?, ?, ?, ?, ?)",
            (content, source, actor, config.embedding_model, now),
        )
        chunk_id = cur.lastrowid

        conn.execute(
            "INSERT INTO vec_chunks (rowid, embedding) VALUES (?, ?)",
            (chunk_id, sqlite_vec.serialize_float32(vector)),
        )

        conn.execute(
            "INSERT INTO audit_log (ts, action, chunk_id, actor, content_snapshot) "
            "VALUES (?, 'add', ?, ?, ?)",
            (now, chunk_id, actor, content),
        )

        conn.commit()
        return chunk_id
    finally:
        conn.close()


async def search_knowledge(query: str, k: int = 5) -> list[KnowledgeMatch]:
    """Return the k most semantically similar stored chunks to the query.

    A negative `k` (see ALL_RESULTS) returns every stored entry, still ordered
    by distance: vec0 needs a concrete k, so the row count stands in for one.
    """
    vector = await embed_text(query)

    conn = _connect()
    try:
        _migrate(conn, len(vector))
        if k < 0:
            k = conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]
        # vec0 rejects k = 0, and an empty store has nothing to rank anyway.
        if k == 0:
            return []
        rows = conn.execute(
            """
            SELECT chunks.id AS id, chunks.content AS content, chunks.source AS source,
                   vec_chunks.distance AS distance
            FROM vec_chunks
            JOIN chunks ON chunks.id = vec_chunks.rowid
            WHERE vec_chunks.embedding MATCH ? AND k = ?
            ORDER BY vec_chunks.distance
            """,
            (sqlite_vec.serialize_float32(vector), k),
        ).fetchall()
        return [
            KnowledgeMatch(id=r["id"], content=r["content"], source=r["source"], distance=r["distance"])
            for r in rows
        ]
    finally:
        conn.close()


async def forget_knowledge(chunk_id: int, actor: str | None = None) -> Optional[str]:
    """Delete a chunk by id. Returns what was deleted, or None if there was no
    such entry.

    The content rather than a bare "did it work": both callers say what was
    forgotten — the admin command in its confirmation, the tool in the sentence
    the model relays — and it has to be read before the DELETE either way,
    since the audit log snapshots it.
    """
    conn = _connect()
    try:
        # A store nothing was ever added to has no tables at all, and unlike
        # its two siblings this function has no vector to size `_migrate`'s
        # vec0 table with — nor any reason to create one. "Nothing to delete"
        # is the honest answer, and the alternative is a caller relaying
        # `no such table: chunks` to somebody in a Discord channel.
        if conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'chunks'"
        ).fetchone() is None:
            return None

        row = conn.execute("SELECT content FROM chunks WHERE id = ?", (chunk_id,)).fetchone()
        if row is None:
            return None

        now = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        conn.execute(
            "INSERT INTO audit_log (ts, action, chunk_id, actor, content_snapshot) "
            "VALUES (?, 'forget', ?, ?, ?)",
            (now, chunk_id, actor, row["content"]),
        )
        conn.execute("DELETE FROM vec_chunks WHERE rowid = ?", (chunk_id,))
        conn.execute("DELETE FROM chunks WHERE id = ?", (chunk_id,))
        conn.commit()
        return row["content"]
    finally:
        conn.close()


async def edit_knowledge(
    chunk_id: int, content: str, source: str | None = None, actor: str | None = None
) -> Optional[str]:
    """Replace a chunk's content in place, re-embedding it. Returns the old
    content, or None if there was no such entry.

    Same id, new text and vector — a correction is still the entry the model
    already pointed a #id at, not a delete-and-re-add that would hand out a
    new one. The audit log snapshots what was there before the change, same
    as `forget_knowledge`.
    """
    vector = await embed_text(content)

    conn = _connect()
    try:
        if conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'chunks'"
        ).fetchone() is None:
            return None

        row = conn.execute(
            "SELECT content, source FROM chunks WHERE id = ?", (chunk_id,)
        ).fetchone()
        if row is None:
            return None

        now = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        conn.execute(
            "INSERT INTO audit_log (ts, action, chunk_id, actor, content_snapshot) "
            "VALUES (?, 'edit', ?, ?, ?)",
            (now, chunk_id, actor, row["content"]),
        )
        conn.execute(
            "UPDATE chunks SET content = ?, source = ?, embedding_model = ? WHERE id = ?",
            (content, source if source is not None else row["source"], config.embedding_model, chunk_id),
        )
        conn.execute(
            "UPDATE vec_chunks SET embedding = ? WHERE rowid = ?",
            (sqlite_vec.serialize_float32(vector), chunk_id),
        )
        conn.commit()
        return row["content"]
    finally:
        conn.close()


def embedding_status() -> dict[str, Any]:
    """Report the embedding model the DB was built with vs. the currently configured one."""
    if not os.path.exists(config.rag_db_path):
        return {"exists": False}

    conn = _connect()
    try:
        stored_model = _get_meta(conn, "embedding_model")
        stale = conn.execute(
            "SELECT COUNT(*) FROM chunks WHERE embedding_model != ?", (config.embedding_model,)
        ).fetchone()[0]
        total = conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]
        return {
            "exists": True,
            "stored_model": stored_model,
            "current_model": config.embedding_model,
            "endpoint": config.embeddings.base_url,
            "stale_chunks": stale,
            "total_chunks": total,
        }
    finally:
        conn.close()
