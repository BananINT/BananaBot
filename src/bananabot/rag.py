"""
rag.py — Long-term knowledge base backed by sqlite-vec.

One local SQLite file holds everything: the raw text chunks, their vector
embeddings (via the sqlite-vec extension), and an audit log of who
added/removed what and when. Schema changes are tracked with SQLite's
built-in PRAGMA user_version so the DB can evolve without hand-editing.

Chunks are segmented into named collections rather than split across
separate files — a `collection` column on `chunks` and a matching partition
key on the `vec_chunks` vec0 table, registered in a `collections` table.
Every pre-existing entry lives in `general`, the collection every call site
defaults to, so segmenting data is opt-in.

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

_SCHEMA_VERSION = 3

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

    if current < 2:
        # Collections segment the one file into named partitions instead of
        # separate DBs: one connection, one audit_log, and a `general`
        # collection every pre-existing chunk backfills into so nothing that
        # already worked changes behavior.
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS collections (
                name TEXT PRIMARY KEY,
                description TEXT,
                created_by TEXT,
                created_at TEXT NOT NULL
            );
            """
        )
        conn.execute(
            "INSERT OR IGNORE INTO collections (name, description, created_by, created_at) "
            "VALUES ('general', 'Default catch-all knowledge base', NULL, ?)",
            (time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),),
        )

        chunk_cols = {row["name"] for row in conn.execute("PRAGMA table_info(chunks)")}
        if "collection" not in chunk_cols:
            conn.execute("ALTER TABLE chunks ADD COLUMN collection TEXT NOT NULL DEFAULT 'general'")

        audit_cols = {row["name"] for row in conn.execute("PRAGMA table_info(audit_log)")}
        if "collection" not in audit_cols:
            conn.execute("ALTER TABLE audit_log ADD COLUMN collection TEXT")

        # vec0 virtual tables can't gain a column via ALTER, so a table built
        # before collections existed has to be rebuilt with a partition key
        # and have its rows copied across. Renaming the old table isn't an
        # option either: vec0's shadow tables (vec_chunks_info, etc.) don't
        # follow an ALTER TABLE RENAME, so the new table's own shadow tables
        # collide with them on create — dropped and copied via Python instead.
        vec_cols = {row["name"] for row in conn.execute("PRAGMA table_info(vec_chunks)")}
        if "collection" not in vec_cols:
            existing_dim = dim
            dim_row = conn.execute("SELECT value FROM meta WHERE key = 'embedding_dim'").fetchone()
            if dim_row:
                existing_dim = int(dim_row["value"])
            old_rows = conn.execute(
                "SELECT vec_chunks.rowid AS rowid, chunks.collection AS collection, "
                "vec_chunks.embedding AS embedding "
                "FROM vec_chunks JOIN chunks ON chunks.id = vec_chunks.rowid"
            ).fetchall()
            conn.execute("DROP TABLE vec_chunks")
            conn.execute(
                f"CREATE VIRTUAL TABLE vec_chunks USING vec0("
                f"collection text partition key, embedding float[{existing_dim}])"
            )
            conn.executemany(
                "INSERT INTO vec_chunks (rowid, collection, embedding) VALUES (?, ?, ?)",
                [(r["rowid"], r["collection"], r["embedding"]) for r in old_rows],
            )

        conn.execute("PRAGMA user_version = 2")
        conn.commit()

    if current < 3:
        # A chunk can now be a caption for a stored file rather than the
        # memory itself — the file lives on disk (_media_dir()), the caption
        # is what's embedded and searched. `kind` distinguishes them; the
        # other columns are only ever set together, alongside a media file.
        chunk_cols = {row["name"] for row in conn.execute("PRAGMA table_info(chunks)")}
        if "kind" not in chunk_cols:
            conn.execute("ALTER TABLE chunks ADD COLUMN kind TEXT NOT NULL DEFAULT 'text'")
        if "media_path" not in chunk_cols:
            conn.execute("ALTER TABLE chunks ADD COLUMN media_path TEXT")
        if "media_filename" not in chunk_cols:
            conn.execute("ALTER TABLE chunks ADD COLUMN media_filename TEXT")
        if "media_mime" not in chunk_cols:
            conn.execute("ALTER TABLE chunks ADD COLUMN media_mime TEXT")

        conn.execute("PRAGMA user_version = 3")
        conn.commit()


def _media_dir() -> str:
    """Where stored files live, alongside the DB rather than inside it."""
    return os.path.join(os.path.dirname(config.rag_db_path) or ".", "media")


def _delete_media_file(media_path: Optional[str]) -> None:
    """Remove a chunk's file from disk, if it had one. Best-effort: called
    after the row is already gone, so there's nothing left to roll back to."""
    if not media_path:
        return
    try:
        os.remove(media_path)
    except OSError as exc:
        log.warning(f"Could not remove stored media at {media_path}: {exc}")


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


def reset_embedding_client() -> None:
    """Clear the cached AsyncOpenAI embedding client so changes to config.embeddings take effect."""
    global _embedding_client
    _embedding_client = None


async def test_embedding_probe() -> tuple[bool, str]:
    """Test reachability and function of config.embeddings by calculating a single embedding."""
    import time
    start = time.perf_counter()
    try:
        vec = await embed_text("BananaBot embedding reachability probe")
        latency_ms = (time.perf_counter() - start) * 1000.0
        dim = len(vec)
        return (
            True,
            f"🟢 **Embeddings OK**: Generated test vector in {latency_ms:.0f}ms.\n"
            f"• Model: `{config.embedding_model}`\n"
            f"• Dimension: **{dim}**\n"
            f"• Endpoint: `{config.embeddings.base_url}`",
        )
    except Exception as exc:
        return (
            False,
            f"🔴 **Embeddings Probe Failed**: Could not embed with `{config.embedding_model}` at `{config.embeddings.base_url}`.\n"
            f"• Error: {exc}",
        )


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


async def _resolve_dim() -> int:
    """The embedding dimension to migrate a connection with.

    Read from `meta` if the DB already exists; otherwise a collection is
    being created before anything was ever remembered, so there's no vector
    on hand to size vec0 with — embed a throwaway string instead. Only ever
    costs a real request on the very first write to a brand new deployment.
    """
    if os.path.exists(config.rag_db_path):
        conn = _connect()
        try:
            stored = _get_meta(conn, "embedding_dim")
            if stored:
                return int(stored)
        finally:
            conn.close()
    vector = await embed_text(" ")
    return len(vector)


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
    kind: str = "text"
    media_path: Optional[str] = None
    media_filename: Optional[str] = None


async def add_knowledge(
    content: str,
    source: str | None = None,
    actor: str | None = None,
    collection: str = "general",
    kind: str = "text",
    media_data: bytes | None = None,
    media_filename: str | None = None,
    media_mime: str | None = None,
) -> int:
    """Embed and store a chunk of text in a collection. Returns the new chunk id.

    `content` is what gets embedded and searched. When `kind` isn't "text",
    `media_data`/`media_filename` are required — the file is written under
    `_media_dir()` and `content` becomes its caption rather than the memory
    itself.
    """
    if kind != "text" and (media_data is None or media_filename is None):
        raise ValueError("media_data and media_filename are required when kind is not 'text'.")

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

        if conn.execute(
            "SELECT 1 FROM collections WHERE name = ?", (collection,)
        ).fetchone() is None:
            raise ValueError(f"No such collection '{collection}'. Create it first, or use 'general'.")

        now = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        cur = conn.execute(
            "INSERT INTO chunks "
            "(content, source, actor, embedding_model, created_at, collection, kind, media_filename, media_mime) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (content, source, actor, config.embedding_model, now, collection, kind, media_filename, media_mime),
        )
        chunk_id = cur.lastrowid

        if kind != "text":
            media_dir = _media_dir()
            os.makedirs(media_dir, exist_ok=True)
            # Prefixed with the chunk id so two files with the same name in
            # different entries can't collide on disk.
            path = os.path.join(media_dir, f"{chunk_id}_{media_filename}")
            with open(path, "wb") as f:
                f.write(media_data)
            conn.execute("UPDATE chunks SET media_path = ? WHERE id = ?", (path, chunk_id))

        conn.execute(
            "INSERT INTO vec_chunks (rowid, collection, embedding) VALUES (?, ?, ?)",
            (chunk_id, collection, sqlite_vec.serialize_float32(vector)),
        )

        conn.execute(
            "INSERT INTO audit_log (ts, action, chunk_id, actor, content_snapshot, collection) "
            "VALUES (?, 'add', ?, ?, ?, ?)",
            (now, chunk_id, actor, content, collection),
        )

        conn.commit()
        return chunk_id
    finally:
        conn.close()


async def search_knowledge(query: str, k: int = 5, collection: str = "general") -> list[KnowledgeMatch]:
    """Return the k most semantically similar stored chunks to the query,
    within one collection.

    A negative `k` (see ALL_RESULTS) returns every stored entry, still ordered
    by distance: vec0 needs a concrete k, so the row count stands in for one.
    """
    vector = await embed_text(query)

    conn = _connect()
    try:
        _migrate(conn, len(vector))
        if k < 0:
            k = conn.execute(
                "SELECT COUNT(*) FROM chunks WHERE collection = ?", (collection,)
            ).fetchone()[0]
        # vec0 rejects k = 0, and an empty store has nothing to rank anyway.
        if k == 0:
            return []
        rows = conn.execute(
            """
            SELECT chunks.id AS id, chunks.content AS content, chunks.source AS source,
                   chunks.kind AS kind, chunks.media_path AS media_path,
                   chunks.media_filename AS media_filename, vec_chunks.distance AS distance
            FROM vec_chunks
            JOIN chunks ON chunks.id = vec_chunks.rowid
            WHERE vec_chunks.collection = ? AND vec_chunks.embedding MATCH ? AND k = ?
            ORDER BY vec_chunks.distance
            """,
            (collection, sqlite_vec.serialize_float32(vector), k),
        ).fetchall()
        return [
            KnowledgeMatch(
                id=r["id"],
                content=r["content"],
                source=r["source"],
                distance=r["distance"],
                kind=r["kind"],
                media_path=r["media_path"],
                media_filename=r["media_filename"],
            )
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

        row = conn.execute(
            "SELECT content, collection, media_path FROM chunks WHERE id = ?", (chunk_id,)
        ).fetchone()
        if row is None:
            return None

        now = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        conn.execute(
            "INSERT INTO audit_log (ts, action, chunk_id, actor, content_snapshot, collection) "
            "VALUES (?, 'forget', ?, ?, ?, ?)",
            (now, chunk_id, actor, row["content"], row["collection"]),
        )
        conn.execute("DELETE FROM vec_chunks WHERE rowid = ?", (chunk_id,))
        conn.execute("DELETE FROM chunks WHERE id = ?", (chunk_id,))
        conn.commit()
        _delete_media_file(row["media_path"])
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
            "SELECT content, source, collection FROM chunks WHERE id = ?", (chunk_id,)
        ).fetchone()
        if row is None:
            return None

        now = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        conn.execute(
            "INSERT INTO audit_log (ts, action, chunk_id, actor, content_snapshot, collection) "
            "VALUES (?, 'edit', ?, ?, ?, ?)",
            (now, chunk_id, actor, row["content"], row["collection"]),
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
        collections = conn.execute("SELECT COUNT(*) FROM collections").fetchone()[0]
        return {
            "exists": True,
            "stored_model": stored_model,
            "current_model": config.embedding_model,
            "endpoint": config.embeddings.base_url,
            "stale_chunks": stale,
            "total_chunks": total,
            "total_collections": collections,
        }
    finally:
        conn.close()


# ── Collections ──────────────────────────────────────────────────────────────

async def create_collection(name: str, description: str | None = None, actor: str | None = None) -> bool:
    """Create a new named knowledge collection. Returns False if it already exists."""
    dim = await _resolve_dim()
    conn = _connect()
    try:
        _migrate(conn, dim)
        if conn.execute("SELECT 1 FROM collections WHERE name = ?", (name,)).fetchone() is not None:
            return False
        now = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        conn.execute(
            "INSERT INTO collections (name, description, created_by, created_at) VALUES (?, ?, ?, ?)",
            (name, description, actor, now),
        )
        conn.commit()
        return True
    finally:
        conn.close()


async def delete_collection(name: str, actor: str | None = None) -> Optional[int]:
    """Delete a collection and every entry stored in it. Returns the number of
    entries removed, or None if there was no such collection.

    `general` can't be deleted — it's the default every existing call site
    already assumes exists.
    """
    if name == "general":
        raise ValueError("The 'general' collection can't be deleted.")

    dim = await _resolve_dim()
    conn = _connect()
    try:
        _migrate(conn, dim)
        if conn.execute("SELECT 1 FROM collections WHERE name = ?", (name,)).fetchone() is None:
            return None

        rows = conn.execute(
            "SELECT id, content, media_path FROM chunks WHERE collection = ?", (name,)
        ).fetchall()
        now = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        for row in rows:
            conn.execute(
                "INSERT INTO audit_log (ts, action, chunk_id, actor, content_snapshot, collection) "
                "VALUES (?, 'forget', ?, ?, ?, ?)",
                (now, row["id"], actor, row["content"], name),
            )
        conn.execute("DELETE FROM vec_chunks WHERE collection = ?", (name,))
        conn.execute("DELETE FROM chunks WHERE collection = ?", (name,))
        conn.execute("DELETE FROM collections WHERE name = ?", (name,))
        conn.commit()
        for row in rows:
            _delete_media_file(row["media_path"])
        return len(rows)
    finally:
        conn.close()


async def list_collections() -> list[dict[str, Any]]:
    """List every collection with its description and entry count."""
    dim = await _resolve_dim()
    conn = _connect()
    try:
        _migrate(conn, dim)
        rows = conn.execute(
            "SELECT collections.name AS name, collections.description AS description, "
            "COUNT(chunks.id) AS count "
            "FROM collections LEFT JOIN chunks ON chunks.collection = collections.name "
            "GROUP BY collections.name ORDER BY collections.name"
        ).fetchall()
        return [{"name": r["name"], "description": r["description"], "count": r["count"]} for r in rows]
    finally:
        conn.close()
