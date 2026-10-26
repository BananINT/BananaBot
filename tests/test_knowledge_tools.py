"""
Tests for the knowledge tools, and for `forget` in particular.

`remember` and `recall` are forgiving: a bad store is a miss, a bad search is a
near-miss, and both are visible in the reply. `forget` is the one operation
here that destroys something, on a store any user can drive through the model,
so what it does when it is *wrong* matters more than what it does when it is
right — a deletion that reports success without deleting, or that deletes
without saying what, is not something anyone in the channel can catch.

The embedding endpoint is stubbed: these tests are about the store, and the
one thing a real one would add is a network dependency.
"""
from __future__ import annotations

import os
import sqlite3

import pytest

# config.py exits the process on a missing variable, and it's imported
# transitively by nearly everything. Satisfy it before the first import.
os.environ.setdefault("DISCORD_TOKEN", "x")
os.environ.setdefault("ADMIN_USER_ID", "1")

from bananabot import rag  # noqa: E402
from bananabot.config import config  # noqa: E402
from bananabot.engines.payloads import describe_tool  # noqa: E402
from bananabot.tools.knowledge_tools import (  # noqa: E402
    attribution,
    forget,
    recall,
    remember,
)


@pytest.fixture(autouse=True)
def store(tmp_path, monkeypatch):
    """A knowledge base of our own, and no embedding server."""
    monkeypatch.setattr(config, "rag_db_path", str(tmp_path / "knowledge.db"))

    async def fake_embed(text: str) -> list[float]:
        # Same vector for everything: these tests never assert on ranking, and
        # a real embedding would only add a network call to each of them.
        return [0.1] * 8

    monkeypatch.setattr(rag, "embed_text", fake_embed)


def _audit() -> list[sqlite3.Row]:
    conn = sqlite3.connect(config.rag_db_path)
    conn.row_factory = sqlite3.Row
    try:
        return conn.execute("SELECT * FROM audit_log ORDER BY id").fetchall()
    finally:
        conn.close()


# ── The round trip ────────────────────────────────────────────────────────────

async def test_what_is_remembered_can_be_forgotten():
    with attribution("Alice", "BananaBot"):
        stored = await remember("Alice's deploy window is Thursday")
        entry_id = int(stored.split("#")[1].split()[0].rstrip("."))

        assert "Thursday" in await recall("deploy window")
        await forget(entry_id)
        assert "Thursday" not in await recall("deploy window")


async def test_the_deletion_says_what_it_deleted():
    """An id says nothing about what was removed, and this is the one thing
    the model can do here that nobody in the channel can undo."""
    with attribution("Alice", "BananaBot"):
        stored = await remember("The staging key rotates on the 1st")
        entry_id = int(stored.split("#")[1].split()[0].rstrip("."))

        result = await forget(entry_id)

    assert "staging key rotates" in result
    assert f"#{entry_id}" in result


async def test_forgetting_something_that_was_never_there_claims_nothing():
    """The model relays this sentence. "Deleted" would be a lie about the
    store, and an apology would be a lie about the outcome — the entry is
    gone either way."""
    result = await forget(4242)

    assert "no entry" in result.lower()
    assert "deleted entry" not in result.lower()


# ── Nothing is really destroyed ───────────────────────────────────────────────

async def test_a_deletion_is_recoverable_and_attributed():
    """The audit log is what makes an unrestricted `forget` safe to hand to a
    model: the content is snapshotted, and whoever asked for it is named."""
    with attribution("Alice", "BananaBot"):
        stored = await remember("Bob hates pineapple")
        entry_id = int(stored.split("#")[1].split()[0].rstrip("."))
        await forget(entry_id)

    deletion = [row for row in _audit() if row["action"] == "forget"]
    assert len(deletion) == 1
    assert deletion[0]["content_snapshot"] == "Bob hates pineapple"
    assert deletion[0]["actor"] == "Alice"


async def test_an_unattributed_deletion_still_names_someone():
    """A generation that bound no attribution credits the bot rather than
    writing NULL into the one record of who removed something."""
    with attribution("Alice", "BananaBot"):
        stored = await remember("something")
        entry_id = int(stored.split("#")[1].split()[0].rstrip("."))

    await forget(entry_id)

    deletion = [row for row in _audit() if row["action"] == "forget"][0]
    assert deletion["actor"] == "BananaBot"


# ── What the model is told about it ───────────────────────────────────────────

def test_forget_takes_an_id_and_nothing_else():
    """By id rather than by query, because a vector search's nearest hit is
    routinely only adjacent to what was asked for — and deleting the wrong
    memory is not a mistake anyone can see happen."""
    schema = describe_tool(forget)

    assert schema.parameters["required"] == ["entry_id"]
    assert schema.parameters["properties"]["entry_id"]["type"] == "integer"
    assert "recall" in schema.description


# ── Hybrid & Keyword Search Fallback ──────────────────────────────────────────

async def test_keyword_search_fallback_when_embeddings_fail(monkeypatch):
    """When the embeddings endpoint goes offline, recall still finds relevant
    information via FTS5 keyword search instead of raising an error."""
    with attribution("Alice", "BananaBot"):
        await remember("The production database replica is on server Zeus")
        await remember("Bob likes strawberry cupcakes")

    # Simulate embeddings endpoint going offline
    async def failing_embed(text: str) -> list[float]:
        raise rag.EmbeddingUnavailable("Embeddings endpoint offline")

    monkeypatch.setattr(rag, "embed_text", failing_embed)

    result = await recall("database replica Zeus")
    assert "Zeus" in result
    assert "strawberry" not in result


async def test_add_knowledge_fallback_when_embeddings_fail(monkeypatch):
    """When the embeddings endpoint is down, remember stores chunks as
    keyword-only entries so that knowledge is not lost and stays searchable."""
    async def failing_embed(text: str) -> list[float]:
        raise rag.EmbeddingUnavailable("Embeddings endpoint unreachable")

    monkeypatch.setattr(rag, "embed_text", failing_embed)

    with attribution("Alice", "BananaBot"):
        res = await remember("Emergency rollback procedure: trigger failover script")
        assert "Remembered as entry" in res

    # Verify it can be retrieved via keyword search
    recalled = await recall("Emergency rollback procedure")
    assert "failover script" in recalled

    # Check that it's flagged as unembedded in the database
    conn = sqlite3.connect(config.rag_db_path)
    conn.row_factory = sqlite3.Row
    try:
        row = conn.execute("SELECT embedding_model FROM chunks WHERE content LIKE '%failover%'").fetchone()
        assert row["embedding_model"] == "none"
        # It shouldn't have an entry in vec_chunks
        vec_row = conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='vec_chunks'"
        ).fetchone()
        if vec_row:
            has_vec = conn.execute("SELECT COUNT(*) FROM vec_chunks").fetchone()[0]
            assert has_vec == 0
    finally:
        conn.close()


async def test_hybrid_search_rrf_ranking(monkeypatch):
    """Chunks matching both semantic embeddings and exact keywords are
    boosted to the top by Reciprocal Rank Fusion."""
    vectors = {
        "query": [1.0, 0.0, 0.0, 0.0],
        "red supersonic car vehicle track": [0.99, 0.0, 0.0, 0.0], # best semantic AND keywords
        "fast automobile highway transit": [0.8, 0.0, 0.0, 0.0],   # good semantic, no keywords
        "supersonic car speed record": [0.0, 1.0, 0.0, 0.0],       # orthogonal semantic, keywords only
    }

    async def routed_embed(text: str) -> list[float]:
        for k, v in vectors.items():
            if k in text:
                return v
        return [0.0, 0.0, 0.0, 0.0]

    monkeypatch.setattr(rag, "embed_text", routed_embed)

    await rag.add_knowledge("fast automobile highway transit")
    await rag.add_knowledge("red supersonic car vehicle track")
    await rag.add_knowledge("supersonic car speed record")

    matches = await rag.search_knowledge("query supersonic car", k=3, mode="hybrid")
    assert len(matches) == 3
    # The chunk matching BOTH semantic query vector and supersonic car keywords must rank first
    assert matches[0].content == "red supersonic car vehicle track"


async def test_search_modes(monkeypatch):
    """Test explicit search modes: keyword, vector, and hybrid."""
    with attribution("Alice", "BananaBot"):
        await remember("Kubernetes pod scaling threshold is 80%")

    # Keyword search does not call embed_text
    embed_called = False
    async def spy_embed(text: str):
        nonlocal embed_called
        embed_called = True
        return [0.1] * 8

    monkeypatch.setattr(rag, "embed_text", spy_embed)

    kw_matches = await rag.search_knowledge("Kubernetes pod", mode="keyword")
    assert len(kw_matches) == 1
    assert "80%" in kw_matches[0].content
    assert not embed_called, "Keyword search must not call embed_text"

    # Vector search calls embed_text
    vec_matches = await rag.search_knowledge("Kubernetes pod", mode="vector")
    assert len(vec_matches) == 1
    assert embed_called, "Vector search must call embed_text"


async def test_fts_query_sanitizer_edge_cases():
    """Sanitizer properly handles apostrophes, hyphens, quotes, boolean operators,
    and returns matches without SQLite syntax errors."""
    with attribution("Alice", "BananaBot"):
        await remember("Alice's deploy-window on C++ service: (port: 8080) NOT down")

    queries = [
        "Alice's deploy-window",
        "NOT OR AND",
        "(port: 8080)",
        "\"exact phrase\"",
        "C++ service?",
        "??? !!!",
    ]

    for q in queries:
        # Must not raise sqlite3.OperationalError: syntax error
        matches = await rag.search_knowledge(q, mode="keyword")
        if q == "Alice's deploy-window":
            assert len(matches) == 1
            assert "8080" in matches[0].content


async def test_fts_triggers_on_edit_and_forget():
    """FTS index is updated when chunks are edited or forgotten."""
    cid = await rag.add_knowledge("Staging master secret key is Alpha")

    matches_before = await rag.search_knowledge("Alpha", mode="keyword")
    assert len(matches_before) == 1

    # Edit chunk
    await rag.edit_knowledge(cid, "Staging master secret key is Omega")
    assert len(await rag.search_knowledge("Alpha", mode="keyword")) == 0
    matches_after_edit = await rag.search_knowledge("Omega", mode="keyword")
    assert len(matches_after_edit) == 1

    # Forget chunk
    await rag.forget_knowledge(cid)
    assert len(await rag.search_knowledge("Omega", mode="keyword")) == 0


async def test_reembed_stale_chunks(monkeypatch):
    """reembed_stale_chunks re-embeds keyword-only and stale entries once embeddings are back."""
    # First, store an entry when embeddings are failing
    async def failing_embed(text: str) -> list[float]:
        raise rag.EmbeddingUnavailable("Offline")

    monkeypatch.setattr(rag, "embed_text", failing_embed)
    await rag.add_knowledge("Unembedded chunk waiting for embedding server")

    status = rag.embedding_status()
    assert status["stale_chunks"] >= 1

    # Now restore embedding server
    async def working_embed(text: str) -> list[float]:
        return [0.2] * 8

    monkeypatch.setattr(rag, "embed_text", working_embed)
    reembed_res = await rag.reembed_stale_chunks()
    assert reembed_res["reembedded"] >= 1

    status_after = rag.embedding_status()
    assert status_after["stale_chunks"] == 0


async def test_collections_scoping():
    """Keyword and hybrid search respect collection boundaries."""
    await rag.create_collection("confidential")
    await rag.add_knowledge("Top secret mission Apollo", collection="confidential")
    await rag.add_knowledge("Public documentation Apollo", collection="general")

    gen_hits = await rag.search_knowledge("Apollo", collection="general", mode="keyword")
    assert len(gen_hits) == 1
    assert "Public documentation" in gen_hits[0].content

    conf_hits = await rag.search_knowledge("Apollo", collection="confidential", mode="keyword")
    assert len(conf_hits) == 1
    assert "Top secret mission" in conf_hits[0].content


def test_embedding_gemma_formatting(monkeypatch):
    """EmbeddingGemma models use task prefixes for asymmetric retrieval."""
    monkeypatch.setattr(config, "embedding_model", "embeddinggemma-2-27b")

    q = rag._format_embedding_input("how to bake bread", is_query=True)
    assert q == "task: search result | query: how to bake bread"

    doc = rag._format_embedding_input("Baking bread requires flour and yeast.", is_query=False, title="Bread Recipe")
    assert doc == "title: Bread Recipe | text: Baking bread requires flour and yeast."

    doc_no_title = rag._format_embedding_input("Simple plain text.", is_query=False, title=None)
    assert doc_no_title == "title: none | text: Simple plain text."

    # Standard models are untouched
    monkeypatch.setattr(config, "embedding_model", "text-embedding-3-small")
    standard_q = rag._format_embedding_input("how to bake bread", is_query=True)
    assert standard_q == "how to bake bread"


def test_l2_normalization():
    import math
    vec = [3.0, 4.0]
    norm_vec = rag._l2_normalize(vec)
    length = math.sqrt(sum(x * x for x in norm_vec))
    assert math.isclose(length, 1.0, rel_tol=1e-5)


async def test_document_chunk_hierarchy_and_forget():
    """Large documents are split into multiple chunks linked to a document row."""
    # Create 3 distinct paragraphs totalling > 1500 chars
    p1 = "Paragraph Alpha. " * 40
    p2 = "Paragraph Beta. " * 40
    p3 = "Paragraph Gamma. " * 40
    long_doc = f"{p1}\n\n{p2}\n\n{p3}"

    primary_id = await rag.add_knowledge(long_doc, title="Large Document")
    assert primary_id > 0

    conn = sqlite3.connect(config.rag_db_path)
    conn.row_factory = sqlite3.Row
    try:
        # Verify documents table row
        doc_rows = conn.execute("SELECT * FROM documents").fetchall()
        assert len(doc_rows) == 1
        doc_id = doc_rows[0]["id"]
        assert doc_rows[0]["title"] == "Large Document"
        assert len(doc_rows[0]["raw_content"]) == len(long_doc)

        # Verify multiple chunks linked to doc_id
        chunk_rows = conn.execute("SELECT * FROM chunks WHERE document_id = ? ORDER BY chunk_index", (doc_id,)).fetchall()
        assert len(chunk_rows) >= 3
        assert chunk_rows[0]["chunk_index"] == 0
        assert chunk_rows[1]["chunk_index"] == 1
    finally:
        conn.close()

    # Forgetting the primary chunk forgets the entire document and all chunks
    deleted = await rag.forget_knowledge(primary_id)
    assert deleted is not None

    conn = sqlite3.connect(config.rag_db_path)
    try:
        assert conn.execute("SELECT COUNT(*) FROM documents").fetchone()[0] == 0
        assert conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0] == 0
    finally:
        conn.close()


async def test_cross_collection_search():
    """Searching with collection='all' returns results across all partitions."""
    await rag.create_collection("dev")
    await rag.create_collection("ops")

    await rag.add_knowledge("Python backend flask architecture", collection="dev")
    await rag.add_knowledge("Kubernetes container orchestration cluster", collection="ops")

    all_hits = await rag.search_knowledge("architecture OR cluster", collection="all", mode="keyword")
    assert len(all_hits) == 2
    collections = {h.collection for h in all_hits}
    assert collections == {"dev", "ops"}

    # Test recall with collection='all' displays collection badges
    recalled = await recall("Kubernetes", collection="all")
    assert "[ops]" in recalled


async def test_media_attachment_text_indexing():
    """Text files attached to remember are extracted and chunked."""
    text_data = b"def secret_algorithm():\n    return 42 * 1337\n"
    cid = await rag.add_knowledge(
        content="Caption for helper script",
        kind="file",
        media_data=text_data,
        media_filename="algorithm.py",
        media_mime="text/x-python",
    )
    assert cid > 0

    hits = await rag.search_knowledge("secret_algorithm", collection="general", mode="keyword")
    assert len(hits) >= 1
    assert any("secret_algorithm" in h.content for h in hits)


