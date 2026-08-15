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
from bananabot.engine_payloads import describe_tool  # noqa: E402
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
