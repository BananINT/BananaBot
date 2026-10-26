"""
tests/test_knowledge_collection_tool.py — Tests for create_knowledge_collection AI tool.
"""
from __future__ import annotations

import os
from unittest.mock import AsyncMock, patch
import pytest

from bananabot.config import config
from bananabot.engines.payloads import describe_tool
from bananabot.tools.knowledge_tools import (
    attribution,
    create_knowledge_collection,
)
import bananabot.rag as rag


@pytest.fixture(autouse=True)
def store(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "rag_db_path", str(tmp_path / "knowledge.db"))


@pytest.mark.asyncio
async def test_create_knowledge_collection_success() -> None:
    coll_name = "test_custom_coll_1"
    with attribution("Alice", "BananaBot"):
        res = await create_knowledge_collection(coll_name, description="Project Alpha notes")
        assert f"Created knowledge collection '{coll_name}'" in res
        assert "Project Alpha notes" in res

        # Verify collection actually exists in DB
        collections = await rag.list_collections()
        matching = [c for c in collections if c["name"] == coll_name]
        assert len(matching) == 1
        assert matching[0]["description"] == "Project Alpha notes"


@pytest.mark.asyncio
async def test_create_knowledge_collection_already_exists() -> None:
    coll_name = "test_duplicate_coll"
    await rag.create_collection(coll_name)

    res = await create_knowledge_collection(coll_name)
    assert f"Collection '{coll_name}' already exists." in res


@pytest.mark.asyncio
@pytest.mark.parametrize("invalid_name", ["", "   ", "all", "ALL", "general", "General"])
async def test_create_knowledge_collection_invalid_names(invalid_name: str) -> None:
    res = await create_knowledge_collection(invalid_name)
    assert "Error:" in res


@pytest.mark.asyncio
async def test_create_knowledge_collection_too_long() -> None:
    long_name = "x" * 65
    res = await create_knowledge_collection(long_name)
    assert "Error: collection name cannot exceed 64 characters." in res


def test_describe_tool_create_knowledge_collection() -> None:
    schema = describe_tool(create_knowledge_collection)
    assert schema.name == "create_knowledge_collection"
    assert "name" in schema.parameters["properties"]
    assert "description" in schema.parameters["properties"]
    assert "name" in schema.parameters.get("required", [])
