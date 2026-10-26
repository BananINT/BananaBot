"""
Tests for Generative Meme Studio (create_meme).
"""
from __future__ import annotations

import os
import pytest

os.environ.setdefault("DISCORD_TOKEN", "x")
os.environ.setdefault("ADMIN_USER_ID", "1")

from bananabot.tools.image_tools import start_collecting, take_pending
from bananabot.tools.meme_tools import SUPPORTED_TEMPLATES, create_meme


@pytest.fixture(autouse=True)
def image_collector():
    start_collecting()
    yield
    take_pending()


@pytest.mark.asyncio
async def test_create_meme_invalid_template():
    res = await create_meme("non_existent_meme", "top", "bottom")
    assert "Error: Unknown meme template" in res
    assert take_pending() == []


@pytest.mark.asyncio
async def test_create_meme_empty_text():
    res = await create_meme("drake", "", "")
    assert "Error: Please provide at least top_text or bottom_text" in res
    assert take_pending() == []


@pytest.mark.asyncio
async def test_create_meme_drake():
    res = await create_meme("drake", "Writing tests", "Testing in prod 🔥")
    assert "[Meme 'drake' created and attached to reply]" in res

    pending = take_pending()
    assert len(pending) == 1
    assert pending[0].filename == "meme_drake.png"
    assert pending[0].data.startswith(b"\x89PNG")
    assert len(pending[0].data) > 10000


@pytest.mark.asyncio
async def test_create_meme_all_supported_templates():
    for tpl in SUPPORTED_TEMPLATES:
        res = await create_meme(tpl, "Left / Top Text", "Right / Bottom Text", "Extra", "Fourth")
        assert f"[Meme '{tpl}' created and attached to reply]" in res
        pending = take_pending()
        assert len(pending) == 1
        assert pending[0].filename == f"meme_{tpl}.png"
        assert pending[0].data.startswith(b"\x89PNG")
