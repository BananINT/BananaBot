"""
tests/test_meme_tools.py — Unit tests for Meme-Api tool integration.
"""
from __future__ import annotations

import os
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

# Ensure config environment variables are set before imports
os.environ.setdefault("DISCORD_TOKEN", "x")
os.environ.setdefault("ADMIN_USER_ID", "1")

from bananabot.tools.image_tools import start_collecting, take_pending
from bananabot.tools.meme_tools import (
    TOPIC_ALIASES,
    download_image_bytes,
    fetch_meme,
    fetch_meme_data,
    sanitize_subreddit,
)


def test_sanitize_subreddit():
    assert sanitize_subreddit("r/ProgrammerHumor") == "ProgrammerHumor"
    assert sanitize_subreddit("/r/wholesomememes") == "wholesomememes"
    assert sanitize_subreddit("R/dankmemes") == "dankmemes"
    assert sanitize_subreddit("programming") == "ProgrammerHumor"
    assert sanitize_subreddit("coding") == "ProgrammerHumor"
    assert sanitize_subreddit("wholesome") == "wholesomememes"
    assert sanitize_subreddit("history") == "historymemes"
    assert sanitize_subreddit("cats") == "catmemes"
    assert sanitize_subreddit("invalid!sub@name#") == "invalidsubname"


@pytest.mark.asyncio
async def test_fetch_meme_success():
    start_collecting()

    mock_candidates = [
        {
            "postLink": "https://redd.it/test1234",
            "subreddit": "ProgrammerHumor",
            "title": "It works on my machine",
            "url": "https://i.redd.it/test1234.png",
            "nsfw": False,
            "spoiler": False,
            "author": "dev_guru",
            "ups": 4200,
        }
    ]
    fake_png = b"\x89PNG\r\n\x1a\n" + b"fake_png_data"

    with patch("bananabot.tools.meme_tools.fetch_meme_data", new=AsyncMock(return_value=mock_candidates)), \
         patch("bananabot.tools.meme_tools.download_image_bytes", new=AsyncMock(return_value=(fake_png, "png"))), \
         patch("bananabot.tools.meme_tools.is_current_channel_nsfw", return_value=False):

        result = await fetch_meme("programming")

        assert "[Meme attached to reply]" in result
        assert "Title: It works on my machine" in result
        assert "Subreddit: r/ProgrammerHumor" in result
        assert "Author: u/dev_guru" in result
        assert "4,200 upvotes" in result
        assert "https://redd.it/test1234" in result

        held = take_pending()
        assert len(held) == 1
        assert held[0].filename == "meme_ProgrammerHumor_test1234.png"
        assert held[0].data == fake_png


@pytest.mark.asyncio
async def test_fetch_meme_spoiler():
    start_collecting()

    mock_candidates = [
        {
            "postLink": "https://redd.it/spoil99",
            "subreddit": "dankmemes",
            "title": "Movie ending spoiler",
            "url": "https://i.redd.it/spoil99.jpg",
            "nsfw": False,
            "spoiler": True,
            "author": "spoiler_man",
            "ups": 1500,
        }
    ]
    fake_jpg = b"\xff\xd8\xff" + b"fake_jpg_data"

    with patch("bananabot.tools.meme_tools.fetch_meme_data", new=AsyncMock(return_value=mock_candidates)), \
         patch("bananabot.tools.meme_tools.download_image_bytes", new=AsyncMock(return_value=(fake_jpg, "jpg"))), \
         patch("bananabot.tools.meme_tools.is_current_channel_nsfw", return_value=False):

        result = await fetch_meme("dankmemes")

        assert "[Meme attached to reply]" in result
        held = take_pending()
        assert len(held) == 1
        # Verifies Discord spoiler prefix
        assert held[0].filename.startswith("SPOILER_")
        assert held[0].filename == "SPOILER_meme_dankmemes_spoil99.jpg"


@pytest.mark.asyncio
async def test_fetch_meme_nsfw_filtering_in_sfw_channel():
    start_collecting()

    mock_candidates = [
        {
            "postLink": "https://redd.it/nsfw1",
            "subreddit": "nsfw_sub",
            "title": "NSFW Meme",
            "url": "https://i.redd.it/nsfw1.png",
            "nsfw": True,
            "spoiler": False,
            "author": "user1",
            "ups": 500,
        },
        {
            "postLink": "https://redd.it/sfw2",
            "subreddit": "mixed_sub",
            "title": "SFW Meme",
            "url": "https://i.redd.it/sfw2.png",
            "nsfw": False,
            "spoiler": False,
            "author": "user2",
            "ups": 1200,
        },
    ]
    fake_png = b"\x89PNG\r\n\x1a\n" + b"sfw_data"

    with patch("bananabot.tools.meme_tools.fetch_meme_data", new=AsyncMock(return_value=mock_candidates)), \
         patch("bananabot.tools.meme_tools.download_image_bytes", new=AsyncMock(return_value=(fake_png, "png"))), \
         patch("bananabot.tools.meme_tools.is_current_channel_nsfw", return_value=False):

        result = await fetch_meme("mixed_sub")

        # Skipped nsfw1 and picked sfw2
        assert "Title: SFW Meme" in result
        held = take_pending()
        assert len(held) == 1
        assert held[0].filename == "meme_mixed_sub_sfw2.png"


@pytest.mark.asyncio
async def test_fetch_meme_all_nsfw_rejected_in_sfw_channel():
    start_collecting()

    mock_candidates = [
        {
            "postLink": "https://redd.it/nsfw1",
            "subreddit": "nsfw_only",
            "title": "NSFW Meme 1",
            "url": "https://i.redd.it/nsfw1.png",
            "nsfw": True,
            "spoiler": False,
            "author": "user1",
            "ups": 500,
        },
        {
            "postLink": "https://redd.it/nsfw2",
            "subreddit": "nsfw_only",
            "title": "NSFW Meme 2",
            "url": "https://i.redd.it/nsfw2.png",
            "nsfw": True,
            "spoiler": False,
            "author": "user2",
            "ups": 800,
        },
    ]

    with patch("bananabot.tools.meme_tools.fetch_meme_data", new=AsyncMock(return_value=mock_candidates)), \
         patch("bananabot.tools.meme_tools.is_current_channel_nsfw", return_value=False):

        result = await fetch_meme("nsfw_only")

        assert "Notice: The requested subreddit or meme contains NSFW content" in result
        held = take_pending()
        assert len(held) == 0


@pytest.mark.asyncio
async def test_fetch_meme_nsfw_permitted_in_nsfw_channel():
    start_collecting()

    mock_candidates = [
        {
            "postLink": "https://redd.it/nsfw1",
            "subreddit": "nsfw_sub",
            "title": "NSFW Allowed",
            "url": "https://i.redd.it/nsfw1.png",
            "nsfw": True,
            "spoiler": False,
            "author": "user1",
            "ups": 999,
        }
    ]
    fake_png = b"\x89PNG\r\n\x1a\n" + b"nsfw_data"

    with patch("bananabot.tools.meme_tools.fetch_meme_data", new=AsyncMock(return_value=mock_candidates)), \
         patch("bananabot.tools.meme_tools.download_image_bytes", new=AsyncMock(return_value=(fake_png, "png"))), \
         patch("bananabot.tools.meme_tools.is_current_channel_nsfw", return_value=True):

        result = await fetch_meme("nsfw_sub")

        assert "Title: NSFW Allowed" in result
        held = take_pending()
        assert len(held) == 1


@pytest.mark.asyncio
async def test_fetch_meme_not_found():
    start_collecting()

    with patch("bananabot.tools.meme_tools.fetch_meme_data", new=AsyncMock(return_value=None)):
        result = await fetch_meme("non_existent_sub_12345")
        assert "Error: No memes found for r/non_existent_sub_12345" in result
        assert len(take_pending()) == 0
