"""
Tests for caption_gif: Tenor result parsing and the banner captioning.
"""
from __future__ import annotations

import io
import os
from unittest.mock import AsyncMock, patch

import pytest
from PIL import Image, ImageSequence

os.environ.setdefault("DISCORD_TOKEN", "x")
os.environ.setdefault("ADMIN_USER_ID", "1")

from bananabot.tools import gif_tools
from bananabot.tools.image_tools import start_collecting, take_pending


def make_gif(size=(200, 150), frames=4) -> bytes:
    images = [Image.new("RGB", size, (i * 60, 100, 200 - i * 40)) for i in range(frames)]
    out = io.BytesIO()
    images[0].save(out, format="GIF", save_all=True, append_images=images[1:], duration=80, loop=0)
    return out.getvalue()


TENOR_PAGE = """
<img src="https://media.tenor.com/abcAAAAM/cat-vibe.gif" alt="a cat vibing">
<img src="https://media.tenor.com/abcAAAAM/cat-vibe.gif" alt="duplicate">
<img src="https://evil.example.com/x.gif" alt="not tenor">
<img src="https://media.tenor.com/still.png" alt="not a gif">
<img data-src="https://media1.tenor.com/defAAAAM/dance.gif">
"""


def test_tenor_parser_keeps_only_tenor_gifs_once():
    parser = gif_tools._TenorResults()
    parser.feed(TENOR_PAGE)
    assert parser.results == [
        {
            "url": "https://media.tenor.com/abcAAAAC/cat-vibe.gif",
            "fallback_url": "https://media.tenor.com/abcAAAAM/cat-vibe.gif",
            "alt": "a cat vibing",
        },
        {
            "url": "https://media1.tenor.com/defAAAAC/dance.gif",
            "fallback_url": "https://media1.tenor.com/defAAAAM/dance.gif",
            "alt": "",
        },
    ]


def test_slugify():
    assert gif_tools.slugify("Chat qui danse à fond!") == "chat-qui-danse-a-fond"
    assert gif_tools.slugify("!!!") == "gif"


def test_caption_adds_banner_to_every_frame():
    out = gif_tools.caption_gif_bytes(make_gif(), "when the build passes on the first try", 450)
    gif = Image.open(io.BytesIO(out))
    assert gif.format == "GIF"
    assert gif.width == 200 and gif.height > 150
    frames = list(ImageSequence.Iterator(gif))
    assert len(frames) == 4
    # Banner is white at the top-left corner, the GIF itself isn't.
    first = frames[0].convert("RGB")
    assert first.getpixel((1, 1)) == (255, 255, 255)
    assert first.getpixel((1, first.height - 2)) != (255, 255, 255)


def test_wide_gif_is_scaled_down():
    out = gif_tools.caption_gif_bytes(make_gif(size=(900, 300), frames=2), "hi", 450)
    assert Image.open(io.BytesIO(out)).width == 450


def test_fit_to_limit_shrinks_or_gives_up():
    gif = make_gif(size=(900, 600))
    full = gif_tools.caption_gif_bytes(gif, "caption", gif_tools.GIF_WIDTHS[0])
    smaller = gif_tools._fit_to_limit(gif, "caption", len(full) - 1)
    assert smaller is not None and len(smaller) < len(full)
    assert gif_tools._fit_to_limit(gif, "caption", 10) is None


@pytest.mark.asyncio
async def test_caption_gif_attaches_result():
    start_collecting()
    results = [{"url": "https://media.tenor.com/aAAAAC/x.gif", "fallback_url": "https://media.tenor.com/aAAAAM/x.gif", "alt": "cat"}]
    with (
        patch.object(gif_tools, "search_tenor", AsyncMock(return_value=results)),
        patch.object(gif_tools, "download_image_bytes", AsyncMock(return_value=(make_gif(), "gif"))),
    ):
        res = await gif_tools.caption_gif("me when it compiles", "cat vibing")
    assert res == "[Captioned GIF attached to reply] GIF: cat"
    pending = take_pending()
    assert len(pending) == 1 and pending[0].filename == "caption.gif"


@pytest.mark.asyncio
async def test_caption_gif_reports_no_results():
    start_collecting()
    with patch.object(gif_tools, "search_tenor", AsyncMock(return_value=[])):
        res = await gif_tools.caption_gif("caption", "zzzz")
    assert "No GIFs found" in res
    assert take_pending() == []


@pytest.mark.asyncio
async def test_caption_gif_needs_both_arguments():
    assert "caption" in await gif_tools.caption_gif("", "cat")
    assert "search" in await gif_tools.caption_gif("hi", " ")
