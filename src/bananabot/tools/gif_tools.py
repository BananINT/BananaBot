"""
tools/gif_tools.py — caption a reaction GIF from Tenor with a white banner.

The classic "caption GIF" meme (esmBot's caption command): a white banner with
black text stacked on top of an animated reaction. Tenor's search page is
read directly, so no API key is needed; only GIFs it links on its own media
hosts are ever downloaded.
"""
from __future__ import annotations

import asyncio
from html.parser import HTMLParser
import io
import random
import re
from typing import Any
import unicodedata
from urllib.parse import urlparse

import httpx

from bananabot.log import get_logger
from bananabot.platform.capabilities import sends_files
from bananabot.tools.image_tools import destination_upload_limit, hold_image
from bananabot.tools.meme_tools import (
    FETCH_TIMEOUT_SECONDS,
    MEME_FONT_PATH,
    USER_AGENT,
    download_image_bytes,
)

log = get_logger(__name__)

TENOR_SEARCH_URL = "https://tenor.com/search/{slug}-gifs"
# Added to every search, one at random: plain searches return the same
# stock reactions every time, and these tilt results toward meme material.
BRAND_WORDS = ["goofy", "cringe", "ai"]
# Results to pick from at random, so the same search doesn't always give the
# same GIF.
PICK_FROM = 5
# Output widths, tried in order until the GIF fits the channel's upload limit.
GIF_WIDTHS = (450, 360, 280, 220)


def slugify(text: str) -> str:
    """A search phrase as a Tenor search URL slug."""
    ascii_text = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode("ascii")
    return re.sub(r"[^a-zA-Z0-9]+", "-", ascii_text).strip("-").lower() or "gif"


def _is_tenor_media(url: str) -> bool:
    host = urlparse(url).hostname or ""
    return url.startswith("https://") and (host == "tenor.com" or host.endswith(".tenor.com"))


class _TenorResults(HTMLParser):
    """The GIF thumbnails on a Tenor search page, in page order."""

    def __init__(self) -> None:
        super().__init__()
        self.results: list[dict[str, str]] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag != "img":
            return
        a = dict(attrs)
        src = a.get("src") or a.get("data-src") or ""
        if not (src.endswith(".gif") and "media" in src and _is_tenor_media(src)):
            return
        # AAAAM is Tenor's small preview rendition; AAAAC the full GIF.
        full = src.replace("AAAAM", "AAAAC")
        if any(r["url"] == full for r in self.results):
            return
        self.results.append({"url": full, "fallback_url": src, "alt": (a.get("alt") or "").strip()})


async def search_tenor(client: httpx.AsyncClient, query: str) -> list[dict[str, str]]:
    """GIFs on Tenor's search page for `query` plus one of BRAND_WORDS."""
    url = TENOR_SEARCH_URL.format(slug=slugify(f"{query} {random.choice(BRAND_WORDS)}"))
    resp = await client.get(url, headers={"Accept-Language": "en-US,en;q=0.9"})
    resp.raise_for_status()
    parser = _TenorResults()
    parser.feed(resp.text)
    return parser.results


def _wrap(text: str, font: Any, max_width: int, draw: Any) -> list[str]:
    """`text` broken into lines no wider than `max_width`, keeping its own
    line breaks."""
    lines: list[str] = []
    for paragraph in text.split("\n"):
        current: list[str] = []
        for word in paragraph.split():
            trial = " ".join(current + [word])
            if draw.textlength(trial, font=font) <= max_width or not current:
                current.append(word)
            else:
                lines.append(" ".join(current))
                current = [word]
        lines.append(" ".join(current))
    return lines


def _banner(width: int, caption: str) -> Any:
    """The white caption banner for a GIF `width` pixels wide."""
    from PIL import Image, ImageDraw, ImageFont

    pad_x = max(12, int(width * 0.05))
    pad_y = max(10, int(width * 0.04))
    max_text_width = width - 2 * pad_x
    measure = ImageDraw.Draw(Image.new("RGB", (1, 1)))

    size = max(15, int(width * 0.075))
    font = ImageFont.truetype(str(MEME_FONT_PATH), size)
    lines = _wrap(caption, font, max_text_width, measure)
    while len(lines) > 4 and size > 12:
        size -= 2
        font = ImageFont.truetype(str(MEME_FONT_PATH), size)
        lines = _wrap(caption, font, max_text_width, measure)

    ascent, descent = font.getmetrics()
    line_height = ascent + descent
    spacing = max(3, int(size * 0.15))
    text_height = len(lines) * line_height + (len(lines) - 1) * spacing
    banner = Image.new("RGB", (width, text_height + 2 * pad_y), "white")
    draw = ImageDraw.Draw(banner)
    y = pad_y
    for line in lines:
        x = (width - draw.textlength(line, font=font)) / 2
        draw.text((x, y), line, fill="black", font=font)
        y += line_height + spacing
    return banner


def caption_gif_bytes(gif_bytes: bytes, caption: str, max_width: int) -> bytes:
    """`gif_bytes` with the caption banner on top of every frame, scaled down
    to `max_width` if wider."""
    from PIL import Image, ImageSequence

    source = Image.open(io.BytesIO(gif_bytes))
    w, h = source.size
    if w > max_width:
        w, h = max_width, max(1, round(h * max_width / w))
    banner = _banner(w, caption)

    frames = []
    durations = []
    for frame in ImageSequence.Iterator(source):
        # Browsers play 0-10ms frames at 100ms; matching that keeps the
        # speed the same as on Tenor.
        duration = frame.info.get("duration") or 100
        durations.append(min(100 if duration <= 10 else duration, 65535))
        rgba = frame.convert("RGBA")
        if rgba.size != (w, h):
            rgba = rgba.resize((w, h), Image.Resampling.BILINEAR)
        canvas = Image.new("RGBA", (w, h + banner.height), (255, 255, 255, 255))
        canvas.paste(banner, (0, 0))
        canvas.paste(rgba, (0, banner.height), rgba)
        frames.append(canvas.convert("RGB").quantize(colors=256, method=Image.Quantize.MEDIANCUT))
    if not frames:
        raise ValueError("the GIF has no frames")

    out = io.BytesIO()
    frames[0].save(
        out,
        format="GIF",
        save_all=True,
        append_images=frames[1:],
        duration=durations,
        loop=0,
        optimize=True,
        disposal=2,
    )
    return out.getvalue()


def _fit_to_limit(gif_bytes: bytes, caption: str, limit: int) -> bytes | None:
    for width in GIF_WIDTHS:
        data = caption_gif_bytes(gif_bytes, caption, width)
        if len(data) <= limit:
            return data
    return None


@sends_files
async def caption_gif(caption: str, search: str) -> str:
    """
    Find a reaction GIF on Tenor, put a caption on a white banner above it
    (the classic captioned-GIF meme) and attach it to your reply.

    Use it for reaction jokes: the caption sets up the situation and the GIF
    is the reaction ("when the build passes on the first try" over someone
    celebrating). For jokes about who's who in a labelled picture, use
    create_meme instead. Make the actual tool call; never write it in your reply.

    Args:
        caption: The banner text above the GIF, often "when ..." or "me when ...". 3 to 20 words, in the chat's language, about the real people and moments in the conversation.
        search: A short English description of the reaction GIF to find (e.g. "cat vibing", "confused math lady", "slow clap"). Describe the reaction, not the caption.
    """
    caption = str(caption).strip()
    search = str(search).strip()
    if not caption:
        return "Error: Give the caption to put above the GIF."
    if not search:
        return "Error: Give a short English search for the reaction GIF (e.g. 'slow clap')."

    limit = destination_upload_limit()
    try:
        async with httpx.AsyncClient(
            headers={"User-Agent": USER_AGENT}, timeout=FETCH_TIMEOUT_SECONDS, follow_redirects=True
        ) as client:
            results = await search_tenor(client, search)
            if not results:
                return f"Error: No GIFs found on Tenor for '{search}'. Try a different, simpler search."
            top = results[:PICK_FROM]
            random.shuffle(top)
            for result in top + results[PICK_FROM:]:
                for url in (result["url"], result["fallback_url"]):
                    downloaded = await download_image_bytes(client, url)
                    if downloaded is None:
                        continue
                    data, ext = downloaded
                    if ext != "gif":
                        continue
                    try:
                        captioned = await asyncio.to_thread(_fit_to_limit, data, caption, limit)
                    except Exception as exc:
                        log.warning(f"Couldn't caption GIF {url}: {exc}")
                        break
                    if captioned is None:
                        break
                    hold_image("caption.gif", captioned, f"Captioned GIF: {caption}")
                    log.info(f"Captioned GIF for '{search}' ({len(captioned) // 1024}KB)")
                    alt = f" GIF: {result['alt']}" if result["alt"] else ""
                    return f"[Captioned GIF attached to reply]{alt}"
            return f"Error: Couldn't get a usable GIF for '{search}'. Try a different search."
    except httpx.HTTPError as exc:
        log.warning(f"Tenor search failed: {exc}")
        return f"Error: Tenor search failed ({exc}). Try again or use create_meme instead."
