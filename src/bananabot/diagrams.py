"""
diagrams.py — a ```mermaid block, rendered to a picture.

Mermaid is a JavaScript library, so nothing is drawn here: mermaid-py hands the
source to mermaid.ink and gives the image bytes back.

Nothing in here raises. A diagram that won't render — a syntax error the model
wrote, a server having a bad day — costs the reply its picture and nothing
else: the source is attached as `diagram-N.mmd` either way, so what the model
wrote always reaches the channel.
"""
from __future__ import annotations

import base64
import os

import httpx

from bananabot.log import get_logger

log = get_logger(__name__)

# Long enough for a cold render, short enough that a server which has stopped
# answering doesn't hold the reply open — and with it the channel's lock.
TIMEOUT_SECONDS = 20

# Discord dark mode styling: #313338 background, dark theme palette, light text and lines.
_DARK_DIRECTIVE = (
    "%%{init: {'theme': 'dark', 'themeVariables': {"
    "'darkMode': true, 'background': '#313338', "
    "'primaryColor': '#2b2d31', 'primaryTextColor': '#dbdee1', "
    "'lineColor': '#949ba4'}}}%%\n"
)


async def render_mermaid(source: str) -> bytes | None:
    """A mermaid diagram as image bytes, or None if it wouldn't render."""
    source = source.strip()
    if not source:
        return None

    if not source.lstrip().startswith("%%{init"):
        source = _DARK_DIRECTIVE + source

    encoded = base64.urlsafe_b64encode(source.encode("utf-8")).decode("ascii")
    server = os.getenv("MERMAID_INK_SERVER", "https://mermaid.ink")
    url = f"{server}/img/{encoded}?type=png&bgColor=313338"

    try:
        async with httpx.AsyncClient(timeout=TIMEOUT_SECONDS) as client:
            response = await client.get(url)
        response.raise_for_status()
        data = response.content
    except Exception as exc:
        # `except Exception` lets asyncio.CancelledError through — it is a
        # BaseException — so /ftg still stops a request waiting on a render.
        log.info(f"Mermaid wouldn't render a diagram: {str(exc).splitlines()[0]}")
        return None

    if not data.startswith(b"\x89PNG") and not data.startswith(b"\xff\xd8\xff"):
        log.info(f"Mermaid answered a diagram with {len(data)} bytes that aren't an image.")
        return None
    return data


def image_name(source_name: str, data: bytes) -> str:
    """A source's name plus its rendered bytes → the picture's name:
    `diagram-1.mmd` → `diagram-1.png`, `formula-1.tex` → `formula-1.png`.

    The extension comes from the bytes because mermaid.ink answers with a JPEG
    unless asked otherwise, and Discord decides whether to show an attachment
    inline partly by its name — a picture named for a format it isn't is a
    picture nobody sees.
    """
    extension = "png" if data.startswith(b"\x89PNG") else "jpg"
    stem = source_name.rsplit(".", 1)[0] if "." in source_name else source_name
    return f"{stem}.{extension}"
