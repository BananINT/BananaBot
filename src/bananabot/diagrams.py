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

import asyncio

from mermaid import Mermaid

from bananabot.log import get_logger

log = get_logger(__name__)

# Long enough for a cold render, short enough that a server which has stopped
# answering doesn't hold the reply open — and with it the channel's lock.
TIMEOUT_SECONDS = 20


async def render_mermaid(source: str) -> bytes | None:
    """A mermaid diagram as image bytes, or None if it wouldn't render."""
    if not source.strip():
        return None

    try:
        return await asyncio.wait_for(
            asyncio.to_thread(lambda: Mermaid(source).img_response.content),
            timeout=TIMEOUT_SECONDS,
        )
    except Exception as exc:
        # `except Exception` lets asyncio.CancelledError through — it is a
        # BaseException — so /ftg still stops a request waiting on a render.
        log.info(f"Mermaid wouldn't render a diagram: {str(exc).splitlines()[0]}")
        return None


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
