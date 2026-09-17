"""
latex.py — a $$…$$ block, rendered to a picture.

Discord has no math rendering of its own: `$$E = mc^2$$` reaches a channel as
literal dollar signs. So the formula is drawn elsewhere and attached — the
same bargain diagrams.py makes with mermaid.ink, here with CodeCogs.

Black on white rather than white on transparent: a picture can't know which
theme is reading it, and a transparent formula is invisible to half of them.

Nothing in here raises. A formula that won't draw — a syntax error the model
wrote, a server having a bad day — costs the reply its picture and nothing
else: the source is attached as `formula-N.tex` either way, so what the model
wrote always reaches the channel.
"""
from __future__ import annotations

from urllib.parse import quote

import httpx

from bananabot.log import get_logger

log = get_logger(__name__)

# Long enough for a cold render, short enough that a server which has stopped
# answering doesn't hold the reply open — and with it the channel's lock.
TIMEOUT_SECONDS = 20

# \dpi is what makes the result legible beside Discord's own text instead of a
# postage stamp; \bg and \fg use Discord dark mode colors (#313338 bg, white fg).
_PREAMBLE = r"\dpi{300}\bg{313338}\fg{white}\large "
_ENDPOINT = "https://latex.codecogs.com/png.image?"


async def render_latex(source: str) -> bytes | None:
    """A LaTeX formula as image bytes, or None if it wouldn't render."""
    source = source.strip()
    if not source:
        return None

    try:
        async with httpx.AsyncClient(timeout=TIMEOUT_SECONDS) as client:
            response = await client.get(_ENDPOINT + quote(_PREAMBLE + source))
        response.raise_for_status()
        data = response.content
    except Exception as exc:
        # `except Exception` lets asyncio.CancelledError through — it is a
        # BaseException — so /ftg still stops a request waiting on a render.
        log.info(f"CodeCogs wouldn't render a formula: {str(exc).splitlines()[0]}")
        return None

    if not data.startswith(b"\x89PNG"):
        # A formula CodeCogs can't parse comes back as 200 OK carrying an
        # apology, not as an error status, so the bytes are what has to be
        # checked. Sending them would attach a picture of an error message.
        log.info(f"CodeCogs answered a formula with {len(data)} bytes that aren't a PNG.")
        return None
    return data
