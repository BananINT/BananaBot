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

import io
from urllib.parse import quote

import httpx
from PIL import Image

from bananabot.log import get_logger

log = get_logger(__name__)

# Long enough for a cold render, short enough that a server which has stopped
# answering doesn't hold the reply open — and with it the channel's lock.
TIMEOUT_SECONDS = 20

# Discord dark mode colors (#313338 bg, white fg).
_PREAMBLE = r"\dpi{300}\bg{313338}\fg{white}\large "
_ENDPOINT = "https://latex.codecogs.com/png.image?"


def compute_latex_params(source: str) -> tuple[int, str]:
    """Calculate DPI and font size based on formula complexity."""
    length = len(source.strip())
    is_multiline = any(k in source for k in ["matrix", "align", "cases", "array", r"\\"])
    if is_multiline or length > 80:
        # Complex or multiline equations: 600 DPI for extreme zoom sharpness
        return (600, r"\normalsize")
    elif length > 35:
        # Medium equations: 450 DPI
        return (450, r"\Large")
    else:
        # Short equations (e.g. E = mc^2): 300 DPI with \huge so they are immediately readable
        return (300, r"\huge")


def _post_process_latex(data: bytes) -> bytes:
    """Add comfortable Discord background padding around formula."""
    try:
        img = Image.open(io.BytesIO(data))
        padding = 24
        padded = Image.new(
            "RGB",
            (img.width + padding * 2, img.height + padding * 2),
            color="#313338",
        )
        mask = img if img.mode == "RGBA" else None
        padded.paste(img, (padding, padding), mask=mask)

        buf = io.BytesIO()
        padded.save(buf, format="PNG")
        result = buf.getvalue()
        if result.startswith(b"\x89PNG"):
            return result
    except Exception as exc:
        log.debug(f"Pillow latex padding failed, using original bytes: {exc}")

    return data


async def render_latex(source: str) -> bytes | None:
    """A LaTeX formula as image bytes, or None if it wouldn't render."""
    source = source.strip()
    if not source:
        return None

    dpi, font_size = compute_latex_params(source)
    preamble = rf"\dpi{{{dpi}}}\bg{{313338}}\fg{{white}}{font_size} "

    try:
        async with httpx.AsyncClient(timeout=TIMEOUT_SECONDS) as client:
            response = await client.get(_ENDPOINT + quote(preamble + source))
        response.raise_for_status()
        data = response.content
    except Exception as exc:
        # `except Exception` lets asyncio.CancelledError through — it is a
        # BaseException — so /ftg still stops a request waiting on a render.
        first_line = str(exc).splitlines()[0] if str(exc).splitlines() else (type(exc).__name__ or "unknown error")
        log.info(f"CodeCogs wouldn't render a formula: {first_line}")
        return None

    if not data.startswith(b"\x89PNG"):
        # A formula CodeCogs can't parse comes back as 200 OK carrying an
        # apology, not as an error status, so the bytes are what has to be
        # checked. Sending them would attach a picture of an error message.
        log.info(f"CodeCogs answered a formula with {len(data)} bytes that aren't a PNG.")
        return None

    return _post_process_latex(data)
