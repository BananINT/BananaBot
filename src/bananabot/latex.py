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

from bananabot.browser import VENDOR_DIR, launch_browser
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


async def _render_via_playwright(source: str) -> bytes | None:
    """Render LaTeX formula locally via Playwright Chromium and vendored KaTeX.
    100% private: zero network requests, crisp 2x vector scaling, native dark theme.
    """
    katex_js_file = VENDOR_DIR / "katex" / "katex.min.js"
    katex_css_file = VENDOR_DIR / "katex" / "katex.min.css"
    if not katex_js_file.exists() or not katex_css_file.exists():
        log.debug("Vendored KaTeX assets not found.")
        return None

    try:
        from playwright.async_api import async_playwright

        js_code = katex_js_file.read_text(encoding="utf-8")
        css_code = katex_css_file.read_text(encoding="utf-8")
        html = (
            '<!DOCTYPE html><html><head><meta charset="utf-8">'
            f'<style>{css_code} body{{margin:0;padding:24px;background-color:#313338;color:#dbdee1;display:inline-block;font-size:24px;}}</style>'
            '</head><body><div id="container"></div></body></html>'
        )

        async with async_playwright() as p:
            browser = await launch_browser(p)
            try:
                page = await browser.new_page(device_scale_factor=2)
                await page.set_content(html)
                await page.add_script_tag(content=js_code)
                await page.evaluate(
                    """(formula) => {
                        const container = document.getElementById("container");
                        katex.render(formula, container, { displayMode: true, throwOnError: false });
                        return true;
                    }""",
                    source,
                )
                elem = await page.query_selector("#container")
                if elem is None:
                    return None
                png_bytes = await elem.screenshot(type="png")
                return png_bytes
            finally:
                await browser.close()
    except Exception as exc:
        log.debug(f"Local Playwright KaTeX rendering failed: {exc}")
        return None


async def _render_via_codecogs(source: str) -> bytes | None:
    """Fallback remote rendering via CodeCogs."""
    dpi, font_size = compute_latex_params(source)
    preamble = rf"\dpi{{{dpi}}}\bg{{313338}}\fg{{white}}{font_size} "
    try:
        async with httpx.AsyncClient(timeout=TIMEOUT_SECONDS) as client:
            response = await client.get(_ENDPOINT + quote(preamble + source))
        response.raise_for_status()
        data = response.content
        if data.startswith(b"\x89PNG"):
            return data
        log.info(f"CodeCogs answered a formula with {len(data)} bytes that aren't a PNG.")
    except Exception as exc:
        first_line = str(exc).splitlines()[0] if str(exc).splitlines() else (type(exc).__name__ or "unknown error")
        log.info(f"CodeCogs wouldn't render a formula: {first_line}")
    return None


async def render_latex(source: str) -> bytes | None:
    """A LaTeX formula as image bytes, or None if it wouldn't render.
    Prioritizes 100% private local Playwright KaTeX rendering, falling back to CodeCogs.
    """
    source = source.strip()
    if not source:
        return None

    # 1. Primary: Local Playwright KaTeX (100% private, 0 network requests)
    data = await _render_via_playwright(source)

    # 2. Fallback: CodeCogs (strictly if local fails)
    if not data:
        log.info("Local Playwright KaTeX render unavailable; trying CodeCogs fallback.")
        data = await _render_via_codecogs(source)

    if not data:
        return None

    return _post_process_latex(data)
