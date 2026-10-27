"""
diagrams.py — a ```mermaid block, rendered to a picture.

Mermaid is a JavaScript library: diagrams are rendered locally via Playwright
using vendored mermaid.min.js, falling back to mermaid.ink if headless Chromium fails.

Nothing in here raises. A diagram that won't render — a syntax error the model
wrote, a server having a bad day — costs the reply its picture and nothing
else: the source is attached as `diagram-N.mmd` either way, so what the model
wrote always reaches the channel.
"""
from __future__ import annotations

import base64
import io
import json
import os
import re
import zlib

import httpx
from PIL import Image

from bananabot.browser import VENDOR_DIR, launch_browser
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

_NODE_SHAPE_PATTERN = re.compile(
    r'(\b[A-Za-z0-9_]+)\s*('
    r'\(\[(.*?)(?:\]\))|'
    r'\[\((.*?)(?:\)\])|'
    r'\(\(\((.*?)(?:\)\)\))|'
    r'\(\((.*?)(?:\)\))|'
    r'\{\{(.*?)(?:\}\})|'
    r'>(.*?)(?:\])|'
    r'\[(.*?)(?:\])|'
    r'\((.*?)(?:\))|'
    r'\{(.*?)(?:\})'
    r')(?=\s*(?:-->|---|==>|-\.->|--|==|;|\n|$))'
)


def sanitize_mermaid_source(source: str) -> str:
    """Auto-quote unquoted node labels containing parentheses, brackets, colons,
    or special characters to prevent Mermaid parse errors (400 Bad Request).
    """
    if not source:
        return source

    lines = source.splitlines()
    sanitized = []

    for line in lines:
        stripped = line.strip()
        if not stripped or stripped.startswith(('%%', 'classDef', 'class ', 'style ', 'linkStyle', 'click')):
            sanitized.append(line)
            continue

        def repl(m: re.Match) -> str:
            node_id = m.group(1)
            if node_id.lower() in ('subgraph', 'end', 'flowchart', 'graph', 'sequencediagram', 'classdiagram', 'statediagram'):
                return m.group(0)

            pairs = [
                ('([', '])', m.group(3)),
                ('[(', ')]', m.group(4)),
                ('(((', ')))', m.group(5)),
                ('((', '))', m.group(6)),
                ('{{', '}}', m.group(7)),
                ('>', ']', m.group(8)),
                ('[', ']', m.group(9)),
                ('(', ')', m.group(10)),
                ('{', '}', m.group(11)),
            ]
            for o, c, content in pairs:
                if content is not None:
                    content_str = content.strip()
                    if not content_str:
                        return m.group(0)
                    if (content_str.startswith('"') and content_str.endswith('"')) or (content_str.startswith("'") and content_str.endswith("'")):
                        return m.group(0)
                    if any(ch in content_str for ch in '()[]{}<>:\"#;'):
                        clean = content_str.replace('"', "'")
                        return f'{node_id}{o}"{clean}"{c}'
                    return m.group(0)
            return m.group(0)

        sanitized.append(_NODE_SHAPE_PATTERN.sub(repl, line))

    return '\n'.join(sanitized)


def compute_diagram_scale(source: str) -> int:
    """Determine scale factor (2x for standard/simple, 3x for complex diagrams)."""
    lines = [line.strip() for line in source.splitlines() if line.strip()]
    edge_count = sum(line.count("-->") + line.count("---") + line.count("==>") + line.count("-.->") for line in lines)
    node_count = sum(line.count("[") + line.count("(") + line.count("{") for line in lines)
    subgraph_count = sum(1 for line in lines if "subgraph" in line.lower())
    score = node_count + int(edge_count * 1.5) + subgraph_count * 3
    if score > 20 or len(lines) > 15:
        return 3
    return 2


def _post_process_diagram(data: bytes, source: str) -> bytes:
    """Scale diagram to 2x or 3x using Lanczos resampling and add Discord background padding."""
    try:
        img = Image.open(io.BytesIO(data))
        scale = compute_diagram_scale(source)
        # Small diagrams (e.g. <= 200px) benefit from 3x so they don't look like tiny icons
        if img.width < 200 and scale < 3:
            scale = 3

        new_width = max(int(img.width * scale), 1)
        new_height = max(int(img.height * scale), 1)
        scaled_img = img.resize((new_width, new_height), Image.Resampling.LANCZOS)

        padding = 24
        padded = Image.new(
            "RGB",
            (scaled_img.width + padding * 2, scaled_img.height + padding * 2),
            color="#313338",
        )
        mask = scaled_img if scaled_img.mode == "RGBA" else None
        padded.paste(scaled_img, (padding, padding), mask=mask)

        buf = io.BytesIO()
        padded.save(buf, format="PNG")
        result = buf.getvalue()
        if result.startswith(b"\x89PNG"):
            return result
    except Exception as exc:
        log.debug(f"Pillow diagram post-processing failed, using original bytes: {exc}")

    return data


async def _render_via_playwright(source: str) -> bytes | None:
    """Render diagram locally via Playwright Chromium and vendored mermaid.min.js.
    100% private, 0 network requests, native 2x scale, full color emojis.
    """
    vendor_js = VENDOR_DIR / "mermaid.min.js"
    if not vendor_js.exists():
        log.debug(f"Vendored mermaid.min.js not found at {vendor_js}")
        return None

    try:
        from playwright.async_api import async_playwright

        js_code = vendor_js.read_text(encoding="utf-8")
        html = (
            '<!DOCTYPE html><html><head><meta charset="utf-8">'
            '<style>body{margin:0;padding:24px;background-color:#313338;display:inline-block;}</style>'
            '</head><body><div id="container"></div></body></html>'
        )

        async with async_playwright() as p:
            browser = await launch_browser(p)
            try:
                page = await browser.new_page(device_scale_factor=2)
                await page.set_content(html)
                await page.add_script_tag(content=js_code)
                await page.evaluate(
                    """async (graph) => {
                        mermaid.initialize({
                            startOnLoad: false,
                            securityLevel: 'loose',
                            theme: "dark",
                            themeVariables: {
                                darkMode: true,
                                background: "#313338",
                                primaryColor: "#2b2d31",
                                primaryTextColor: "#dbdee1",
                                lineColor: "#949ba4"
                            }
                        });
                        const { svg } = await mermaid.render("mermaid-svg", graph);
                        const container = document.getElementById("container");
                        container.innerHTML = svg;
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
        log.warning(f"Local Playwright Mermaid rendering failed: {exc}")
        return None


async def _render_via_mermaid_ink(source: str) -> bytes | None:
    """Fallback remote rendering via mermaid.ink using zlib pako compression and raw base64."""
    mermaid_server = os.getenv("MERMAID_INK_SERVER", "https://mermaid.ink").rstrip("/")

    # 1. Primary remote attempt: pako-compressed Mermaid Live Editor JSON state
    try:
        state = {
            "code": source,
            "mermaid": {"theme": "dark"},
        }
        json_bytes = json.dumps(state).encode("utf-8")
        compressed = zlib.compress(json_bytes, level=9)
        encoded = base64.urlsafe_b64encode(compressed).decode("ascii")
        url = f"{mermaid_server}/img/pako:{encoded}?type=png&bgColor=313338"
        async with httpx.AsyncClient(timeout=TIMEOUT_SECONDS) as client:
            resp = await client.get(url)
            if resp.status_code == 200 and resp.content.startswith(b"\x89PNG"):
                return resp.content
            log.warning(f"mermaid.ink pako returned status {resp.status_code}: {resp.text[:120]}")
    except Exception as exc:
        log.warning(f"mermaid.ink pako fallback failed: {exc}")

    # 2. Secondary remote attempt: raw URL-safe base64 encoding
    try:
        raw_encoded = base64.urlsafe_b64encode(source.encode("utf-8")).decode("ascii")
        url = f"{mermaid_server}/img/{raw_encoded}?type=png&bgColor=313338"
        async with httpx.AsyncClient(timeout=TIMEOUT_SECONDS) as client:
            resp = await client.get(url)
            if resp.status_code == 200 and resp.content.startswith(b"\x89PNG"):
                return resp.content
            log.warning(f"mermaid.ink raw b64 returned status {resp.status_code}: {resp.text[:120]}")
    except Exception as exc:
        log.warning(f"mermaid.ink raw b64 fallback failed: {exc}")

    return None


async def render_mermaid(source: str) -> bytes | None:
    """A mermaid diagram as image bytes, or None if it wouldn't render.
    Prioritizes 100% private local Playwright rendering, falling back to mermaid.ink.
    """
    source = source.strip()
    if not source:
        return None

    source = sanitize_mermaid_source(source)

    if not source.lstrip().startswith("%%{init"):
        source = _DARK_DIRECTIVE + source

    # 1. Primary: Local Playwright Chromium (100% private, native 2x scale, full color emojis)
    data = await _render_via_playwright(source)
    if data:
        # Local Playwright already renders at native 2x scale with Discord dark background.
        # Returning directly preserves crisp vector text without blurry Lanczos resampling or double padding.
        return data

    # 2. Fallback: mermaid.ink with pako zlib compression (strictly if local fails)
    log.info("Local Playwright Mermaid render unavailable; trying mermaid.ink fallback.")
    data = await _render_via_mermaid_ink(source)

    if not data:
        log.info("Mermaid rendering returned no data from all providers.")
        return None

    if not data.startswith(b"\x89PNG") and not data.startswith(b"\xff\xd8\xff"):
        log.info(f"Mermaid answered a diagram with {len(data)} bytes that aren't an image.")
        return None

    # Post-process only the 1x remote fallback image
    return _post_process_diagram(data, source)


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
