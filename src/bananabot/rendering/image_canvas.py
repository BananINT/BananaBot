from __future__ import annotations

import io
from typing import Any

from PIL import Image

from bananabot.workers.browser import launch_browser


async def screenshot_container(html: str, library_js: str, draw_js: str, source: str) -> bytes | None:
    """Load `html` in headless Chromium, have `draw_js(source)` fill its
    `#container` using `library_js`, and return a PNG of that element at 2x.
    Raises on failure; None when the page has no `#container`."""
    from playwright.async_api import async_playwright

    async with async_playwright() as p:
        browser = await launch_browser(p)
        try:
            page = await browser.new_page(device_scale_factor=2)
            await page.set_content(html)
            await page.add_script_tag(content=library_js)
            await page.evaluate(draw_js, source)
            elem = await page.query_selector("#container")
            if elem is None:
                return None
            return await elem.screenshot(type="png")
        finally:
            await browser.close()


def padded_png(img: Any) -> bytes:
    """A Pillow image on a margin of Discord's dark background, as PNG."""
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
    return buf.getvalue()
