"""
browser.py — the Chromium every render and JS-heavy fetch uses.

Chromium runs in the browser worker (docker/browser, see services.py), a
Playwright server; this connects to it. The bot keeps only Playwright's
client, which must stay on the same version as the server: the Dockerfile
pins the one uv.lock resolves.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from bananabot.log import get_logger
from bananabot.workers.services import CONNECT_TIMEOUT_SECONDS, get_service_url

log = get_logger(__name__)

VENDOR_DIR = Path(__file__).parent.parent / "vendor"


CHROMIUM_ARGS = [
    "--no-sandbox",
    "--disable-setuid-sandbox",
    "--disable-dev-shm-usage",
    "--disable-gpu",
]

# How the server launches the browser it hands this connection.
_LAUNCH_OPTIONS = json.dumps({"headless": True, "args": CHROMIUM_ARGS})


async def launch_browser(p: Any) -> Any:
    """A headless Chromium on the browser worker; closing it ends it there too."""
    endpoint = get_service_url("browser")
    try:
        return await p.chromium.connect(
            endpoint,
            timeout=CONNECT_TIMEOUT_SECONDS * 1000,
            headers={"x-playwright-launch-options": _LAUNCH_OPTIONS},
        )
    except Exception as exc:
        raise RuntimeError(f"Browser worker unavailable at {endpoint}: {exc}") from exc
