"""
browser.py — Shared Playwright browser management for local rendering and web extraction.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from bananabot.config import config
from bananabot.log import get_logger

log = get_logger(__name__)

VENDOR_DIR = Path(__file__).parent / "vendor"


CHROMIUM_ARGS = [
    "--no-sandbox",
    "--disable-setuid-sandbox",
    "--disable-dev-shm-usage",
    "--disable-gpu",
]


async def launch_browser(p: Any) -> Any:
    """Launch headless Chromium, preferring the configured PLAYWRIGHT_BROWSERS_PATH
    or falling back to system-installed Chrome/Chromium binaries.
    """
    bp = config.playwright_browsers_path
    if os.path.exists(bp):
        os.environ["PLAYWRIGHT_BROWSERS_PATH"] = bp

    # 1. Try launching default Playwright chromium from PLAYWRIGHT_BROWSERS_PATH
    try:
        return await p.chromium.launch(headless=True, args=CHROMIUM_ARGS)
    except Exception as exc:
        log.warning(f"Default Playwright chromium launch failed: {exc}")
        if "Executable doesn't exist" in str(exc) or "playwright install" in str(exc):
            log.info("Playwright Chromium executable missing; attempting auto-install...")
            import asyncio
            import subprocess
            import sys

            proc = await asyncio.to_thread(
                subprocess.run,
                [sys.executable, "-m", "playwright", "install", "chromium"],
                capture_output=True,
                text=True,
            )
            if proc.returncode == 0:
                log.info("Successfully installed Playwright Chromium.")
                try:
                    return await p.chromium.launch(headless=True, args=CHROMIUM_ARGS)
                except Exception as launch_exc:
                    log.warning(f"Failed to launch newly installed Playwright Chromium: {launch_exc}")
            else:
                log.warning(f"Failed to auto-install Playwright Chromium: {proc.stderr}")

    # 2. Fallback to system chrome/chromium executables if present
    system_candidates = [
        "/usr/bin/google-chrome-stable",
        "/usr/bin/google-chrome",
        "/usr/bin/chromium",
        "/usr/bin/chromium-browser",
    ]
    for exe in system_candidates:
        if os.path.exists(exe):
            try:
                return await p.chromium.launch(executable_path=exe, headless=True, args=CHROMIUM_ARGS)
            except Exception as exc:
                log.debug(f"System chromium at {exe} launch failed: {exc}")

    raise RuntimeError("No suitable Chromium executable found for Playwright.")
