"""
lms_launcher.py — LM Studio auto-start and health check.

Finds and starts LM Studio on Windows if not already running,
and pings it on a schedule to ensure health.
"""
from __future__ import annotations

import asyncio
import os
import subprocess
import sys
import time
import discord
import lmstudio as lms

from bananabot.config import config
from bananabot.log import get_logger

log = get_logger(__name__)


async def is_lms_reachable() -> bool:
    """Check if the LM Studio API host is reachable using the SDK."""
    try:
        return await lms.AsyncClient.is_valid_api_host(config.lms_host)
    except Exception:
        return False


def discover_lms_executable() -> str | None:
    """Try to find the LM Studio executable on the system."""
    # 1. Check config / env
    if config.lms_executable and os.path.exists(config.lms_executable):
        return config.lms_executable

    # 2. Check standard Windows Local AppData path
    local_appdata = os.environ.get("LOCALAPPDATA")
    if local_appdata:
        path = os.path.join(local_appdata, "Programs", "LM Studio", "LM Studio.exe")
        if os.path.exists(path):
            return path

    # 3. Check PATH
    path_dirs = os.environ.get("PATH", "").split(os.pathsep)
    for directory in path_dirs:
        for name in ["LM Studio.exe", "lmstudio.exe", "lms.exe"]:
            full_path = os.path.join(directory, name)
            if os.path.exists(full_path):
                return full_path

    return None


async def start_lms_if_needed() -> None:
    """Start LM Studio if it's not already running."""
    if await is_lms_reachable():
        log.info("LM Studio is already running and reachable.")
        return

    exe_path = discover_lms_executable()
    if not exe_path:
        log.error("LM Studio is not running, and could not auto-discover the executable.")
        log.error("Please start LM Studio manually, or set LMS_EXECUTABLE in your .env file.")
        sys.exit(1)

    log.info(f"Starting LM Studio from: {exe_path}")
    try:
        # Launch LM Studio in a separate process
        subprocess.Popen(
            [exe_path],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            close_fds=True
        )
    except Exception as exc:
        log.error(f"Failed to launch LM Studio: {exc}")
        sys.exit(1)

    # Poll until reachable (up to 30 seconds)
    log.info("Waiting for LM Studio to start (up to 30s)...")
    start_time = time.monotonic()
    while time.monotonic() - start_time < 30:
        if await is_lms_reachable():
            log.info("LM Studio started successfully and is now reachable.")
            return
        await asyncio.sleep(1.0)

    log.error("LM Studio took too long to start (timeout 30s).")
    sys.exit(1)


async def health_loop(bot: discord.Client) -> None:
    """Periodically checks if LM Studio is still reachable, attempting to restart it if not."""
    while True:
        await asyncio.sleep(60.0)
        try:
            if not await is_lms_reachable():
                log.warning("LM Studio is unreachable! Attempting to restart...")
                await start_lms_if_needed()
        except asyncio.CancelledError:
            break
        except Exception as exc:
            log.error(f"Error in LM Studio health loop: {exc}")
