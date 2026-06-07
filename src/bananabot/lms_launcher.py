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

    # 2. Linux specific paths
    if sys.platform == "linux":
        # Check ~/.lmstudio/bin/lms
        home_lms = os.path.expanduser("~/.lmstudio/bin/lms")
        if os.path.exists(home_lms):
            return home_lms

        # Check standard AppImage locations
        apps_dir = os.path.expanduser("~/Applications")
        if os.path.exists(apps_dir):
            try:
                for file in os.listdir(apps_dir):
                    if file.startswith("LM_Studio") and file.endswith(".AppImage"):
                        return os.path.join(apps_dir, file)
            except OSError:
                pass

    # 3. Windows standard path
    local_appdata = os.environ.get("LOCALAPPDATA")
    if local_appdata:
        path = os.path.join(local_appdata, "Programs", "LM Studio", "LM Studio.exe")
        if os.path.exists(path):
            return path

    # 4. Check PATH
    path_dirs = os.environ.get("PATH", "").split(os.pathsep)
    # Search for CLI then GUI names
    for name in ["lms", "lms.exe", "LM Studio.exe", "lmstudio.exe", "lmstudio"]:
        for directory in path_dirs:
            full_path = os.path.join(directory, name)
            if os.path.exists(full_path) and os.access(full_path, os.X_OK):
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

    # Check if it's the CLI tool
    is_cli = os.path.basename(exe_path).lower() in ["lms", "lms.exe"]

    cmd = [exe_path]
    if is_cli:
        cmd.extend(["server", "start"])
        try:
            from urllib.parse import urlparse
            host_str = config.lms_host
            if "://" not in host_str:
                host_str = f"http://{host_str}"
            parsed = urlparse(host_str)
            if parsed.port:
                cmd.extend(["--port", str(parsed.port)])
        except Exception:
            pass

    log.info(f"Starting LM Studio via: {' '.join(cmd)}")
    try:
        # Launch LM Studio in a separate process
        kwargs = {
            "stdout": subprocess.DEVNULL,
            "stderr": subprocess.DEVNULL,
            "close_fds": True,
        }
        # Use start_new_session on Unix-like systems to decouple the process
        if sys.platform != "win32":
            kwargs["start_new_session"] = True

        subprocess.Popen(cmd, **kwargs)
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
    """
    Periodically checks if LM Studio is reachable, and cleans up stale ActiveOps.
    """
    from bananabot.lms import active_ops, refresh_model_capabilities
    
    while True:
        await asyncio.sleep(60.0)
        try:
            # 1. Clean up stale ActiveOps (older than RESPONSE_TIMEOUT_MINUTES + buffer)
            now = time.time()
            timeout_threshold = config.response_timeout_seconds + 300.0  # 5 min buffer
            stale_channels = [
                cid for cid, op in active_ops.items()
                if (now - op.start_time) > timeout_threshold
            ]
            for cid in stale_channels:
                log.warning(f"Cleaning up stale ActiveOp in channel {cid}")
                active_ops.pop(cid, None)

            # 2. LM Studio Health Check
            if not await is_lms_reachable():
                log.warning("LM Studio is unreachable! Attempting to restart...")
                await start_lms_if_needed()
            else:
                # 3. Refresh capabilities if reachable
                client = getattr(bot, "lms_client", None)
                await refresh_model_capabilities(client)

        except asyncio.CancelledError:
            break
        except Exception as exc:
            log.error(f"Error in LM Studio health loop: {exc}")
