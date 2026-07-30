"""
lms_launcher.py — LM Studio health check.

Pings LM Studio on a schedule to ensure it's reachable.
"""
from __future__ import annotations

import asyncio
import time
import discord
import lmstudio as lms

from bananabot.config import config
from bananabot.log import get_logger

log = get_logger(__name__)


async def is_lms_reachable() -> bool:
    """Check if the LM Studio API host is reachable using the SDK."""
    try:
        return await lms.AsyncClient.is_valid_api_host(config.inference_host)
    except Exception:
        return False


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

            # 2. LM Studio Health Check (only relevant when actually using LM Studio)
            if config.inference_engine == "lms":
                if not await is_lms_reachable():
                    log.warning("LM Studio is unreachable!")
                else:
                    # 3. Refresh capabilities if reachable
                    client = getattr(bot, "lms_client", None)
                    await refresh_model_capabilities(client)

        except asyncio.CancelledError:
            break
        except Exception as exc:
            log.error(f"Error in LM Studio health loop: {exc}")
