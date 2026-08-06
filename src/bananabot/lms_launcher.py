"""
lms_launcher.py — Inference-engine health check.

Periodically checks the active engine is reachable and cleans up stale
in-flight requests. Works the same regardless of which engine is configured —
reachability itself is defined by the engine (see engines.py).
"""
from __future__ import annotations

import asyncio
import time
import discord

from bananabot.config import config
from bananabot.engines import engine
from bananabot.log import get_logger

log = get_logger(__name__)


async def health_loop(bot: discord.Client) -> None:
    """
    Periodically checks if the inference engine is reachable, and cleans up stale ActiveOps.
    """
    from bananabot.generation import active_ops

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

            # 2. Engine reachability check
            if not await engine.is_reachable(bot.client):
                log.warning(f"Inference engine unreachable: {engine.describe()}")
            else:
                # 3. Refresh capabilities if reachable
                await engine.refresh_model_capabilities(bot.client)

        except asyncio.CancelledError:
            break
        except Exception as exc:
            log.error(f"Error in inference engine health loop: {exc}")
