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
            # 1. Clean up stale ActiveOps. There's no cap on how long a
            # healthy generation may run (only on how long it may stay
            # silent), so this is purely a backstop for entries whose task
            # died without unregistering — hence an hour, well past anything
            # a real generation should take. Dropping a live op early would
            # make /ftg claim there's nothing running.
            now = time.time()
            timeout_threshold = 3600.0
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
