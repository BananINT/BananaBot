"""
command_params.py — Unified shared parameter definitions for all AI commands.

HOW TO ADD A NEW SHARED PARAM:
  1. Add its description to SHARED_DESCRIBES.
  2. Add it to the function signature of `pre_flight()` and handle it there.
  3. In each cog command: add the param, add its key to @app_commands.describe(**SHARED_DESCRIBES).

This keeps the surface area of "touch these N files" minimal and explicit.
"""
from __future__ import annotations

import discord

from bananabot.log import get_logger
from bananabot.generation import ChatMessage

log = get_logger(__name__)

# ── Shared parameter descriptions ─────────────────────────────────────────────
# Used as: @app_commands.describe(**{k: v for k, v in SHARED_DESCRIBES.items() if k in my_params})

SHARED_DESCRIBES: dict[str, str] = {
    "system_prompt": "Override the system prompt for this request only",
    "private": "Hide the response from others?",
}


# ── Pre-flight helper ─────────────────────────────────────────────────────────

async def pre_flight(
    interaction: discord.Interaction,
    *,
    model_id: str,
    messages: list[ChatMessage],
    system_prompt: str,
) -> None:
    """
    Run shared pre-generation steps.

    To add more shared pre-generation behaviour, add it here.
    """
    pass
