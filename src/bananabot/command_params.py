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
from bananabot.lms import LmsMessage, count_tokens_for_messages

log = get_logger(__name__)

# ── Shared parameter descriptions ─────────────────────────────────────────────
# Used as: @app_commands.describe(**{k: v for k, v in SHARED_DESCRIBES.items() if k in my_params})

SHARED_DESCRIBES: dict[str, str] = {
    "show_tokens": "Show estimated token count before generating? (default: false)",
    "system_prompt": "Override the system prompt for this request only",
    "private": "Hide the response from others?",
}


# ── Pre-flight helper ─────────────────────────────────────────────────────────

async def pre_flight(
    interaction: discord.Interaction,
    *,
    show_tokens: bool,
    model_id: str,
    messages: list[LmsMessage],
    system_prompt: str,
) -> None:
    """
    Run shared pre-generation steps.

    Currently handles:
      - show_tokens: count tokens and send an ephemeral followup before generation.

    To add more shared pre-generation behaviour, add it here.
    """
    if show_tokens:
        count = await count_tokens_for_messages(model_id, messages, system_prompt)
        if count is not None:
            await interaction.followup.send(
                f"📊 **~{count:,} tokens** in context  ·  model: `{model_id}`",
                ephemeral=True,
            )
        else:
            log.debug("Token count unavailable for model %s", model_id)
