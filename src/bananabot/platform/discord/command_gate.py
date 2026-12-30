"""
command_gate.py — the checks a slash command makes before doing any work.

Commands that ask the model something get these from `run_managed_request` and
their own rate check. The ones that don't (text to speech, playing a track)
have to ask here, or lockdown would not stop them.
"""
from __future__ import annotations

import discord

from bananabot.settings.flags import is_locked
from bananabot.access.account import is_admin
from bananabot.access.rate_limiter import check_rate_limit, rate_limit_message


async def refused(interaction: discord.Interaction) -> bool:
    """Whether this command must not run; the caller has then been told why.
    Call it before responding to or deferring `interaction`."""
    if is_locked() and not is_admin(interaction.user.id):
        reason = "🔒 The bot is locked down by an admin. Try again later."
    else:
        allowed, retry_after = await check_rate_limit(interaction.user.id)
        if allowed:
            return False
        reason = rate_limit_message(retry_after)
    await interaction.response.send_message(reason, ephemeral=True)
    return True
