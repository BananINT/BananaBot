from __future__ import annotations

import discord

from bananabot.access.rate_limiter import check_rate_limit, rate_limit_message


async def rate_limit_refusal(user_id: int) -> str | None:
    """What to tell a user who is over their rate limit; None when allowed."""
    allowed, retry_after = await check_rate_limit(user_id)
    return None if allowed else rate_limit_message(retry_after)


async def deny_rate_limited(interaction: discord.Interaction) -> bool:
    """Answer a rate-limited slash command; True when it was refused."""
    refusal = await rate_limit_refusal(interaction.user.id)
    if refusal is None:
        return False
    await interaction.response.send_message(refusal, ephemeral=True)
    return True
