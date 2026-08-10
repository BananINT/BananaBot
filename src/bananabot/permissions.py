"""
permissions.py — Role checks.

Currently a single admin, set via ADMIN_USER_ID. The admin is the only user
allowed to load/unload models and to curate the knowledge base — everyone
else just uses whatever is loaded and whatever the bot has been told.
"""
from __future__ import annotations

import discord

from bananabot.config import config


def is_admin(user_id: int) -> bool:
    return user_id == config.admin_user_id


async def deny_non_admin(interaction: discord.Interaction) -> bool:
    """Reject a non-admin with an ephemeral notice. True if it was rejected.

    A plain guard rather than an `app_commands.check`: a failing check raises
    CheckFailure, and with no error handler registered the caller just sees
    Discord's generic "interaction failed" instead of being told why.
    """
    if is_admin(interaction.user.id):
        return False
    await interaction.response.send_message("🚫 Admin only.", ephemeral=True)
    return True
