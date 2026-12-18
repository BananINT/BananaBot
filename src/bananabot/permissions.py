"""
permissions.py — Role checks.

Currently a single admin, set via ADMIN_USER_ID. The admin is the only user
allowed to load/unload models and to curate the knowledge base — everyone
else just uses whatever is loaded and whatever the bot has been told.
"""
from __future__ import annotations

import discord

from bananabot.config import config


def is_admin(user_id: int | str) -> bool:
    """Whether this user is the configured admin.

    Accepts a bare Discord id (int) or a namespaced id. The admin id is a
    Discord id, so only `discord:<n>` can match; another platform's user is
    never the admin until that platform has an admin setting of its own.
    """
    if isinstance(user_id, str):
        platform, sep, native = user_id.partition(":")
        if not sep or platform != "discord" or not native.isdigit():
            return False
        user_id = int(native)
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
