"""
permissions.py — Role checks.

There is one admin, who signs in to the web admin page and links their chat
identities to it (admin/account.py). A linked identity is the admin in chat:
they may use the admin commands, answer approvals and ignore lockdown. Everyone
else just uses whatever is loaded and whatever the bot has been told.
"""
from __future__ import annotations

import discord

from bananabot.admin import account
from bananabot.platform.model import ensure_id


def is_admin(user_id: int | str) -> bool:
    """Whether this chat identity is the admin's: a namespaced id, or a bare
    Discord id (int; `ensure_id` documents that default)."""
    return account.is_linked(ensure_id(user_id))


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
