"""
cogs/ftg.py — /ftg (Forget This Garbage): cancel the ongoing operation.
"""
from __future__ import annotations

import discord
from discord import app_commands
from discord.ext import commands

from bananabot.generation import active_op_for


class FtgCog(commands.Cog):
    def __init__(self, bot: commands.Bot) -> None:
        self.bot = bot

    @app_commands.command(name="ftg", description="Forget This Garbage — cancel the ongoing operation in this channel")
    @app_commands.allowed_installs(guilds=True, users=True)
    @app_commands.allowed_contexts(guilds=True, dms=True, private_channels=True)
    async def ftg(self, interaction: discord.Interaction) -> None:
        channel_id = interaction.channel_id
        op = active_op_for(channel_id)

        if not op:
            await interaction.response.send_message(
                "⚠️ There is no ongoing operation in this channel.",
                ephemeral=True,
            )
            return

        op.aborted_by_id = interaction.user.id
        op.aborted_by_name = interaction.user.display_name

        if op.stream:
            try:
                await op.stream.cancel()
            except Exception:
                pass
        elif op.task:
            op.task.cancel()

        await interaction.response.send_message(
            "🗑️ **Forget This Garbage!** Cancelling the ongoing operation...",
            ephemeral=True,
        )


async def setup(bot: commands.Bot) -> None:
    await bot.add_cog(FtgCog(bot))
