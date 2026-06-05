"""
cogs/ftg.py — /ftg (Forget This Garbage): cancel the ongoing operation.
"""
from __future__ import annotations

import discord
from discord import app_commands
from discord.ext import commands

from bananabot.lms import ActiveOp, active_ops


class FtgCog(commands.Cog):
    def __init__(self, bot: commands.Bot) -> None:
        self.bot = bot

    @app_commands.command(name="ftg", description="Forget This Garbage — cancel the ongoing operation in this channel")
    @app_commands.allowed_installs(guilds=True, users=True)
    @app_commands.allowed_contexts(guilds=True, dms=True, private_channels=True)
    async def ftg(self, interaction: discord.Interaction) -> None:
        channel_id = interaction.channel_id
        op = active_ops.get(channel_id)

        if not op or op.stream is None:
            await interaction.response.send_message(
                "⚠️ There is no ongoing operation in this channel.",
                ephemeral=True,
            )
            return

        op.aborted_by_id = interaction.user.id
        op.aborted_by_name = interaction.user.display_name

        try:
            await op.stream.cancel()
        except Exception:
            pass

        await interaction.response.send_message(
            "🗑️ **Forget This Garbage!** Cancelling the ongoing operation...",
            ephemeral=True,
        )

    async def send_cancellation_dms(
        self, op: "ActiveOp", channel: discord.abc.Messageable
    ) -> None:
        """DM the requester and the aborter about the cancellation."""
        if not op.aborted_by_id:
            return

        channel_name = getattr(channel, "name", None)
        guild = getattr(channel, "guild", None)

        if channel_name and guild:
            location = f"in #{channel_name} of \"{guild.name}\""
        else:
            location = "in DM"

        # DM requester
        try:
            requester = await self.bot.fetch_user(op.requester_id)
            if op.requester_id == op.aborted_by_id:
                await requester.send(
                    f"🗑️ **Forget This Garbage!** Your active operation {location} has been cancelled."
                )
            else:
                await requester.send(
                    f"🗑️ **Forget This Garbage!** Your active operation {location} "
                    f"was cancelled by **{op.aborted_by_name}**."
                )
        except Exception:
            pass

        # DM aborter (if different)
        if op.aborted_by_id != op.requester_id:
            try:
                aborter = await self.bot.fetch_user(op.aborted_by_id)
                await aborter.send(
                    f"🗑️ **Forget This Garbage!** You cancelled the active operation "
                    f"requested by **{op.requester_name}** {location}."
                )
            except Exception:
                pass


async def setup(bot: commands.Bot) -> None:
    await bot.add_cog(FtgCog(bot))
