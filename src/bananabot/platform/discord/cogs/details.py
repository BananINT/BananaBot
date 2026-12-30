""""Reply details" in a message's Apps menu.

It reads what was stored about a reply and asks the model nothing, so like
/help it has no lockdown or rate check.
"""
from __future__ import annotations

import discord
from discord import app_commands
from discord.ext import commands

from bananabot.pipeline import reply_details
from bananabot.rendering.details_card import TITLE, card_lines
from bananabot.platform.discord.embed_style import BOT_IDENTITY_COLOR
from bananabot.interfaces.reply_metadata import ReplyDetails
from bananabot.platform.discord.sent_messages import message_pid

NOT_OURS = "I can only show details for my own replies."
NOTHING_STORED = (
    "I have no details for this message: it may not be one of my model replies, or it is too old."
)


def details_embed(details: ReplyDetails) -> discord.Embed:
    embed = discord.Embed(color=BOT_IDENTITY_COLOR, title=f"🍌 BananaBot — {TITLE}")
    for label, value in card_lines(details):
        embed.add_field(name=label, value=discord.utils.escape_markdown(value)[:1024], inline=False)
    embed.set_footer(text=f"BananaBot · {TITLE}")
    return embed


class DetailsCog(commands.Cog):
    def __init__(self, bot: commands.Bot) -> None:
        self.bot = bot
        # A context menu can't be declared in a cog with a decorator.
        self.menu = app_commands.ContextMenu(
            name=TITLE,
            callback=self.show,
            allowed_contexts=app_commands.AppCommandContext(guild=True, dm_channel=True, private_channel=True),
            allowed_installs=app_commands.AppInstallationType(guild=True, user=True),
        )

    async def cog_load(self) -> None:
        self.bot.tree.add_command(self.menu)

    async def cog_unload(self) -> None:
        self.bot.tree.remove_command(self.menu.name, type=self.menu.type)

    async def show(self, interaction: discord.Interaction, message: discord.Message) -> None:
        if message.author.id != self.bot.user.id:
            await interaction.response.send_message(NOT_OURS, ephemeral=True)
            return
        details = await reply_details.load(message_pid(message))
        if details is None:
            await interaction.response.send_message(NOTHING_STORED, ephemeral=True)
            return
        await interaction.response.send_message(embed=details_embed(details), ephemeral=True)


async def setup(bot: commands.Bot) -> None:
    await bot.add_cog(DetailsCog(bot))
