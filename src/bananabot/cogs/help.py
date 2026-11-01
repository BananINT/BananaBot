"""
cogs/help.py — /help command.
"""
from __future__ import annotations

import discord
from discord import app_commands
from discord.ext import commands

from bananabot.helpers import BOT_IDENTITY_COLOR, bot_identity_footer
from bananabot.permissions import is_admin


def _build_help_embed(show_admin: bool = False) -> discord.Embed:
    commands_list = [
        "`/ask` — Ask me anything. Public by default.",
        "`/tldr` — Summarize the last N messages. Private by default.",
        "`/translate` — Translate text. Private by default.",
        "`/reminders` — See or cancel the reminders you've asked me for.",
        "`/speak` — Say something aloud as a voice note.",
        "`/audio transcribe` · `effects` · `tune` — Transcribe a clip, remix it, or compose a melody.",
        "`/voice join` · `say` · `play` · `skip` · `stop` · `leave` — Talk and play music in your voice channel.",
        "`/ftg` — Forget This Garbage. Cancel the ongoing operation.",
        "`/help` — This message.",
    ]
    if show_admin:
        commands_list.append("`/admin load` / `/admin unload` — Load/unload a model (admin only).")
        commands_list.append("`/admin panel` — Interactive settings panel: toggles, tools, MCP, timeouts (admin only).")
        commands_list.append("`/knowledge` — Curate the long-term knowledge base (admin only).")
        commands_list.append("`/workspace` — Manage persistent code workspaces and files (admin only).")

    return (
        discord.Embed(
            color=BOT_IDENTITY_COLOR,
            title="🍌 BananaBot — Help",
            description="Your AI assistant powered by local LLMs.",
        )
        .add_field(
            name="💬 Commands",
            value="\n".join(commands_list),
            inline=False,
        )
        .add_field(
            name="🗣️ Public Chat",
            value=(
                "Mention me `@BananaBot` in a channel to chat publicly! I read recent messages for context.\n"
                "Reply to me with a voice message to talk by voice — I'll answer out loud too.\n"
                "Right-click a message → Apps → **Transcribe audio** or **Read aloud**."
            ),
            inline=False,
        )
        .add_field(
            name="🍌/📝/🎧/🔊 Reactions",
            value=(
                "React with 🍌 on a message for a chaotic/funny response.\n"
                "React with 📝 on a message to summarize it.\n"
                "React with 🎧 on a voice message, audio or video to transcribe it.\n"
                "React with 🔊 on a message to hear it read aloud."
            ),
            inline=False,
        )
        .set_footer(text=bot_identity_footer("help"))
    )


class HelpCog(commands.Cog):
    def __init__(self, bot: commands.Bot) -> None:
        self.bot = bot

    @app_commands.command(name="help", description="Show all BananaBot commands and features")
    @app_commands.allowed_installs(guilds=True, users=True)
    @app_commands.allowed_contexts(guilds=True, dms=True, private_channels=True)
    async def help_cmd(self, interaction: discord.Interaction) -> None:
        embed = _build_help_embed(show_admin=is_admin(interaction.user.id))
        await interaction.response.send_message(embeds=[embed], ephemeral=True)


async def setup(bot: commands.Bot) -> None:
    await bot.add_cog(HelpCog(bot))
