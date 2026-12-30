"""
platform/discord/cogs/help.py — /help command.
"""
from __future__ import annotations

import discord
from discord import app_commands
from discord.ext import commands

from bananabot.rendering.helpers import BOT_IDENTITY_COLOR, bot_identity_footer
from bananabot.access.account import is_admin
from bananabot.knowledge.skills import Skill, invocable_skills, quiet

# Discord's limit for one field of an embed.
_FIELD_CHARS = 1024


def _skill_lines(skills: list[Skill]) -> str:
    """As many whole lines as one field takes, and how many are left out."""
    lines = [f"`!{s.name}` — {quiet(s.description)}" for s in skills]
    shown = len(lines)
    while True:
        rest = len(lines) - shown
        text = "\n".join(lines[:shown] + ([f"…and {rest} more not shown."] if rest else []))
        if len(text) <= _FIELD_CHARS or not shown:
            return text
        shown -= 1


def _build_help_embed(show_admin: bool = False) -> discord.Embed:
    commands_list = [
        "`/ask` — Ask me anything. Public by default.",
        "`/tldr` — Summarize the last N messages. Private by default.",
        "`/translate` — Translate text. Private by default.",
        "`/reminders` — See or cancel the reminders you've asked me for.",
        "`/speak` — Say something aloud as a voice note.",
        "`/voice live` — Talk with me out loud in your voice channel.",
        "`/voice join` · `say` · `play` · `skip` · `stop` · `leave` — Speak and play music in your voice channel.",
        "`/ftg` — Forget This Garbage. Cancel the ongoing operation.",
        "`/help` — This message.",
    ]
    if show_admin:
        commands_list.append("`/admin load` / `/admin unload` — Load/unload a model (admin only).")
        commands_list.append("`/admin panel` — Emergency controls (admin only).")
        commands_list.append("`/knowledge` — Curate the long-term knowledge base (admin only).")
        commands_list.append("`/workspace` — Manage persistent code workspaces and files (admin only).")

    embed = (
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
                "Reply to me with a voice message to talk by voice — I'll answer out loud too."
            ),
            inline=False,
        )
        .add_field(
            name="🍌/📝 Reactions",
            value=(
                "React with 🍌 on a message for a chaotic/funny response.\n"
                "React with 📝 on a message to summarize it — voice messages too."
            ),
            inline=False,
        )
        .add_field(
            name="ℹ️ Reply details",
            value=(
                "Right-click (or long-press) one of my replies → Apps → **Reply details** to see "
                "how it was generated."
            ),
            inline=False,
        )
        .set_footer(text=bot_identity_footer("help"))
    )
    if skills := invocable_skills():
        embed.add_field(name="🧩 Skills (type them in chat)", value=_skill_lines(skills), inline=False)
    return embed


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
