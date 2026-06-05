"""
cogs/help.py — /help and /models commands.
"""
from __future__ import annotations

import discord
from discord import app_commands
from discord.ext import commands

from bananabot.config import config
from bananabot.lms import list_loaded_models


def _build_help_embed() -> discord.Embed:
    return (
        discord.Embed(
            color=0xFFE135,
            title="🍌 BananaBot — Help",
            description="Your AI assistant powered by local LLMs via **LM Studio**.",
        )
        .add_field(
            name="💬 Commands",
            value="\n".join([
                "`/ask [prompt] [model] [context] [private] [show_tokens] [system_prompt]` — Ask me anything. Public by default.",
                "`/tldr [count] [private] [show_tokens]` — Summarize the last N messages. Private by default.",
                "`/translate [text] [language] [private] [show_tokens]` — Translate text. Private by default.",
                "`/status` — Check bot health, loaded models, active tasks, and uptime.",
                "`/models` — List loaded models in LM Studio.",
                "`/ftg` — Forget This Garbage. Cancel the ongoing operation.",
                "`/help` — This message.",
            ]),
            inline=False,
        )
        .add_field(
            name="🗣️ Public Chat",
            value="Mention me `@BananaBot` in a channel to chat publicly! I read recent messages for context.",
            inline=False,
        )
        .add_field(
            name="🍌/📝 Reactions",
            value=(
                "React with 🍌 on a message for a chaotic/funny response.\n"
                "React with 📝 on a message to summarize it."
            ),
            inline=False,
        )
        .set_footer(text="BananaBot • Powered by LM Studio")
    )


class HelpCog(commands.Cog):
    def __init__(self, bot: commands.Bot) -> None:
        self.bot = bot

    @app_commands.command(name="help", description="Show all BananaBot commands and features")
    @app_commands.allowed_installs(guilds=True, users=True)
    @app_commands.allowed_contexts(guilds=True, dms=True, private_channels=True)
    async def help_cmd(self, interaction: discord.Interaction) -> None:
        await interaction.response.send_message(embeds=[_build_help_embed()], ephemeral=True)

    @app_commands.command(name="models", description="List all models currently loaded in LM Studio")
    @app_commands.allowed_installs(guilds=True, users=True)
    @app_commands.allowed_contexts(guilds=True, dms=True, private_channels=True)
    async def models_cmd(self, interaction: discord.Interaction) -> None:
        await interaction.response.defer(ephemeral=True)

        loaded = await list_loaded_models()

        if not loaded:
            await interaction.followup.send(
                f"⚠️ No models are currently loaded in LM Studio at `{config.lms_host}`.\n"
                "Load at least one model in LM Studio and try again.",
                ephemeral=True,
            )
            return

        from bananabot.lms import vision_capable_models

        lines = []
        for m in loaded:
            tags = []
            if config.fast_model and m == config.fast_model:
                tags.append("⚡ fast")
            if config.smart_model and m == config.smart_model:
                tags.append("🧠 smart")
            if m in vision_capable_models:
                tags.append("👁️ vision")
            suffix = f"  *({', '.join(tags)})*" if tags else ""
            lines.append(f"• `{m}`{suffix}")

        embed = (
            discord.Embed(
                color=0xFFE135,
                title="🤖 Loaded LM Studio Models",
                description="\n".join(lines),
            )
            .set_footer(text=f"LM Studio • {config.lms_host}")
        )
        await interaction.followup.send(embed=embed, ephemeral=True)


async def setup(bot: commands.Bot) -> None:
    await bot.add_cog(HelpCog(bot))
