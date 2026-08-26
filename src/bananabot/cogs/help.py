"""
cogs/help.py — /help and /models commands.
"""
from __future__ import annotations

import discord
from discord import app_commands
from discord.ext import commands

from bananabot.config import config
from bananabot.engines import engine
from bananabot.generation import list_available_models, list_loaded_models
from bananabot.permissions import is_admin


def _build_help_embed(show_admin: bool = False) -> discord.Embed:
    commands_list = [
        "`/ask` — Ask me anything. Public by default.",
        "`/tldr` — Summarize the last N messages. Private by default.",
        "`/translate` — Translate text. Private by default.",
        "`/reminders` — See or cancel the reminders you've asked me for.",
        "`/status` — Check bot health, model availability, and active tasks.",
        "`/models` — List all available models on the inference server.",
        "`/ftg` — Forget This Garbage. Cancel the ongoing operation.",
        "`/help` — This message.",
    ]
    if show_admin:
        commands_list.append("`/admin load` / `/admin unload` — Load/unload a model (admin only).")
        commands_list.append("`/admin status` — Show footer, banter, lockdown, tools and MCP state (admin only).")
        commands_list.append("`/admin set` — Turn footer, banter or lockdown on or off (admin only).")
        commands_list.append("`/admin mcp` — Set which MCP servers are on by default (admin only).")
        commands_list.append("`/admin tools` — Enable/disable a family of built-in tools (admin only).")
        commands_list.append("`/knowledge` — Curate the long-term knowledge base (admin only).")

    return (
        discord.Embed(
            color=0xFFE135,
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
        .set_footer(text="BananaBot")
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

    @app_commands.command(name="models", description="List all available models on the inference server")
    @app_commands.allowed_installs(guilds=True, users=True)
    @app_commands.allowed_contexts(guilds=True, dms=True, private_channels=True)
    async def models_cmd(self, interaction: discord.Interaction) -> None:
        await interaction.response.defer(ephemeral=True)

        available = await list_available_models()
        loaded = await list_loaded_models()

        if not available:
            await interaction.followup.send(
                f"⚠️ No models are available at `{config.chat.host}`.\n"
                "An admin needs to make sure the inference server has a model downloaded.",
                ephemeral=True,
            )
            return

        from bananabot.model_state import get_vision_capable_models
        vision_capable_models = get_vision_capable_models()

        lines = []
        for m in available:
            tags = []
            is_loaded = m in loaded or any(m == loaded_id for loaded_id in loaded)
            
            if is_loaded:
                tags.append("✅ loaded")
            if m == engine.slots["chat"].active:
                tags.append("🤖 active")
            if m in vision_capable_models:
                tags.append("👁️ vision")
            
            suffix = f"  *({', '.join(tags)})*" if tags else ""
            lines.append(f"• `{m}`{suffix}")

        embed = (
            discord.Embed(
                color=0xFFE135,
                title="🤖 Available Models",
                description="\n".join(lines),
            )
            .set_footer(text=f"{config.chat.engine} • {config.chat.host}")
        )
        await interaction.followup.send(embed=embed, ephemeral=True)


async def setup(bot: commands.Bot) -> None:
    await bot.add_cog(HelpCog(bot))
