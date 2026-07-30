"""
cogs/admin.py — Admin-only model lifecycle control.

No model is loaded automatically anywhere else in the bot. Only the single
admin (ADMIN_USER_ID) can load or unload a model, via these commands.
"""
from __future__ import annotations

import discord
from discord import app_commands
from discord.ext import commands

from bananabot.config import config
from bananabot.permissions import is_admin
from bananabot.model_state import get_active_model, set_active_model
from bananabot.lms import list_available_models
from bananabot.log import get_logger

log = get_logger(__name__)


class AdminCog(commands.Cog):
    def __init__(self, bot: commands.Bot) -> None:
        self.bot = bot

    admin = app_commands.Group(name="admin", description="Admin-only model control")

    @admin.command(name="load", description="[Admin] Load a model")
    @app_commands.describe(model="Model identifier to load")
    async def load(self, interaction: discord.Interaction, model: str) -> None:
        if not is_admin(interaction.user.id):
            await interaction.response.send_message("🚫 Admin only.", ephemeral=True)
            return
        await interaction.response.defer(ephemeral=True)

        try:
            if config.inference_engine == "lms":
                handle = await self.bot.lms_client.llm.model(
                    model, config={"contextLength": config.context_length}
                )
                del handle
            else:
                # No standard "load" endpoint over the OpenAI-compatible API —
                # a minimal completion forces the backend to JIT-load it.
                await self.bot.openai_client.chat.completions.create(
                    model=model,
                    messages=[{"role": "user", "content": "hi"}],
                    max_tokens=1,
                )
            set_active_model(model)
            log.info(f"🤖 Admin {interaction.user} loaded model: {model}")
            await interaction.followup.send(f"✅ Loaded `{model}`.", ephemeral=True)
        except Exception as exc:
            log.error(f"Model load failed: {exc}")
            await interaction.followup.send(f"⚠️ Failed to load `{model}`: {exc}", ephemeral=True)

    @admin.command(name="unload", description="[Admin] Unload the current model")
    async def unload(self, interaction: discord.Interaction) -> None:
        if not is_admin(interaction.user.id):
            await interaction.response.send_message("🚫 Admin only.", ephemeral=True)
            return
        await interaction.response.defer(ephemeral=True)

        active = get_active_model()
        if not active:
            await interaction.followup.send("No model is currently loaded.", ephemeral=True)
            return

        try:
            if config.inference_engine == "lms":
                handle = await self.bot.lms_client.llm.model(active)
                await handle.unload()
                set_active_model(None)
                log.info(f"🤖 Admin {interaction.user} unloaded model: {active}")
                await interaction.followup.send(f"✅ Unloaded `{active}`.", ephemeral=True)
            else:
                set_active_model(None)
                log.info(f"🤖 Admin {interaction.user} cleared active model: {active}")
                await interaction.followup.send(
                    f"⚠️ Cleared `{active}` as the active model, but the OpenAI-compatible "
                    "backend has no standard unload endpoint — whether VRAM is actually freed "
                    "depends on your server. Check its own UI/API if it needs a manual unload.",
                    ephemeral=True,
                )
        except Exception as exc:
            log.error(f"Model unload failed: {exc}")
            await interaction.followup.send(f"⚠️ Failed to unload: {exc}", ephemeral=True)

    @load.autocomplete("model")
    async def model_autocomplete(
        self, interaction: discord.Interaction, current: str
    ) -> list[app_commands.Choice[str]]:
        if not is_admin(interaction.user.id):
            return []
        available = await list_available_models()
        return [
            app_commands.Choice(name=m, value=m)
            for m in available if current.lower() in m.lower()
        ][:25]


async def setup(bot: commands.Bot) -> None:
    await bot.add_cog(AdminCog(bot))
