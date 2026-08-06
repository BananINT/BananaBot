"""
cogs/admin.py — Admin-only model lifecycle control.

No model is loaded automatically anywhere else in the bot. Only the single
admin (ADMIN_USER_ID) can load or unload a model, via these commands.
"""
from __future__ import annotations

import discord
from discord import app_commands
from discord.ext import commands

from bananabot.engines import engine
from bananabot.permissions import is_admin
from bananabot.model_state import get_active_model, set_active_model
from bananabot.generation import list_available_models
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
            await engine.load_model(self.bot.client, model)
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
            warning = await engine.unload_model(self.bot.client, active)
            set_active_model(None)
            if warning:
                log.info(f"🤖 Admin {interaction.user} cleared active model: {active}")
                await interaction.followup.send(f"⚠️ {warning}", ephemeral=True)
            else:
                log.info(f"🤖 Admin {interaction.user} unloaded model: {active}")
                await interaction.followup.send(f"✅ Unloaded `{active}`.", ephemeral=True)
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
