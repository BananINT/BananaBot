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

    # ── MCP servers ──────────────────────────────────────────────────────
    #
    # These set the *default* for every request, so a server whose tools are
    # misbehaving can be dropped without a restart. @mentions and DMs get
    # exactly this set, since they carry no parameters to say otherwise; an
    # /ask caller can name a different set for their own request, except for
    # servers marked `adminOnly` in mcp_servers.json, where what's set here is
    # what everyone gets.

    mcp = app_commands.Group(
        name="mcp", description="[Admin] Enable or disable MCP servers", parent=admin
    )

    @mcp.command(name="list", description="[Admin] Show MCP servers and their status")
    async def mcp_list(self, interaction: discord.Interaction) -> None:
        if not is_admin(interaction.user.id):
            await interaction.response.send_message("🚫 Admin only.", ephemeral=True)
            return

        from bananabot.mcp_client import list_mcp_servers

        servers = list_mcp_servers()
        if not servers:
            await interaction.response.send_message(
                "No MCP servers are configured (see `mcp_servers.json`).", ephemeral=True
            )
            return

        lines = [
            f"{'✅' if s.enabled else '🚫'} `{s.name}`{' 🔒' if s.admin_only else ''} — "
            f"{s.tool_count} tool{'s' if s.tool_count != 1 else ''}"
            for s in servers
        ]
        lines.append("")
        lines.append(
            "🔒 = admin-only: users can't change it with `/ask mcp:`. "
            "The rest are defaults users may override per request."
        )
        await interaction.response.send_message("\n".join(lines), ephemeral=True)

    @mcp.command(name="enable", description="[Admin] Enable an MCP server by default")
    @app_commands.describe(server="Server name, or 'all'")
    async def mcp_enable(self, interaction: discord.Interaction, server: str) -> None:
        await self._set_mcp(interaction, server, True)

    @mcp.command(name="disable", description="[Admin] Disable an MCP server by default")
    @app_commands.describe(server="Server name, or 'all'")
    async def mcp_disable(self, interaction: discord.Interaction, server: str) -> None:
        await self._set_mcp(interaction, server, False)

    async def _set_mcp(
        self, interaction: discord.Interaction, server: str, enabled: bool
    ) -> None:
        if not is_admin(interaction.user.id):
            await interaction.response.send_message("🚫 Admin only.", ephemeral=True)
            return

        from bananabot.mcp_client import list_mcp_servers, set_mcp_server_enabled

        known = {s.name for s in list_mcp_servers()}
        targets = sorted(known) if server == "all" else [server]

        unknown = [t for t in targets if t not in known]
        if unknown:
            await interaction.response.send_message(
                f"⚠️ Unknown MCP server(s): {', '.join(f'`{u}`' for u in unknown)}. "
                f"Known: {', '.join(f'`{k}`' for k in sorted(known)) or '(none)'}.",
                ephemeral=True,
            )
            return

        for target in targets:
            set_mcp_server_enabled(target, enabled)

        verb = "Enabled" if enabled else "Disabled"
        log.info(f"🔌 Admin {interaction.user} {verb.lower()} MCP: {', '.join(targets)}")
        await interaction.response.send_message(
            f"✅ {verb} {', '.join(f'`{t}`' for t in targets)} by default. "
            "Applies to @mentions and to `/ask` without an `mcp:` selection, "
            "from the next request.",
            ephemeral=True,
        )

    @mcp_enable.autocomplete("server")
    @mcp_disable.autocomplete("server")
    async def mcp_autocomplete(
        self, interaction: discord.Interaction, current: str
    ) -> list[app_commands.Choice[str]]:
        if not is_admin(interaction.user.id):
            return []
        from bananabot.mcp_client import list_mcp_servers

        options = ["all"] + [s.name for s in list_mcp_servers()]
        return [
            app_commands.Choice(name=o, value=o)
            for o in options
            if current.lower() in o.lower()
        ][:25]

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
