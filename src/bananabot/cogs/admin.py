"""
cogs/admin.py — Admin-only model lifecycle control.

Nothing else in the bot picks a model. Only an admin (see permissions.py)
can put one in a slot or take it out, via these commands.

`slot` is the model target being acted on — "chat" for the LLM, "image" for
the diffusion checkpoint, and so on — and the commands are the same either
way because every target is driven through model_targets, on its own
provider's endpoint.
"""
from __future__ import annotations


import discord
from discord import app_commands
from discord.ext import commands

from bananabot.model_cache import model_cache
from bananabot.model_targets import TARGET_KINDS, targets
from bananabot.permissions import is_admin
from bananabot.log import get_logger

log = get_logger(__name__)

DEFAULT_SLOT = "chat"


async def _slot_choices(interaction: discord.Interaction, current: str):
    """Autocomplete over the model targets."""
    if not is_admin(interaction.user.id):
        return []
    return [
        app_commands.Choice(name=f"{kind} — {targets[kind].label}", value=kind)
        for kind in TARGET_KINDS
        if current.lower() in kind
    ][:25]


def _resolve_slot(name: str | None) -> str | None:
    kind = (name or DEFAULT_SLOT).lower()
    return kind if kind in TARGET_KINDS else None


def _unknown_slot(name: str | None) -> str:
    known = ", ".join(f"`{k}`" for k in TARGET_KINDS)
    return f"⚠️ No `{name}` slot. Available: {known}."


class AdminCog(commands.Cog):
    def __init__(self, bot: commands.Bot) -> None:
        self.bot = bot

    admin = app_commands.Group(
        name="admin",
        description="Admin-only model control",
        default_permissions=discord.Permissions(administrator=True),
        # Usable in any DM too (user install) so the admin can e.g. /admin load
        # from anywhere; the real gate is permissions.is_admin, checked per command.
        allowed_contexts=app_commands.AppCommandContext(guild=True, dm_channel=True, private_channel=True),
        allowed_installs=app_commands.AppInstallationType(guild=True, user=True),
    )

    @admin.command(name="load", description="[Admin] Load a model into a slot")
    @app_commands.describe(
        model="Model identifier to load",
        slot="Which model position (default: chat)",
    )
    @app_commands.autocomplete(slot=_slot_choices)
    async def load(
        self, interaction: discord.Interaction, model: str, slot: str | None = None
    ) -> None:
        if not is_admin(interaction.user.id):
            await interaction.response.send_message("🚫 Admin only.", ephemeral=True)
            return
        await interaction.response.defer(ephemeral=True)

        kind = _resolve_slot(slot)
        if kind is None:
            await interaction.followup.send(_unknown_slot(slot), ephemeral=True)
            return

        ok, message = await targets.select_model(kind, model, client=self.bot.client)
        if ok:
            log.info(f"🤖 Admin {interaction.user} loaded {kind} model: {model}")
        await interaction.followup.send(f"{'✅' if ok else '⚠️'} {message}", ephemeral=True)

    @admin.command(name="unload", description="[Admin] Empty a model slot")
    @app_commands.describe(slot="Which model position (default: chat)")
    @app_commands.autocomplete(slot=_slot_choices)
    async def unload(
        self, interaction: discord.Interaction, slot: str | None = None
    ) -> None:
        if not is_admin(interaction.user.id):
            await interaction.response.send_message("🚫 Admin only.", ephemeral=True)
            return
        await interaction.response.defer(ephemeral=True)

        kind = _resolve_slot(slot)
        if kind is None:
            await interaction.followup.send(_unknown_slot(slot), ephemeral=True)
            return

        try:
            ok, message = await targets.clear_model(kind, client=self.bot.client)
        except Exception as exc:
            log.error(f"{kind} model unload failed: {exc}")
            await interaction.followup.send(f"⚠️ Failed to unload: {exc}", ephemeral=True)
            return
        if ok:
            log.info(f"🤖 Admin {interaction.user} cleared the {kind} slot.")
        await interaction.followup.send(f"{'✅' if ok else '⚠️'} {message}", ephemeral=True)

    # ── Interactive panel ────────────────────────────────────────────────
    #
    # Footer, banter, lockdown, tool families and MCP servers (and, via its
    # two settings buttons, runtime_settings' numeric knobs) used to be nine
    # separate status/enable/disable commands plus two more enable/disable
    # pairs — remembering exact family/server name strings and typing them
    # into a command. One command opens a view instead: buttons for the
    # three flat toggles, a multi-select each for tool families and MCP
    # servers, and two modals for the numeric settings. See admin_panel.py.

    @admin.command(name="panel", description="[Admin] Open the interactive settings panel")
    async def panel(self, interaction: discord.Interaction) -> None:
        if not is_admin(interaction.user.id):
            await interaction.response.send_message("🚫 Admin only.", ephemeral=True)
            return

        from bananabot.admin_panel import send_panel

        await send_panel(interaction, initial_tab="providers")

    @load.autocomplete("model")
    async def model_autocomplete(
        self, interaction: discord.Interaction, current: str
    ) -> list[app_commands.Choice[str]]:
        """Instant keyword search over models for the specified slot.

        Backed by in-memory stale-while-revalidate caching to guarantee < 5ms
        response times during active typing.
        """
        if not is_admin(interaction.user.id):
            return []
        kind = _resolve_slot(interaction.namespace.slot)
        if kind is None:
            return []

        client = getattr(self.bot, "client", None)
        results = await model_cache.search_models(
            slot_kind=kind,
            query=current,
            active_model=targets[kind].active,
            client=client,
            limit=25,
        )
        return [app_commands.Choice(name=label, value=val) for label, val in results]


async def setup(bot: commands.Bot) -> None:
    await bot.add_cog(AdminCog(bot))
