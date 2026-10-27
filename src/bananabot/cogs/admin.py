"""
cogs/admin.py — Admin-only model lifecycle control.

Nothing else in the bot picks a model. Only the single admin (ADMIN_USER_ID)
can put one in a slot or take it out, via these commands.

`slot` is the model position being acted on — "chat" for the LLM, "image" for
the diffusion checkpoint — and the commands are the same three lines either
way because a slot answers the same four questions whichever it is (see
engines.ModelSlot). Which slots exist is the engine's answer, so a backend
that can't draw simply doesn't offer one.
"""
from __future__ import annotations

import asyncio
import time

import discord
from discord import app_commands
from discord.ext import commands

from bananabot.engines import ModelSlot, engine
from bananabot.model_cache import model_cache
from bananabot.permissions import is_admin
from bananabot.log import get_logger

log = get_logger(__name__)

DEFAULT_SLOT = "chat"


async def _slot_choices(interaction: discord.Interaction, current: str):
    """Autocomplete over the slots this backend actually has."""
    if not is_admin(interaction.user.id):
        return []
    return [
        app_commands.Choice(name=f"{key} — {slot.label}", value=key)
        for key, slot in engine.slots.items()
        if current.lower() in key.lower()
    ][:25]


def _resolve_slot(name: str | None) -> "ModelSlot | None":
    return engine.slots.get((name or DEFAULT_SLOT).lower())


def _unknown_slot(name: str | None) -> str:
    known = ", ".join(f"`{k}`" for k in engine.slots)
    return f"⚠️ No `{name}` slot on {engine.describe()}. Available: {known}."


class AdminCog(commands.Cog):
    def __init__(self, bot: commands.Bot) -> None:
        self.bot = bot

    admin = app_commands.Group(
        name="admin",
        description="Admin-only model control",
        default_permissions=discord.Permissions(administrator=True),
        guild_only=True,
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

        target = _resolve_slot(slot)
        if target is None:
            await interaction.followup.send(_unknown_slot(slot), ephemeral=True)
            return

        try:
            await target.load(model, self.bot.client)
            target.set_active(model)
            from bananabot.router_state import set_persisted_model
            set_persisted_model(target.kind, model)
            model_cache.invalidate(target.kind)

            log.info(f"🤖 Admin {interaction.user} loaded {target.kind} model: {model}")
            await interaction.followup.send(
                f"✅ Loaded `{model}` into the {target.kind} slot.", ephemeral=True
            )
        except Exception as exc:
            log.error(f"{target.kind} model load failed: {exc}")
            await interaction.followup.send(
                f"⚠️ Failed to load `{model}`: {exc}", ephemeral=True
            )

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

        target = _resolve_slot(slot)
        if target is None:
            await interaction.followup.send(_unknown_slot(slot), ephemeral=True)
            return

        try:
            # Ask the backend rather than trusting the cache: the slot may
            # have been filled by /admin on another run, or by the auto-load
            # on a request this process never saw.
            if target.active is None:
                loaded = await target.list_loaded(self.bot.client)
                target.set_active(loaded[0] if loaded else None)

            active = target.active
            if not active:
                await interaction.followup.send(
                    f"No {target.kind} model is loaded.", ephemeral=True
                )
                return

            warning = await target.unload(self.bot.client)
            from bananabot.router_state import set_persisted_model
            set_persisted_model(target.kind, None)
            model_cache.invalidate(target.kind)

            if warning:
                log.info(f"🤖 Admin {interaction.user} cleared {target.kind}: {active}")
                await interaction.followup.send(f"⚠️ {warning}", ephemeral=True)
            else:
                log.info(f"🤖 Admin {interaction.user} unloaded {target.kind}: {active}")
                await interaction.followup.send(f"✅ Unloaded `{active}`.", ephemeral=True)
        except NotImplementedError:
            await interaction.followup.send(
                f"⚠️ {engine.describe()} can't unload its {target.kind} slot.",
                ephemeral=True,
            )
        except Exception as exc:
            log.error(f"{target.kind} model unload failed: {exc}")
            await interaction.followup.send(f"⚠️ Failed to unload: {exc}", ephemeral=True)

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

    @admin.command(name="providers", description="[Admin] Open the providers & generation configuration panel")
    async def providers(self, interaction: discord.Interaction) -> None:
        if not is_admin(interaction.user.id):
            await interaction.response.send_message("🚫 Admin only.", ephemeral=True)
            return

        from bananabot.admin_panel import send_panel

        await send_panel(interaction, initial_tab="providers")

    @admin.command(name="personas", description="[Admin] Open the personas configuration panel")
    async def personas(self, interaction: discord.Interaction) -> None:
        if not is_admin(interaction.user.id):
            await interaction.response.send_message("🚫 Admin only.", ephemeral=True)
            return

        from bananabot.admin_panel import send_panel

        await send_panel(interaction, initial_tab="personas")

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
        target = _resolve_slot(interaction.namespace.slot)
        if target is None:
            return []

        client = getattr(self.bot, "client", None)
        results = await model_cache.search_models(
            slot_kind=target.kind,
            query=current,
            active_model=target.active,
            client=client,
            limit=25,
        )
        return [app_commands.Choice(name=label, value=val) for label, val in results]


async def setup(bot: commands.Bot) -> None:
    await bot.add_cog(AdminCog(bot))
