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

from typing import Literal

import discord
from discord import app_commands
from discord.ext import commands

from bananabot.engines import ModelSlot, engine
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

    admin = app_commands.Group(name="admin", description="Admin-only model control")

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

    @mcp.command(name="set", description="[Admin] Enable or disable an MCP server by default")
    @app_commands.describe(server="Server name, or 'all'", state="on or off")
    async def mcp_set(
        self, interaction: discord.Interaction, server: str, state: Literal["on", "off"]
    ) -> None:
        await self._set_mcp(interaction, server, state == "on")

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

    @mcp_set.autocomplete("server")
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

    # ── Built-in tool families ───────────────────────────────────────────
    #
    # Same idea as the MCP toggle above, for the tools that ship with the
    # bot rather than being plugged in: knowledge, math, time, reminders,
    # web, image, music, chaos (families.py / tools/__init__.py's
    # TOOL_FAMILIES). Persisted, so it survives a restart, and there's no
    # per-request override — unlike an MCP server these aren't anyone's to
    # opt out of individually, only the admin's to switch off wholesale.

    tools_group = app_commands.Group(
        name="tools", description="[Admin] Enable or disable tool families", parent=admin
    )

    @tools_group.command(name="list", description="[Admin] Show tool families and their status")
    async def tools_list(self, interaction: discord.Interaction) -> None:
        if not is_admin(interaction.user.id):
            await interaction.response.send_message("🚫 Admin only.", ephemeral=True)
            return

        from bananabot.tools import TOOL_FAMILIES
        from bananabot.tools.families import list_families

        lines = [
            f"{'✅' if f.enabled else '🚫'} `{f.name}` — "
            f"{f.tool_count} tool{'s' if f.tool_count != 1 else ''}"
            for f in list_families(TOOL_FAMILIES)
        ]
        await interaction.response.send_message("\n".join(lines), ephemeral=True)

    @tools_group.command(name="set", description="[Admin] Enable or disable a tool family")
    @app_commands.describe(family="Family name, or 'all'", state="on or off")
    async def tools_set(
        self, interaction: discord.Interaction, family: str, state: Literal["on", "off"]
    ) -> None:
        await self._set_family(interaction, family, state == "on")

    async def _set_family(
        self, interaction: discord.Interaction, family: str, enabled: bool
    ) -> None:
        if not is_admin(interaction.user.id):
            await interaction.response.send_message("🚫 Admin only.", ephemeral=True)
            return

        from bananabot.tools import TOOL_FAMILIES
        from bananabot.tools.families import set_family_enabled

        known = set(TOOL_FAMILIES)
        targets = sorted(known) if family == "all" else [family]

        unknown = [t for t in targets if t not in known]
        if unknown:
            await interaction.response.send_message(
                f"⚠️ Unknown tool family/families: {', '.join(f'`{u}`' for u in unknown)}. "
                f"Known: {', '.join(f'`{k}`' for k in sorted(known))}.",
                ephemeral=True,
            )
            return

        for target in targets:
            set_family_enabled(target, enabled)

        verb = "Enabled" if enabled else "Disabled"
        log.info(f"🧰 Admin {interaction.user} {verb.lower()} tool families: {', '.join(targets)}")
        await interaction.response.send_message(
            f"✅ {verb} {', '.join(f'`{t}`' for t in targets)}. "
            "Applies from the next request.",
            ephemeral=True,
        )

    @tools_set.autocomplete("family")
    async def tools_autocomplete(
        self, interaction: discord.Interaction, current: str
    ) -> list[app_commands.Choice[str]]:
        if not is_admin(interaction.user.id):
            return []
        from bananabot.tools import TOOL_FAMILIES

        options = ["all"] + list(TOOL_FAMILIES)
        return [
            app_commands.Choice(name=o, value=o)
            for o in options
            if current.lower() in o.lower()
        ][:25]

    # ── Bot-wide toggles ─────────────────────────────────────────────────
    #
    # Footer (the "-# 💬 model • tokens • …" line under every reply), banter
    # (unprompted pop-ins, cogs/banter.py) and lockdown (the kill switch)
    # used to each be their own status/enable/disable command triplet — nine
    # commands doing the same three things to three different flags. One
    # status overview and one setter instead; lockdown's enable still walks
    # active_ops for its cancel side effect (the same thing /ftg does to a
    # single operation), it just does it inside the shared handler now.

    @admin.command(name="status", description="[Admin] Show footer, banter, lockdown, tools and MCP state")
    async def status(self, interaction: discord.Interaction) -> None:
        if not is_admin(interaction.user.id):
            await interaction.response.send_message("🚫 Admin only.", ephemeral=True)
            return

        from bananabot.footer_state import is_footer_enabled
        from bananabot.banter_state import is_banter_enabled
        from bananabot.lockdown_state import is_locked
        from bananabot.tools import TOOL_FAMILIES
        from bananabot.tools.families import list_families
        from bananabot.mcp_client import list_mcp_servers

        lines = [
            f"{'✅' if is_footer_enabled() else '🚫'} footer",
            f"{'✅' if is_banter_enabled() else '🚫'} banter",
            f"{'🔒 engaged' if is_locked() else '🔓 lifted'} lockdown",
            "",
            "**Tool families:**",
        ]
        lines += [
            f"{'✅' if f.enabled else '🚫'} `{f.name}` — {f.tool_count} tool{'s' if f.tool_count != 1 else ''}"
            for f in list_families(TOOL_FAMILIES)
        ]

        servers = list_mcp_servers()
        if servers:
            lines.append("")
            lines.append("**MCP servers:**")
            lines += [
                f"{'✅' if s.enabled else '🚫'} `{s.name}`{' 🔒' if s.admin_only else ''} — "
                f"{s.tool_count} tool{'s' if s.tool_count != 1 else ''}"
                for s in servers
            ]

        await interaction.response.send_message("\n".join(lines), ephemeral=True)

    @admin.command(name="set", description="[Admin] Turn footer, banter or lockdown on or off")
    @app_commands.describe(setting="Which toggle", state="on or off")
    async def set_toggle(
        self,
        interaction: discord.Interaction,
        setting: Literal["footer", "banter", "lockdown"],
        state: Literal["on", "off"],
    ) -> None:
        if not is_admin(interaction.user.id):
            await interaction.response.send_message("🚫 Admin only.", ephemeral=True)
            return

        enabled = state == "on"

        if setting == "footer":
            from bananabot.footer_state import set_footer_enabled

            set_footer_enabled(enabled)
            verb = "Enabled" if enabled else "Disabled"
            log.info(f"📝 Admin {interaction.user} {verb.lower()} the attribution footer.")
            await interaction.response.send_message(
                f"✅ {verb} the attribution footer. Applies from the next reply.", ephemeral=True
            )
            return

        if setting == "banter":
            from bananabot.banter_state import set_banter_enabled

            set_banter_enabled(enabled)
            verb = "Enabled" if enabled else "Disabled"
            log.info(f"🎭 Admin {interaction.user} {verb.lower()} random pop-ins.")
            await interaction.response.send_message(f"✅ {verb} random pop-ins.", ephemeral=True)
            return

        # lockdown — the one with side effects: engaging it also cancels
        # every in-flight operation, the same way /ftg cancels a single one.
        from bananabot.lockdown_state import set_locked

        if not enabled:
            set_locked(False)
            log.info(f"🔓 Admin {interaction.user} lifted lockdown.")
            await interaction.response.send_message(
                "🔓 Lockdown lifted. Requests are accepted again.", ephemeral=True
            )
            return

        await interaction.response.defer(ephemeral=True)

        from bananabot.generation import active_ops

        # Set the flag first so a request that slips past the cancel loop
        # below (registers its op a moment later) still hits the early
        # refusal in run_managed_request rather than running to completion.
        set_locked(True)

        cancelled = 0
        for op in list(active_ops.values()):
            op.aborted_by_id = interaction.user.id
            op.aborted_by_name = interaction.user.display_name
            if op.stream:
                try:
                    await op.stream.cancel()
                except Exception:
                    pass
            elif op.task:
                op.task.cancel()
            cancelled += 1

        log.info(f"🔒 Admin {interaction.user} engaged lockdown, cancelling {cancelled} operation(s).")
        await interaction.followup.send(
            f"🔒 Lockdown engaged. Cancelled {cancelled} ongoing operation"
            f"{'s' if cancelled != 1 else ''}; new requests are refused until `/admin set lockdown off`.",
            ephemeral=True,
        )

    @load.autocomplete("model")
    async def model_autocomplete(
        self, interaction: discord.Interaction, current: str
    ) -> list[app_commands.Choice[str]]:
        """Candidates for whichever slot the command is being filled in for.

        Suggestions only: a slot's catalog can be incomplete (an image
        checkpoint under an unrecognisable name, say), and typing an id that
        isn't offered still works.
        """
        if not is_admin(interaction.user.id):
            return []
        target = _resolve_slot(interaction.namespace.slot)
        if target is None:
            return []
        try:
            candidates = await target.list_available(None)
        except Exception as exc:
            log.debug(f"Could not list {target.kind} models: {exc}")
            return []
        return [
            app_commands.Choice(name=m, value=m)
            for m in candidates if current.lower() in m.lower()
        ][:25]


async def setup(bot: commands.Bot) -> None:
    await bot.add_cog(AdminCog(bot))
