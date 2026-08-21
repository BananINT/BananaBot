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

    @tools_group.command(name="enable", description="[Admin] Enable a tool family")
    @app_commands.describe(family="Family name, or 'all'")
    async def tools_enable(self, interaction: discord.Interaction, family: str) -> None:
        await self._set_family(interaction, family, True)

    @tools_group.command(name="disable", description="[Admin] Disable a tool family")
    @app_commands.describe(family="Family name, or 'all'")
    async def tools_disable(self, interaction: discord.Interaction, family: str) -> None:
        await self._set_family(interaction, family, False)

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

    @tools_enable.autocomplete("family")
    @tools_disable.autocomplete("family")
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

    # ── Attribution footer ────────────────────────────────────────────────
    #
    # The small "-# 💬 model • tokens • …" line appended under every reply.
    # Bot-wide and persisted like the toggles above, not per-request: it's
    # the admin's call whether the deployment shows that line at all.

    footer_group = app_commands.Group(
        name="footer", description="[Admin] Enable or disable the attribution footer", parent=admin
    )

    @footer_group.command(name="status", description="[Admin] Show whether the attribution footer is on")
    async def footer_status(self, interaction: discord.Interaction) -> None:
        if not is_admin(interaction.user.id):
            await interaction.response.send_message("🚫 Admin only.", ephemeral=True)
            return

        from bananabot.footer_state import is_footer_enabled

        state = "✅ enabled" if is_footer_enabled() else "🚫 disabled"
        await interaction.response.send_message(f"Attribution footer: {state}.", ephemeral=True)

    @footer_group.command(name="enable", description="[Admin] Show the attribution footer on replies")
    async def footer_enable(self, interaction: discord.Interaction) -> None:
        await self._set_footer(interaction, True)

    @footer_group.command(name="disable", description="[Admin] Hide the attribution footer on replies")
    async def footer_disable(self, interaction: discord.Interaction) -> None:
        await self._set_footer(interaction, False)

    async def _set_footer(self, interaction: discord.Interaction, enabled: bool) -> None:
        if not is_admin(interaction.user.id):
            await interaction.response.send_message("🚫 Admin only.", ephemeral=True)
            return

        from bananabot.footer_state import set_footer_enabled

        set_footer_enabled(enabled)

        verb = "Enabled" if enabled else "Disabled"
        log.info(f"📝 Admin {interaction.user} {verb.lower()} the attribution footer.")
        await interaction.response.send_message(
            f"✅ {verb} the attribution footer. Applies from the next reply.",
            ephemeral=True,
        )

    # ── Random pop-ins ────────────────────────────────────────────────────
    #
    # Whether the bot may chime unprompted into a live channel — cogs/banter.py.
    # Bot-wide and persisted like the footer toggle above: it's the admin's
    # call whether this deployment does that at all, not a per-request choice.

    banter_group = app_commands.Group(
        name="banter", description="[Admin] Enable or disable random pop-ins", parent=admin
    )

    @banter_group.command(name="status", description="[Admin] Show whether random pop-ins are on")
    async def banter_status(self, interaction: discord.Interaction) -> None:
        if not is_admin(interaction.user.id):
            await interaction.response.send_message("🚫 Admin only.", ephemeral=True)
            return

        from bananabot.banter_state import is_banter_enabled

        state = "✅ enabled" if is_banter_enabled() else "🚫 disabled"
        await interaction.response.send_message(f"Random pop-ins: {state}.", ephemeral=True)

    @banter_group.command(name="enable", description="[Admin] Let the bot pop into channels unprompted")
    async def banter_enable(self, interaction: discord.Interaction) -> None:
        await self._set_banter(interaction, True)

    @banter_group.command(name="disable", description="[Admin] Stop the bot popping into channels unprompted")
    async def banter_disable(self, interaction: discord.Interaction) -> None:
        await self._set_banter(interaction, False)

    async def _set_banter(self, interaction: discord.Interaction, enabled: bool) -> None:
        if not is_admin(interaction.user.id):
            await interaction.response.send_message("🚫 Admin only.", ephemeral=True)
            return

        from bananabot.banter_state import set_banter_enabled

        set_banter_enabled(enabled)

        verb = "Enabled" if enabled else "Disabled"
        log.info(f"🎭 Admin {interaction.user} {verb.lower()} random pop-ins.")
        await interaction.response.send_message(
            f"✅ {verb} random pop-ins.", ephemeral=True
        )

    # ── Lockdown ──────────────────────────────────────────────────────────
    #
    # The kill switch: cancels every request currently running, on every
    # channel, and refuses new ones until lifted. Unlike the toggles above
    # (banter, footer, tool families), engaging this one has to act on
    # in-flight state, not just future requests — so `enable` also walks
    # active_ops the same way /ftg cancels a single one.

    lockdown_group = app_commands.Group(
        name="lockdown", description="[Admin] Cancel everything and refuse new requests", parent=admin
    )

    @lockdown_group.command(name="status", description="[Admin] Show whether lockdown is engaged")
    async def lockdown_status(self, interaction: discord.Interaction) -> None:
        if not is_admin(interaction.user.id):
            await interaction.response.send_message("🚫 Admin only.", ephemeral=True)
            return

        from bananabot.lockdown_state import is_locked

        state = "🔒 engaged" if is_locked() else "🔓 lifted"
        await interaction.response.send_message(f"Lockdown: {state}.", ephemeral=True)

    @lockdown_group.command(name="enable", description="[Admin] Cancel all requests and block new ones")
    async def lockdown_enable(self, interaction: discord.Interaction) -> None:
        if not is_admin(interaction.user.id):
            await interaction.response.send_message("🚫 Admin only.", ephemeral=True)
            return
        await interaction.response.defer(ephemeral=True)

        from bananabot.generation import active_ops
        from bananabot.lockdown_state import set_locked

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
            f"{'s' if cancelled != 1 else ''}; new requests are refused until `/admin lockdown disable`.",
            ephemeral=True,
        )

    @lockdown_group.command(name="disable", description="[Admin] Allow requests again")
    async def lockdown_disable(self, interaction: discord.Interaction) -> None:
        if not is_admin(interaction.user.id):
            await interaction.response.send_message("🚫 Admin only.", ephemeral=True)
            return

        from bananabot.lockdown_state import set_locked

        set_locked(False)

        log.info(f"🔓 Admin {interaction.user} lifted lockdown.")
        await interaction.response.send_message("🔓 Lockdown lifted. Requests are accepted again.", ephemeral=True)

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
