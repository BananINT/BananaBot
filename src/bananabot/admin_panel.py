"""
admin_panel.py — the interactive replacement for /admin set, /admin mcp set,
and /admin tools set.

Built on Components V2 (discord.ui.LayoutView/Container) rather than an
embed + a View: a classic embed is pure text and a View's buttons/selects
always render as a separate block below the whole embed, so making each half
self-explanatory on its own meant writing every piece of state twice — once
in an embed field, once on the control that changes it. Everything here
carries its own state instead: the three toggles are one row of buttons
whose own label and color say what they're set to, the tool-family/MCP
selects show their state as pre-checked options, and the settings modals
prefill each field with its current value — nothing is printed twice.

One view, rebuilt fresh after every interaction — the container is just a
render of whatever footer_state / banter_state / lockdown_state /
tools.families / mcp_client / runtime_settings currently hold, never state
carried on the view itself. That way the panel can't drift from what a
second open panel, or a concurrent request, changed underneath it.

Ephemeral and admin-gated: interaction_check refuses anyone but the admin
who opened it, the same rule every /admin command already enforces.
"""
from __future__ import annotations

import discord

from bananabot import runtime_settings
from bananabot.helpers import BOT_IDENTITY_COLOR
from bananabot.log import get_logger

log = get_logger(__name__)

PANEL_TIMEOUT = 600.0  # 10 idle minutes — long enough for one admin session
# Same value as every other bot-identity embed (see helpers.py's "Embed
# conventions" section) — Components V2's accent_colour instead of a classic
# Embed's color=, but the same idea.
ACCENT_COLOUR = discord.Colour(BOT_IDENTITY_COLOR)


def _build_container() -> discord.ui.Container:
    from bananabot.tools import TOOL_FAMILIES
    from bananabot.mcp_client import list_mcp_servers

    container = discord.ui.Container(accent_colour=ACCENT_COLOUR)
    container.add_item(discord.ui.TextDisplay("## 🍌 BananaBot — Admin Panel"))
    container.add_item(discord.ui.Separator())

    container.add_item(discord.ui.TextDisplay("**Toggles**"))
    container.add_item(
        discord.ui.ActionRow(
            _ToggleButton("footer"), _ToggleButton("banter"), _ToggleButton("lockdown")
        )
    )

    container.add_item(discord.ui.Separator())
    container.add_item(discord.ui.TextDisplay("**Tool families**"))
    container.add_item(discord.ui.ActionRow(_FamilySelect(TOOL_FAMILIES)))

    servers = list_mcp_servers()
    if servers:
        container.add_item(discord.ui.Separator())
        container.add_item(discord.ui.TextDisplay("**MCP servers**"))
        container.add_item(discord.ui.ActionRow(_McpSelect(servers)))

    container.add_item(discord.ui.Separator())
    container.add_item(discord.ui.TextDisplay("**Settings**"))
    container.add_item(
        discord.ui.ActionRow(
            _SettingsButton(
                "Timeouts & limits",
                [
                    "stream_idle_timeout_seconds",
                    "tool_timeout_seconds",
                    "rate_limit_requests",
                    "rate_limit_window_seconds",
                    "context_length",
                ],
            ),
            _SettingsButton(
                "Behaviour",
                [
                    "squeeze_code_chars",
                    "scrollback_blob_messages",
                    "banter_chance",
                    "banter_min_messages",
                    "banter_cooldown_seconds",
                ],
            ),
        )
    )

    container.add_item(
        discord.ui.TextDisplay(
            "-# Only you can see or use this panel · times out after 10 idle minutes"
        )
    )
    return container


class AdminPanelView(discord.ui.LayoutView):
    def __init__(self, admin_id: int):
        super().__init__(timeout=PANEL_TIMEOUT)
        self.admin_id = admin_id
        self.message: discord.Message | discord.InteractionMessage | None = None
        self.add_item(_build_container())

    async def interaction_check(self, interaction: discord.Interaction) -> bool:
        if interaction.user.id != self.admin_id:
            await interaction.response.send_message("🚫 This panel isn't yours.", ephemeral=True)
            return False
        return True

    async def on_timeout(self) -> None:
        for item in self.walk_children():
            if hasattr(item, "disabled"):
                item.disabled = True
        if self.message is not None:
            try:
                await self.message.edit(view=self)
            except discord.HTTPException:
                pass

    async def refresh(self, interaction: discord.Interaction) -> None:
        self.clear_items()
        self.add_item(_build_container())
        if interaction.response.is_done():
            await interaction.edit_original_response(view=self)
        else:
            await interaction.response.edit_message(view=self)


class _ToggleButton(discord.ui.Button):
    """Label spells out the state (color alone isn't reliably readable — not
    every client renders button colors distinctly), the same way for all
    three: lit (success) when on, secondary when off. Lockdown is the one
    exception, danger rather than success when engaged, since that state is
    the one worth a second glance rather than a reassuring green."""

    def __init__(self, setting: str):
        self.setting = setting
        label, style = self._state()
        super().__init__(label=label, style=style)

    def _state(self) -> tuple[str, discord.ButtonStyle]:
        if self.setting == "footer":
            from bananabot.footer_state import is_footer_enabled

            on = is_footer_enabled()
            return (
                f"Footer: {'On' if on else 'Off'}",
                discord.ButtonStyle.success if on else discord.ButtonStyle.secondary,
            )
        if self.setting == "banter":
            from bananabot.banter_state import is_banter_enabled

            on = is_banter_enabled()
            return (
                f"Banter: {'On' if on else 'Off'}",
                discord.ButtonStyle.success if on else discord.ButtonStyle.secondary,
            )
        from bananabot.lockdown_state import is_locked

        locked = is_locked()
        return (
            f"Lockdown: {'Engaged' if locked else 'Lifted'}",
            discord.ButtonStyle.danger if locked else discord.ButtonStyle.secondary,
        )

    async def callback(self, interaction: discord.Interaction) -> None:
        view: AdminPanelView = self.view  # type: ignore[assignment]

        if self.setting == "footer":
            from bananabot.footer_state import is_footer_enabled, set_footer_enabled

            set_footer_enabled(not is_footer_enabled())
            log.info(f"📝 Admin {interaction.user} toggled the attribution footer via panel.")
        elif self.setting == "banter":
            from bananabot.banter_state import is_banter_enabled, set_banter_enabled

            set_banter_enabled(not is_banter_enabled())
            log.info(f"🎭 Admin {interaction.user} toggled random pop-ins via panel.")
        else:
            await self._toggle_lockdown(interaction)

        await view.refresh(interaction)

    async def _toggle_lockdown(self, interaction: discord.Interaction) -> None:
        from bananabot.lockdown_state import is_locked, set_locked

        if is_locked():
            set_locked(False)
            log.info(f"🔓 Admin {interaction.user} lifted lockdown via panel.")
            return

        # Engaging has to act on in-flight state too — walk active_ops the
        # same way /ftg cancels a single one — which can take a moment, so
        # defer first rather than risk the interaction expiring unanswered.
        await interaction.response.defer()

        from bananabot.generation import active_ops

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

        log.info(
            f"🔒 Admin {interaction.user} engaged lockdown via panel, "
            f"cancelling {cancelled} operation(s)."
        )


class _FamilySelect(discord.ui.Select):
    def __init__(self, families: dict):
        from bananabot.tools.families import list_families

        infos = list_families(families)
        super().__init__(
            placeholder="Select the enabled families",
            min_values=0,
            max_values=len(infos),
            options=[
                discord.SelectOption(
                    label=f"{f.name} ({f.tool_count})", value=f.name, default=f.enabled
                )
                for f in infos
            ],
        )

    async def callback(self, interaction: discord.Interaction) -> None:
        from bananabot.tools import TOOL_FAMILIES
        from bananabot.tools.families import set_family_enabled

        selected = set(self.values)
        for name in TOOL_FAMILIES:
            set_family_enabled(name, name in selected)

        log.info(f"🧰 Admin {interaction.user} set tool families via panel: {sorted(selected)}")
        view: AdminPanelView = self.view  # type: ignore[assignment]
        await view.refresh(interaction)


class _McpSelect(discord.ui.Select):
    def __init__(self, servers: list):
        super().__init__(
            placeholder="Select the servers enabled by default",
            min_values=0,
            max_values=len(servers),
            options=[
                discord.SelectOption(
                    label=f"{s.name}{' (admin-only)' if s.admin_only else ''} ({s.tool_count})",
                    value=s.name,
                    default=s.enabled,
                )
                for s in servers
            ],
        )

    async def callback(self, interaction: discord.Interaction) -> None:
        from bananabot.mcp_client import list_mcp_servers, set_mcp_server_enabled

        selected = set(self.values)
        for s in list_mcp_servers():
            set_mcp_server_enabled(s.name, s.name in selected)

        log.info(f"🔌 Admin {interaction.user} set MCP servers via panel: {sorted(selected)}")
        view: AdminPanelView = self.view  # type: ignore[assignment]
        await view.refresh(interaction)


class _SettingsButton(discord.ui.Button):
    def __init__(self, label: str, keys: list[str]):
        super().__init__(label=label, style=discord.ButtonStyle.primary)
        self.keys = keys

    async def callback(self, interaction: discord.Interaction) -> None:
        await interaction.response.send_modal(_SettingsModal(self.keys, self.view))  # type: ignore[arg-type]


class _SettingsModal(discord.ui.Modal):
    def __init__(self, keys: list[str], panel_view: AdminPanelView):
        super().__init__(title="Edit settings")
        self.keys = keys
        self.panel_view = panel_view
        self.inputs: dict[str, discord.ui.TextInput] = {}
        for key in keys:
            setting = runtime_settings.SETTINGS[key]
            field = discord.ui.TextInput(
                label=setting.label,
                default=str(runtime_settings.current(key)),
                required=True,
                max_length=20,
            )
            self.inputs[key] = field
            self.add_item(field)

    async def on_submit(self, interaction: discord.Interaction) -> None:
        errors = [
            err
            for key, field in self.inputs.items()
            if (err := runtime_settings.set_setting(key, field.value.strip()))
        ]

        if errors:
            await interaction.response.send_message(
                "\n".join(f"⚠️ {e}" for e in errors), ephemeral=True
            )
            return

        await self.panel_view.refresh(interaction)


async def send_panel(interaction: discord.Interaction) -> None:
    view = AdminPanelView(interaction.user.id)
    await interaction.response.send_message(view=view, ephemeral=True)
    view.message = await interaction.original_response()
