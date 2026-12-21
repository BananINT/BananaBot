"""
admin_panel.py — `/admin panel`: the few controls worth having in Discord.

Everything is configured on the web admin page (admin/web/). What stays here is
what you need from a phone when something goes wrong (lockdown, abort, leave
voice, the two switches that make the bot speak unprompted), and the way into
the web page: its address, token, port and on/off switch.

Ephemeral, and interaction_check refuses anyone but the admin who opened it.
"""
from __future__ import annotations

import time
from typing import Any

import discord

from bananabot import runtime_settings
from bananabot.admin import registry
from bananabot.helpers import BOT_IDENTITY_COLOR
from bananabot.log import get_logger

log = get_logger(__name__)

PANEL_TIMEOUT = 600.0
QUICK_SWITCHES = ("banter", "bot_replies")


def _status(bot: Any) -> str:
    from bananabot.generation import active_ops
    from bananabot.model_targets import targets
    from bananabot.voice_player import sessions

    lines = [
        f"**Model:** `{targets['chat'].active or 'none loaded'}`",
        f"**Replies in progress:** {len(active_ops)}",
    ]
    started = getattr(bot, "start_time", None)
    if isinstance(started, (int, float)):
        minutes = int(time.time() - started) // 60
        lines.append(f"**Up for:** {minutes // 60}h {minutes % 60}m")
    voice = sessions(bot) if bot is not None else []
    if voice:
        lines.append("**Voice:** " + ", ".join(f"{v.guild} › {v.channel}" for v in voice[:5]))
    return "\n".join(lines)


class AdminPanelView(discord.ui.LayoutView):
    def __init__(self, admin_id: int, bot: Any = None) -> None:
        super().__init__(timeout=PANEL_TIMEOUT)
        self.admin_id = admin_id
        self.bot = bot
        self.message: discord.InteractionMessage | None = None
        self._build()

    def _build(self) -> None:
        self.clear_items()
        self.add_item(discord.ui.Container(
            discord.ui.TextDisplay("## 🍌 BananaBot — Admin"),
            discord.ui.TextDisplay(_status(self.bot)),
            discord.ui.Separator(),
            discord.ui.ActionRow(_LockdownButton(), _AbortButton(), _LeaveVoiceButton()),
            discord.ui.ActionRow(*(_SwitchButton(key) for key in QUICK_SWITCHES)),
            discord.ui.Separator(),
            discord.ui.TextDisplay(
                "Models, providers, tools, personas and every other setting are on the web admin page."
            ),
            discord.ui.ActionRow(_WebAdminButton()),
            accent_colour=discord.Colour(BOT_IDENTITY_COLOR),
        ))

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
        self._build()
        if interaction.response.is_done():
            await interaction.edit_original_response(view=self)
        else:
            await interaction.response.edit_message(view=self)


class _LockdownButton(discord.ui.Button):
    def __init__(self) -> None:
        locked = registry.is_locked()
        super().__init__(
            label="Lift lockdown" if locked else "Lockdown",
            style=discord.ButtonStyle.success if locked else discord.ButtonStyle.danger,
        )

    async def callback(self, interaction: discord.Interaction) -> None:
        if registry.is_locked():
            registry.lift_lockdown()
        else:
            await interaction.response.defer()
            await registry.engage_lockdown(interaction.user.id, interaction.user.display_name)
        await self.view.refresh(interaction)


class _AbortButton(discord.ui.Button):
    def __init__(self) -> None:
        super().__init__(label="Abort all replies", style=discord.ButtonStyle.danger)

    async def callback(self, interaction: discord.Interaction) -> None:
        await interaction.response.defer()
        cancelled = await registry.cancel_all(interaction.user.id, interaction.user.display_name)
        log.info(f"🛑 Admin {interaction.user} cancelled {cancelled} operation(s) via panel.")
        await self.view.refresh(interaction)


class _LeaveVoiceButton(discord.ui.Button):
    def __init__(self) -> None:
        super().__init__(label="Leave all voice", style=discord.ButtonStyle.danger)

    async def callback(self, interaction: discord.Interaction) -> None:
        from bananabot.voice_player import leave_all

        await interaction.response.defer()
        left = await leave_all(interaction.client)
        log.info(f"🔇 Admin {interaction.user} left {left} voice channel(s) via panel.")
        await self.view.refresh(interaction)


class _SwitchButton(discord.ui.Button):
    def __init__(self, key: str) -> None:
        self.switch = registry.find_switch(key)
        on = self.switch.getter()
        super().__init__(
            label=f"{self.switch.label}: {'on' if on else 'off'}",
            style=discord.ButtonStyle.success if on else discord.ButtonStyle.secondary,
        )

    async def callback(self, interaction: discord.Interaction) -> None:
        self.switch.setter(not self.switch.getter())
        await self.view.refresh(interaction)


async def send_panel(interaction: discord.Interaction) -> None:
    view = AdminPanelView(interaction.user.id, bot=interaction.client)
    await interaction.response.send_message(view=view, ephemeral=True)
    view.message = await interaction.original_response()


# ── Web admin access ──────────────────────────────────────────────────────────

class _WebAdminButton(discord.ui.Button):
    def __init__(self) -> None:
        super().__init__(label="🌐 Web admin", style=discord.ButtonStyle.secondary)

    async def callback(self, interaction: discord.Interaction) -> None:
        # Always ephemeral: the message carries the login token, which must
        # reach only the admin who asked and never a channel anyone can read.
        view = _WebAdminView(interaction.user.id)
        await interaction.response.send_message(view.render(), view=view, ephemeral=True)


class _WebAdminView(discord.ui.View):
    """The web admin page's address and login token, with its controls.

    Separate from the main panel (and ephemeral) so the token is shown only
    on request; it is never written to logs or to the panel's shared message.
    """

    def __init__(self, admin_id: int) -> None:
        super().__init__(timeout=300)
        self.admin_id = admin_id
        self._sync_buttons()

    def render(self) -> str:
        from bananabot.admin import web_settings

        state = "🟢 on" if web_settings.is_enabled() else "⚪ off"
        port = web_settings.port()
        warning = web_settings.port_warning()
        return (
            f"### 🌐 Web admin — {state}\n"
            + (f"⚠️ **{warning}**\n" if warning else "")
            + f"Open `http://<this machine's address>:{port}` from a device on your network "
            f"(`http://127.0.0.1:{port}` on the machine itself), then sign in with this token:\n"
            f"||`{web_settings.get_token()}`||\n"
            "-# From a terminal: `docker compose exec -u bananabot bananabot python -m bananabot.admin`.\n"
            "-# Plain HTTP, so only use it on a network you trust. In Docker the port is "
            "published by compose.yaml (8090 by default); if you change the port here, change "
            "the mapping there too. Regenerating the token signs every browser out."
        )

    def _sync_buttons(self) -> None:
        from bananabot.admin import web_settings

        self.toggle.label = "Turn off" if web_settings.is_enabled() else "Turn on"

    async def interaction_check(self, interaction: discord.Interaction) -> bool:
        if interaction.user.id != self.admin_id:
            await interaction.response.send_message("🚫 This isn't yours.", ephemeral=True)
            return False
        return True

    async def _redraw(self, interaction: discord.Interaction) -> None:
        self._sync_buttons()
        await interaction.response.edit_message(content=self.render(), view=self)

    @discord.ui.button(label="Turn off", style=discord.ButtonStyle.secondary)
    async def toggle(self, interaction: discord.Interaction, button: discord.ui.Button) -> None:
        from bananabot.admin import web_settings

        web_settings.set_enabled(not web_settings.is_enabled())
        await self._redraw(interaction)

    @discord.ui.button(label="Regenerate token", style=discord.ButtonStyle.danger)
    async def regenerate(self, interaction: discord.Interaction, button: discord.ui.Button) -> None:
        from bananabot.admin import web_settings

        web_settings.regenerate_token()
        await self._redraw(interaction)

    @discord.ui.button(label="Port…", style=discord.ButtonStyle.secondary)
    async def set_port(self, interaction: discord.Interaction, button: discord.ui.Button) -> None:
        await interaction.response.send_modal(_WebPortModal(self))


class _WebPortModal(discord.ui.Modal):
    def __init__(self, parent: _WebAdminView) -> None:
        super().__init__(title="Web admin port")
        self.parent = parent
        setting = runtime_settings.SETTINGS["web_admin_port"]
        self.port_input = discord.ui.TextInput(
            label=f"Port ({int(setting.minimum)}-{int(setting.maximum)}, 'default' to reset)",
            default=str(runtime_settings.current("web_admin_port")),
            max_length=10,
        )
        self.add_item(self.port_input)

    async def on_submit(self, interaction: discord.Interaction) -> None:
        from bananabot.admin import web_settings

        if err := runtime_settings.set_setting("web_admin_port", self.port_input.value):
            await interaction.response.send_message(f"⚠️ {err}", ephemeral=True)
            return
        web_settings.notify_changed()
        await self.parent._redraw(interaction)
