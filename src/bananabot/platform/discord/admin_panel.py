"""
admin_panel.py — `/admin panel`: the few controls worth having in Discord.

Everything is configured on the web admin page (admin/web/). What stays here is
what you need from a phone when something goes wrong (lockdown, abort, leave
voice, the two switches that make the bot speak unprompted).

Ephemeral, and interaction_check refuses anyone but the admin who opened it.
"""
from __future__ import annotations

import time

import discord

from bananabot.admin import registry, web_settings
from bananabot.platform.discord.embed_style import BOT_IDENTITY_COLOR
from bananabot.log import get_logger

log = get_logger(__name__)

PANEL_TIMEOUT = 600.0
QUICK_SWITCHES = ("banter", "bot_replies")


def _status(bot: discord.Client | None) -> str:
    from bananabot.pipeline.generation import active_ops
    from bananabot.models.model_targets import targets
    from bananabot.platform.discord.voice.voice_player import sessions

    lines = [
        f"**Model:** `{targets['chat'].active or 'automatic'}`",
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
    def __init__(self, admin_id: int, bot: discord.Client | None = None) -> None:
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
                "Everything else is on the dashboard: "
                f"`http://<the address of the bot's machine>:{web_settings.port()}`"
            ),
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
        await interaction.response.defer()
        try:
            if registry.is_locked():
                registry.lift_lockdown()
            else:
                await registry.engage_lockdown(interaction.user.id, interaction.user.display_name)
        except ValueError as exc:
            await interaction.followup.send(f"⚠️ Lockdown: {exc}", ephemeral=True)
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
        from bananabot.platform.discord.voice.voice_player import leave_all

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
        try:
            self.switch.setter(not self.switch.getter())
        except ValueError as exc:
            await interaction.response.send_message(f"⚠️ {self.switch.label}: {exc}", ephemeral=True)
            return
        await self.view.refresh(interaction)


async def send_panel(interaction: discord.Interaction) -> None:
    view = AdminPanelView(interaction.user.id, bot=interaction.client)
    await interaction.response.send_message(view=view, ephemeral=True)
    view.message = await interaction.original_response()
