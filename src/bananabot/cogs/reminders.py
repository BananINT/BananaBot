"""
cogs/reminders.py — Discord's delivery for due reminders, and `/reminders`.

The clock itself is platform-neutral (bananabot.reminder_scheduler): it claims
what is due on the connected platforms and hands each reminder to that
platform's delivery. This cog registers Discord's: prompt the model afresh in
the channel the reminder was set in, with the person who asked pinged on the
message. Nothing about the original conversation is replayed — the note is the
whole of what carried over, which is also why the tool's description tells the
model to write the note in the user's own words.

The generation goes through `run_managed_request` like any other, with a
`ChannelTarget` standing in for the message or interaction there isn't one of.
That is not ceremony: it's what puts a reminder behind the same per-channel
lock as everything else (a local backend serves one request at a time, and a
reminder barging in mid-answer would queue behind it either way), what lets
`/ftg` cancel one, and what gives it tools — "remind me to check the weather"
is only useful if the reminder can go and look.

One failure mode is handled here rather than left to the generic path: **no
channel.** The bot may have been removed from the guild since. The note is
DMed verbatim — no model involved, because whatever the model would add, it
can't add it anywhere the person will see.
"""
from __future__ import annotations

import asyncio

import discord
from discord import app_commands
from discord.ext import commands

from bananabot import reminders, reminder_scheduler
from bananabot.cogs.ask import with_tool_guidance, system_block
from bananabot.context import ChatMessage
from bananabot.generation import run_managed_request
from bananabot.log import get_logger
from bananabot.platform.discord.reply import ChannelTarget, DiscordReplySink
from bananabot.tools import get_all_tools
from bananabot.platform.discord.adapter import discord_adapter_for
from bananabot.platform.model import make_id, native_int

log = get_logger(__name__)

# Kept importable from here for the callers that always took them from the cog.
POLL_SECONDS = reminder_scheduler.POLL_SECONDS
DELIVERY_RULES = reminder_scheduler.DELIVERY_RULES
_interval = reminder_scheduler.interval


class RemindersCog(commands.Cog):
    def __init__(self, bot: commands.Bot) -> None:
        self.bot = bot

    async def cog_load(self) -> None:
        reminder_scheduler.register_delivery("discord", self._deliver)

    async def cog_unload(self) -> None:
        reminder_scheduler.unregister_delivery("discord")

    # ── Delivery ──────────────────────────────────────────────────────────────

    async def _deliver(self, reminder: reminders.Reminder) -> None:
        """Prompt the model with one due reminder and let it write the message."""
        try:
            channel_native = native_int(reminder.channel_id)
            user_native = native_int(reminder.user_id)
        except ValueError as exc:
            log.error(f"Reminder #{reminder.id} has a non-Discord id ({exc}); not delivered.")
            return
        channel = self.bot.get_channel(channel_native)
        if channel is None:
            try:
                channel = await self.bot.fetch_channel(channel_native)
            except Exception as exc:
                log.warning(
                    f"Reminder #{reminder.id}: channel {channel_native} is "
                    f"unreachable ({exc}); falling back to a DM."
                )
                await self._deliver_by_dm(reminder)
                return

        prompt = reminder_scheduler.delivery_prompt(reminder)

        bot_name = self.bot.user.display_name
        active_tools = get_all_tools(adapter=discord_adapter_for(self.bot))
        from bananabot.persona_manager import resolve_persona

        channel_id = getattr(channel, "id", None)
        active_persona = resolve_persona(channel_id=channel_id).system_prompt
        system_prompt = with_tool_guidance(
            system_block(f"{active_persona}\n\n{DELIVERY_RULES}", bot_name), active_tools
        )

        log.info(f"Delivering reminder #{reminder.id} to #{getattr(channel, 'name', '?')}")
        try:
            await run_managed_request(
                sink=DiscordReplySink.from_target(self.bot, ChannelTarget(
                    channel=channel,
                    requester_id=user_native,
                    requester_name=reminder.user_name,
                )),
                system_prompt=system_prompt,
                messages=[ChatMessage(role="user", content=prompt)],
                # The ping, placed by the harness rather than by the model:
                # a mention has to be exactly `<@id>` to notify anyone, and a
                # model asked to write one produces the display name about as
                # often as it produces the id.
                header=f"⏰ <@{user_native}>",
                tools=active_tools,
            )
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            log.error(f"Reminder #{reminder.id} failed to deliver: {exc}")

    async def _deliver_by_dm(self, reminder: reminders.Reminder) -> None:
        """Last resort: the note itself, unembellished, straight to the user."""
        try:
            user_native = native_int(reminder.user_id)
            user = self.bot.get_user(user_native) or await self.bot.fetch_user(
                user_native
            )
            await user.send(f"⏰ **Reminder:** {reminder.note}")
        except Exception as exc:
            log.error(f"Reminder #{reminder.id} could not be delivered at all: {exc}")

    # ── /reminders ────────────────────────────────────────────────────────────
    #
    # Listing and cancelling are commands rather than tools on purpose: a tool
    # description is prompt on every request that offers tools, and this is
    # work a person does for themselves in two clicks. The model only ever
    # needs the one verb.

    reminders_group = app_commands.Group(
        name="reminders",
        description="See or cancel the reminders you've asked for",
        # Discord only reads contexts/installs on the top-level command, not on subcommands
        allowed_contexts=app_commands.AppCommandContext(guild=True, dm_channel=True, private_channel=True),
        allowed_installs=app_commands.AppInstallationType(guild=True, user=True),
    )

    @reminders_group.command(name="list", description="Show your pending reminders")
    async def list_cmd(self, interaction: discord.Interaction) -> None:
        pending = reminders.pending(user_id=make_id("discord", interaction.user.id))
        if not pending:
            await interaction.response.send_message(
                "You have no reminders pending.", ephemeral=True
            )
            return

        lines = []
        for r in pending:
            # Discord renders <t:…:R> in the reader's own timezone, which is
            # the only correct answer here: the bot's clock is the server's.
            line = f"`#{r.id}` <t:{int(r.due_at)}:R> — {r.note[:150]}"
            if r.repeats:
                line += f" · 🔁 every {_interval(r.repeat_minutes * 60)}"
            if r.channel_id != make_id("discord", interaction.channel_id):
                line += f" (in <#{r.channel_id.partition(':')[2]}>)"
            lines.append(line)
        await interaction.response.send_message(
            "⏰ **Your reminders**\n" + "\n".join(lines[:25]), ephemeral=True
        )

    @reminders_group.command(name="cancel", description="Cancel one of your reminders")
    @app_commands.describe(reminder_id="The id shown by /reminders list")
    async def cancel_cmd(self, interaction: discord.Interaction, reminder_id: int) -> None:
        # Scoped to the caller, so one person can't cancel another's — and a
        # miss says the same thing either way.
        if reminders.cancel(
            reminder_id, user_id=make_id("discord", interaction.user.id)
        ):
            await interaction.response.send_message(
                f"🗑️ Cancelled reminder `#{reminder_id}`.", ephemeral=True
            )
        else:
            await interaction.response.send_message(
                f"⚠️ You have no pending reminder `#{reminder_id}`.", ephemeral=True
            )


async def setup(bot: commands.Bot) -> None:
    await bot.add_cog(RemindersCog(bot))
