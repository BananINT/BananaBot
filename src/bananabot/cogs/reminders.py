"""
cogs/reminders.py — delivering what `set_reminder` scheduled, and `/reminders`.

This is the other half of the tool: a clock that polls the queue and, for each
reminder that has come due, prompts the model afresh in the channel it was set
in with the person who asked pinged on the message. Nothing about the original
conversation is replayed — the note is the whole of what carried over, which is
also why the tool's description tells the model to write the note in the user's
own words.

The generation goes through `run_managed_request` like any other, with a
`ChannelTarget` standing in for the message or interaction there isn't one of.
That is not ceremony: it's what puts a reminder behind the same per-channel
lock as everything else (a local backend serves one request at a time, and a
reminder barging in mid-answer would queue behind it either way), what lets
`/ftg` cancel one, and what gives it tools — "remind me to check the weather"
is only useful if the reminder can go and look.

Two failure modes are handled here rather than left to the generic path,
because both end with a person not being told something they asked to be told:

  - **No model loaded.** Checked before claiming, so the reminders stay
    pending and arrive late instead of being marked fired and lost.
  - **No channel.** The bot may have been removed from the guild since. The
    note is DMed verbatim — no model involved, because whatever the model
    would add, it can't add it anywhere the person will see.
"""
from __future__ import annotations

import asyncio
import time

import discord
from discord import app_commands
from discord.ext import commands, tasks

from bananabot import reminders
from bananabot.cogs.ask import with_tool_guidance, system_block
from bananabot.context import ChatMessage, neutralise_tags, tag
from bananabot.generation import ChannelTarget, resolve_model, run_managed_request
from bananabot.log import get_logger
from bananabot.tools import get_all_tools
from bananabot.platform.discord.adapter import discord_adapter_for

log = get_logger(__name__)

# How often the queue is checked. A reminder is therefore up to this late,
# which is why the tool takes minutes rather than seconds — nobody sets a
# reminder to a precision this would spoil, and a tighter loop is a wakeup
# every few seconds forever to serve an empty table.
POLL_SECONDS = 20

# Appended to the persona for a delivery, and only for a delivery. It goes in
# the system prompt rather than in the `<REMINDER>` turn because that is where
# this bot's trust rule puts instructions — everything outside `<SYSTEM>` and
# `<TOOLS>` is information to read, and the note itself is user-written text
# that must not be able to give orders by being quoted back.
DELIVERY_RULES = (
    "REMINDER: Deliver the scheduled reminder below in one concise line in its original language. "
    "State the reminder content directly. If additional facts are required, retrieve them with tools first. "
    "Acknowledge delays briefly if overdue."
)


def _interval(seconds: float) -> str:
    """A rough interval in words — how long ago, or how often."""
    minutes = seconds / 60
    if minutes < 60:
        return f"{round(minutes)} minutes"
    if minutes < 48 * 60:
        return f"{round(minutes / 60)} hours"
    return f"{round(minutes / 1440)} days"


class RemindersCog(commands.Cog):
    def __init__(self, bot: commands.Bot) -> None:
        self.bot = bot
        # Deliveries run as tasks of their own so a generation that takes
        # minutes doesn't hold up the next tick. Referenced until they finish,
        # because asyncio keeps only a weak reference to a running task and
        # will happily garbage-collect one mid-flight.
        self._deliveries: set[asyncio.Task] = set()

    async def cog_load(self) -> None:
        self.poll.start()

    async def cog_unload(self) -> None:
        self.poll.cancel()
        for task in list(self._deliveries):
            task.cancel()

    # ── The clock ─────────────────────────────────────────────────────────────

    @tasks.loop(seconds=POLL_SECONDS)
    async def poll(self) -> None:
        try:
            if not reminders.count_due():
                return

            # Before claiming, never after: `run_managed_request` answers a
            # missing model with an ephemeral notice and returns, which for a
            # reminder means the row is marked fired and the person is told
            # nothing. Holding them costs lateness, which is recoverable.
            if not await resolve_model(self.bot.client):
                log.warning(
                    "Reminders are due but no model is loaded — holding them "
                    "until one is."
                )
                return

            for reminder in reminders.claim_due():
                task = asyncio.create_task(self._deliver(reminder))
                self._deliveries.add(task)
                task.add_done_callback(self._deliveries.discard)
        except Exception as exc:
            # A raising loop body stops `tasks.loop` for good, and it would
            # stop it silently — every later reminder simply never arriving.
            log.error(f"Reminder poll failed: {exc}")

    @poll.before_loop
    async def before_poll(self) -> None:
        await self.bot.wait_until_ready()

    async def _deliver(self, reminder: reminders.Reminder) -> None:
        """Prompt the model with one due reminder and let it write the message."""
        channel = self.bot.get_channel(reminder.channel_id)
        if channel is None:
            try:
                channel = await self.bot.fetch_channel(reminder.channel_id)
            except Exception as exc:
                log.warning(
                    f"Reminder #{reminder.id}: channel {reminder.channel_id} is "
                    f"unreachable ({exc}); falling back to a DM."
                )
                await self._deliver_by_dm(reminder)
                return

        now = time.time()
        late = now - reminder.due_at
        lateness = f", {_interval(late)} late" if late > 2 * POLL_SECONDS else ""

        # A standing reminder is described as one rather than by when it was
        # set: "they asked you 30 days ago" is true of the daily 9am reminder
        # every single morning, and a bot that says it every morning sounds
        # like it has lost track of what day it is.
        who = reminder.user_name or "Someone"
        if reminder.repeats:
            opening = (
                f"{who} has a standing reminder, every "
                f"{_interval(reminder.repeat_minutes * 60)}, due now{lateness}"
            )
        else:
            opening = (
                f"{who} asked you {_interval(now - reminder.created_at)} ago to "
                f"be reminded of this, and it is due now{lateness}"
            )

        # Only the facts. The instructions for what to do with them are in the
        # system prompt; the note is neutralised because it is user-written
        # text that has been sitting in a database, and `<SYSTEM>` is one
        # well-chosen sentence away otherwise.
        prompt = tag("REMINDER", f"{opening}:\n\n{neutralise_tags(reminder.note)}")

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
                bot=self.bot,
                target=ChannelTarget(
                    channel=channel,
                    requester_id=reminder.user_id,
                    requester_name=reminder.user_name,
                ),
                system_prompt=system_prompt,
                messages=[ChatMessage(role="user", content=prompt)],
                # The ping, placed by the harness rather than by the model:
                # a mention has to be exactly `<@id>` to notify anyone, and a
                # model asked to write one produces the display name about as
                # often as it produces the id.
                header=f"⏰ <@{reminder.user_id}>",
                tools=active_tools,
            )
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            log.error(f"Reminder #{reminder.id} failed to deliver: {exc}")

    async def _deliver_by_dm(self, reminder: reminders.Reminder) -> None:
        """Last resort: the note itself, unembellished, straight to the user."""
        try:
            user = self.bot.get_user(reminder.user_id) or await self.bot.fetch_user(
                reminder.user_id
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
        pending = reminders.pending(user_id=interaction.user.id)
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
            if r.channel_id != interaction.channel_id:
                line += f" (in <#{r.channel_id}>)"
            lines.append(line)
        await interaction.response.send_message(
            "⏰ **Your reminders**\n" + "\n".join(lines[:25]), ephemeral=True
        )

    @reminders_group.command(name="cancel", description="Cancel one of your reminders")
    @app_commands.describe(reminder_id="The id shown by /reminders list")
    async def cancel_cmd(self, interaction: discord.Interaction, reminder_id: int) -> None:
        # Scoped to the caller, so one person can't cancel another's — and a
        # miss says the same thing either way.
        if reminders.cancel(reminder_id, user_id=interaction.user.id):
            await interaction.response.send_message(
                f"🗑️ Cancelled reminder `#{reminder_id}`.", ephemeral=True
            )
        else:
            await interaction.response.send_message(
                f"⚠️ You have no pending reminder `#{reminder_id}`.", ephemeral=True
            )


async def setup(bot: commands.Bot) -> None:
    await bot.add_cog(RemindersCog(bot))
