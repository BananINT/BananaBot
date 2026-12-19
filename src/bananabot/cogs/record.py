"""
cogs/record.py — feeds the message record (platform/record.py) from the gateway.

Every message is recorded as it arrives, our own and other bots' included.
Edits and deletions arrive as *raw* events so they fire for messages discord.py
never cached; that is also what captures the final text of a reply we streamed
(sent as a placeholder, edited as it grows). Nothing here may raise into the
gateway or slow anything down: the record is a convenience, never a dependency.
"""
from __future__ import annotations

import asyncio

import discord
from discord.ext import commands, tasks

from bananabot.log import get_logger
from bananabot.platform import record
from bananabot.platform.discord.convert import to_message
from bananabot.platform.model import make_id

log = get_logger(__name__)

PLATFORM = "discord"


# How often old messages are deleted even when nothing new is recorded.
SWEEP_HOURS = 1


class RecordCog(commands.Cog):
    def __init__(self, bot: commands.Bot) -> None:
        self.bot = bot

    async def cog_load(self) -> None:
        self._sweep.start()

    async def cog_unload(self) -> None:
        self._sweep.cancel()
        await asyncio.to_thread(record.close)

    @tasks.loop(hours=SWEEP_HOURS)
    async def _sweep(self) -> None:
        # Runs with recording off too: turning it off must not keep what was
        # already stored past its retention.
        removed = await record.sweep()
        if removed:
            log.info(f"Message record: removed {removed} message(s) past retention.")

    def _bot_id(self) -> int | None:
        user = getattr(self.bot, "user", None)
        return getattr(user, "id", None)

    @commands.Cog.listener()
    async def on_message(self, message: discord.Message) -> None:
        if not record.enabled():
            return
        try:
            await record.record(to_message(message, bot_id=self._bot_id()))
        except Exception as exc:
            log.debug(f"Could not record message {getattr(message, 'id', '?')}: {exc}")

    @commands.Cog.listener()
    async def on_raw_message_edit(self, payload: discord.RawMessageUpdateEvent) -> None:
        if not record.enabled():
            return
        try:
            conversation_id = make_id(PLATFORM, payload.channel_id)
            message = getattr(payload, "message", None)
            if message is not None:
                neutral = to_message(message, bot_id=self._bot_id())
                await record.mark_edited(
                    conversation_id, neutral.id, neutral.text, neutral.extras
                )
                return
            # No message object: the gateway payload carries raw content only
            # (mentions unresolved), and nothing about embeds we can trust.
            content = (getattr(payload, "data", None) or {}).get("content")
            if content is not None:
                await record.mark_edited(
                    conversation_id, make_id(PLATFORM, payload.message_id), content
                )
        except Exception as exc:
            log.debug(f"Could not record an edit: {exc}")

    @commands.Cog.listener()
    async def on_raw_message_delete(self, payload: discord.RawMessageDeleteEvent) -> None:
        try:
            await record.mark_deleted(
                make_id(PLATFORM, payload.channel_id),
                make_id(PLATFORM, payload.message_id),
            )
        except Exception as exc:
            log.debug(f"Could not record a deletion: {exc}")

    @commands.Cog.listener()
    async def on_raw_bulk_message_delete(
        self, payload: discord.RawBulkMessageDeleteEvent
    ) -> None:
        try:
            await record.mark_bulk_deleted(
                make_id(PLATFORM, payload.channel_id),
                [make_id(PLATFORM, i) for i in payload.message_ids],
            )
        except Exception as exc:
            log.debug(f"Could not record a bulk deletion: {exc}")


async def setup(bot: commands.Bot) -> None:
    await bot.add_cog(RecordCog(bot))
