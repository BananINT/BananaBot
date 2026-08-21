"""
cogs/reactions.py — 🍌 (banana), 📝 (notepad), and 🗑️ (delete) reaction handlers.
"""
from __future__ import annotations

import asyncio

import discord
from discord.ext import commands

from bananabot.attachments import download_image_as_base64
from bananabot.helpers import lms_error_msg
from bananabot.context import ChatMessage
from bananabot.generation import run_managed_request
from bananabot.rate_limiter import check_rate_limit, rate_limit_message
from bananabot.log import get_logger

log = get_logger(__name__)

BANANA = "🍌"
NOTEPAD = "📝"
DELETE = "🗑️"

# One reaction, one operation on one message, so each prompt is the whole
# instruction — neither of these paths carries a persona, a history or a tool.
BANANA_PROMPT = (
    "You are BananaBot, an unhinged banana. Roast the message with absurd "
    "banana-themed chaos. Start immediately, stay punchy, 3 sentences maximum. "
    "Never explain the joke. Same language as the message."
)

NOTEPAD_PROMPT = (
    "Give the core point of the message in 1-2 sentences, under 300 "
    "characters. Drop greetings and filler. Same language as the message."
)


class ReactionsCog(commands.Cog):
    def __init__(self, bot: commands.Bot) -> None:
        self.bot = bot

    @commands.Cog.listener()
    async def on_raw_reaction_add(self, payload: discord.RawReactionActionEvent) -> None:
        emoji = str(payload.emoji)
        if emoji not in (BANANA, NOTEPAD, DELETE):
            return

        # Ignore bot reactions
        if payload.user_id == self.bot.user.id:
            return

        channel = self.bot.get_channel(payload.channel_id)
        if channel is None:
            try:
                channel = await self.bot.fetch_channel(payload.channel_id)
            except Exception:
                return

        # Fetch the message that was reacted to
        try:
            message = await channel.fetch_message(payload.message_id)
        except Exception:
            return

        if emoji == DELETE:
            await self._handle_delete(channel, message)
            return

        # Ignore empty messages (no content, no embeds, no attachments)
        if not message.content.strip() and not message.embeds and not message.attachments:
            return

        # Banana reaction only applies to human messages
        if emoji == BANANA and message.author.bot:
            return

        # Check rate limit
        allowed, retry_after = await check_rate_limit(payload.user_id)
        if not allowed:
            # Send DM to user, fallback to temporary message reply in channel
            try:
                user = self.bot.get_user(payload.user_id) or await self.bot.fetch_user(payload.user_id)
                await user.send(rate_limit_message(retry_after))
            except Exception:
                try:
                    throttle_msg = await message.reply(rate_limit_message(retry_after))
                    await asyncio.sleep(5.0)
                    await throttle_msg.delete()
                except Exception:
                    pass
            return

        log.info(f"Reaction {emoji} from {payload.member or payload.user_id} on: {message.content[:50]}…")

        request_content = message.content if message.content else ""
        img_atts = [a for a in message.attachments if a.content_type and a.content_type.startswith("image/")]
        has_images = bool(img_atts)

        try:
            content_for_llm = request_content or ("(User sent an image with no text)" if has_images else "")
            user_msg = ChatMessage(role="user", content=content_for_llm)

            if has_images:
                results = await asyncio.gather(
                    *(download_image_as_base64(a) for a in img_atts),
                    return_exceptions=True,
                )
                user_msg.images = [r for r in results if isinstance(r, str)]
                if len(user_msg.images) < len(img_atts):
                    try:
                        await message.reply("⚠️ Some images failed to process, sending remaining content.")
                    except Exception:
                        pass

            requester_name = payload.member.display_name if payload.member else str(payload.user_id)
            if emoji == BANANA:
                await self._handle_banana(
                    message=message,
                    user_msg=user_msg,
                    has_images=has_images,
                    requester_id=payload.user_id,
                    requester_name=requester_name,
                )
            else:
                await self._handle_notepad(
                    message=message,
                    user_msg=user_msg,
                    has_images=has_images,
                    requester_id=payload.user_id,
                    requester_name=requester_name,
                )

        except Exception as err:
            log.error(f"Error in reaction handler: {err}")
            try:
                await message.reply(lms_error_msg(err))
            except Exception:
                pass

    # ── Delete 🗑️ ─────────────────────────────────────────────────────────────

    async def _handle_delete(
        self,
        channel: discord.abc.Messageable,
        message: discord.Message,
    ) -> None:
        """Let a user delete BananaBot's own DM messages by reacting 🗑️.

        Restricted to DMs and to bot-authored messages: a guild reaction
        could target someone else's message, or one only a moderator should
        be able to remove, and this listener carries no permission check
        beyond "it's a DM, so the only other party is the bot itself."
        """
        if not isinstance(channel, discord.DMChannel):
            return
        if not message.author.bot or message.author.id != self.bot.user.id:
            return

        try:
            await message.delete()
        except Exception as exc:
            log.warning(f"Could not delete message {message.id}: {exc}")

    # ── Banana 🍌 ─────────────────────────────────────────────────────────────

    async def _handle_banana(
        self,
        message: discord.Message,
        user_msg: ChatMessage,
        has_images: bool,
        requester_id: int,
        requester_name: str,
    ) -> None:
        # No custom callbacks: the default LiveView path handles the live
        # rendering, pagination, code-block squeezing and cancellation, same
        # as /ask and @mentions.
        await run_managed_request(
            bot=self.bot,
            target=message,
            system_prompt=BANANA_PROMPT,
            messages=[user_msg],
            extra_info=f"Reacted by {requester_name}",
            requester_id=requester_id,
            requester_name=requester_name,
        )

    # ── Notepad 📝 ────────────────────────────────────────────────────────────

    async def _handle_notepad(
        self,
        message: discord.Message,
        user_msg: ChatMessage,
        has_images: bool,
        requester_id: int,
        requester_name: str,
    ) -> None:
        # Was an embed capped at 1000 chars; now a plain reply through the
        # shared flow, with the title kept as a header line.
        await run_managed_request(
            bot=self.bot,
            target=message,
            system_prompt=NOTEPAD_PROMPT,
            messages=[user_msg],
            extra_info=f"Requested by {requester_name}",
            header="📝 **Message Summary**",
            requester_id=requester_id,
            requester_name=requester_name,
        )


async def setup(bot: commands.Bot) -> None:
    await bot.add_cog(ReactionsCog(bot))
