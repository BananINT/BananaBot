"""
cogs/reactions.py — 🍌 (banana) and 📝 (notepad) reaction handlers.
"""
from __future__ import annotations

import asyncio

import discord
from discord.ext import commands

from bananabot.config import config
from bananabot.helpers import (
    download_image_as_base64,
    ensure_closed_markdown,
    get_message_footer,
    get_footer_text,
    is_abort_error,
    lms_error_msg,
    split_message,
)
from bananabot.lms import ActiveOp, LmsMessage, active_ops, generate_response
from bananabot.cogs.ftg import FtgCog
from bananabot.rate_limiter import check_rate_limit, rate_limit_message
from bananabot.log import get_logger

log = get_logger(__name__)

BANANA = "🍌"
NOTEPAD = "📝"


class ReactionsCog(commands.Cog):
    def __init__(self, bot: commands.Bot) -> None:
        self.bot = bot

    @commands.Cog.listener()
    async def on_raw_reaction_add(self, payload: discord.RawReactionActionEvent) -> None:
        emoji = str(payload.emoji)
        if emoji not in (BANANA, NOTEPAD):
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

        channel_id = channel.id
        if channel_id in active_ops:
            return  # Silently skip when busy

        log.info(f"Reaction {emoji} from {payload.member or payload.user_id} on: {message.content[:50]}…")

        # Truncate content
        request_content = message.content[:1000] if message.content else ""
        img_atts = [a for a in message.attachments if a.content_type and a.content_type.startswith("image/")]
        has_images = bool(img_atts)

        op = ActiveOp(
            requester_id=payload.user_id,
            requester_name=(payload.member.display_name if payload.member else str(payload.user_id)),
        )
        active_ops[channel_id] = op

        typing_task = asyncio.create_task(self._keep_typing(channel))
        sent_message: discord.Message | None = None

        try:
            content_for_llm = request_content or ("(User sent an image with no text)" if has_images else "")
            user_msg = LmsMessage(role="user", content=content_for_llm)

            if has_images:
                results = await asyncio.gather(
                    *(download_image_as_base64(a.url) for a in img_atts),
                    return_exceptions=True,
                )
                user_msg.images = [r for r in results if isinstance(r, str)]

            if emoji == BANANA:
                await self._handle_banana(
                    message=message,
                    user_msg=user_msg,
                    has_images=has_images,
                    payload=payload,
                    channel_id=channel_id,
                    op=op,
                )
            else:
                await self._handle_notepad(
                    message=message,
                    user_msg=user_msg,
                    has_images=has_images,
                    payload=payload,
                    channel_id=channel_id,
                    op=op,
                )

        except Exception as err:
            if is_abort_error(err) and op.aborted_by_id:
                ftg: FtgCog | None = self.bot.cogs.get("FtgCog")  # type: ignore[assignment]
                if ftg:
                    await ftg.send_cancellation_dms(op, channel)
            else:
                log.error(f"Error in reaction handler: {err}")
                try:
                    await message.reply(lms_error_msg(err))
                except Exception:
                    pass
        finally:
            active_ops.pop(channel_id, None)
            typing_task.cancel()

    # ── Banana 🍌 ─────────────────────────────────────────────────────────────

    async def _handle_banana(
        self,
        message: discord.Message,
        user_msg: LmsMessage,
        has_images: bool,
        payload: discord.RawReactionActionEvent,
        channel_id: int,
        op: ActiveOp,
    ) -> None:
        sent_message: discord.Message | None = None
        send_lock = asyncio.Lock()

        async def on_update(partial: str, model: str) -> None:
            nonlocal sent_message
            if not partial.strip():
                return
            text = partial[:1950]
            async with send_lock:
                if sent_message is None:
                    sent_message = await message.reply(text)
                else:
                    await sent_message.edit(content=text)

        requester_name = op.requester_name
        reply, model, used_vision = await generate_response(
            system_prompt=config.banana_reaction_prompt,
            messages=[user_msg],
            username=requester_name,
            force_model=None if has_images else config.fast_model,
            on_update=on_update,
            channel_id=channel_id,
        )

        full = reply + get_message_footer(model, used_vision, f"Reacted by {requester_name}")
        if sent_message:
            await sent_message.edit(content=full)
        else:
            await message.reply(full)

    # ── Notepad 📝 ────────────────────────────────────────────────────────────

    async def _handle_notepad(
        self,
        message: discord.Message,
        user_msg: LmsMessage,
        has_images: bool,
        payload: discord.RawReactionActionEvent,
        channel_id: int,
        op: ActiveOp,
    ) -> None:
        sent_message: discord.Message | None = None
        send_lock = asyncio.Lock()

        async def on_update(partial: str, model: str) -> None:
            nonlocal sent_message
            embed = (
                discord.Embed(color=0x2196F3, title="📝 Message Summary")
                .set_description(ensure_closed_markdown(partial[:4096]))
            )
            async with send_lock:
                if sent_message is None:
                    sent_message = await message.reply(embeds=[embed])
                else:
                    await sent_message.edit(embeds=[embed])

        requester_name = op.requester_name
        reply, model, used_vision = await generate_response(
            system_prompt=config.summary_reaction_prompt,
            messages=[user_msg],
            username=requester_name,
            force_model=None if has_images else config.fast_model,
            on_update=on_update,
            channel_id=channel_id,
        )

        embed = (
            discord.Embed(color=0x2196F3, title="📝 Message Summary")
            .set_description(ensure_closed_markdown(reply[:4096]))
            .set_footer(text=get_footer_text(model, used_vision, f"Requested by {requester_name}"))
        )
        if sent_message:
            await sent_message.edit(embeds=[embed])
        else:
            await message.reply(embeds=[embed])

    @staticmethod
    async def _keep_typing(channel: discord.abc.Messageable) -> None:
        try:
            while True:
                await channel.typing()
                await asyncio.sleep(8)
        except asyncio.CancelledError:
            pass
        except Exception:
            pass


async def setup(bot: commands.Bot) -> None:
    await bot.add_cog(ReactionsCog(bot))
