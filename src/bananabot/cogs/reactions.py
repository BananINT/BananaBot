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
    lms_error_msg,
)
from bananabot.generation import ChatMessage, run_managed_request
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

        log.info(f"Reaction {emoji} from {payload.member or payload.user_id} on: {message.content[:50]}…")

        request_content = message.content if message.content else ""
        img_atts = [a for a in message.attachments if a.content_type and a.content_type.startswith("image/")]
        has_images = bool(img_atts)

        try:
            content_for_llm = request_content or ("(User sent an image with no text)" if has_images else "")
            user_msg = ChatMessage(role="user", content=content_for_llm)

            if has_images:
                results = await asyncio.gather(
                    *(download_image_as_base64(a.url) for a in img_atts),
                    return_exceptions=True,
                )
                user_msg.images = [r for r in results if isinstance(r, str)]
                if len(user_msg.images) < len(img_atts):
                    try:
                        await message.reply("⚠️ Some images failed to process, sending remaining content.")
                    except Exception:
                        pass

            if emoji == BANANA:
                await self._handle_banana(
                    message=message,
                    user_msg=user_msg,
                    has_images=has_images,
                    requester_name=(payload.member.display_name if payload.member else str(payload.user_id)),
                )
            else:
                await self._handle_notepad(
                    message=message,
                    user_msg=user_msg,
                    has_images=has_images,
                    requester_name=(payload.member.display_name if payload.member else str(payload.user_id)),
                )

        except Exception as err:
            log.error(f"Error in reaction handler: {err}")
            try:
                await message.reply(lms_error_msg(err))
            except Exception:
                pass

    # ── Banana 🍌 ─────────────────────────────────────────────────────────────

    async def _handle_banana(
        self,
        message: discord.Message,
        user_msg: ChatMessage,
        has_images: bool,
        requester_name: str,
    ) -> None:
        from bananabot.helpers import thinking_status, pick_thinking_act
        thinking_act = pick_thinking_act()

        async def on_update(partial: str, model: str, state: str, sent: discord.Message | None) -> discord.Message | None:
            if state == "animation":
                text = thinking_status(thinking_act)
            elif state == "tool_call":
                text = partial or "..."
            elif not partial.strip():
                return sent
            else:
                text = partial[:1950]

            if sent is None:
                return await message.reply(text)
            else:
                await sent.edit(content=text)
                return sent

        async def on_finalize(reply: str, model: str, used_vision: bool, tokens: int, tps: float, reasoning: str, sent: discord.Message | None, used_tools: list[dict] | None) -> None:
            from bananabot.helpers import format_tool_events
            prefix = format_tool_events(used_tools)
            full = prefix + reply + get_message_footer(model, used_vision, f"Reacted by {requester_name}", tokens, tps, reasoning, used_tools)
            if sent:
                await sent.edit(content=full)
            else:
                await message.reply(full)

        await run_managed_request(
            bot=self.bot,
            target=message,
            system_prompt=config.banana_reaction_prompt,
            messages=[user_msg],
            force_model=None,
            on_update_callback=on_update,
            on_finalize_callback=on_finalize,
        )

    # ── Notepad 📝 ────────────────────────────────────────────────────────────

    async def _handle_notepad(
        self,
        message: discord.Message,
        user_msg: ChatMessage,
        has_images: bool,
        requester_name: str,
    ) -> None:
        from bananabot.helpers import thinking_status, pick_thinking_act
        thinking_act = pick_thinking_act()

        async def on_update(partial: str, model: str, state: str, sent: discord.Message | None) -> discord.Message | None:
            if state == "animation":
                desc = thinking_status(thinking_act)
            elif state == "tool_call":
                desc = partial or "..."
            else:
                desc = ensure_closed_markdown(partial[:config.max_discord_embed_length])

            embed = discord.Embed(
                color=0x2196F3,
                title="📝 Message Summary",
                description=desc
            )
            if sent is None:
                return await message.reply(embeds=[embed])
            else:
                await sent.edit(embeds=[embed])
                return sent

        async def on_finalize(reply: str, model: str, used_vision: bool, tokens: int, tps: float, reasoning: str, sent: discord.Message | None, used_tools: list[dict] | None) -> None:
            from bananabot.helpers import format_tool_events
            prefix = format_tool_events(used_tools)
            embed = discord.Embed(
                color=0x2196F3, 
                title="📝 Message Summary",
                description=prefix + ensure_closed_markdown(reply[:config.max_discord_embed_length])
            )
            embed.set_footer(text=get_footer_text(model, used_vision, f"Requested by {requester_name}", tokens, tps, reasoning, used_tools))

            if sent:
                await sent.edit(embeds=[embed])
            else:
                await message.reply(embeds=[embed])

        await run_managed_request(
            bot=self.bot,
            target=message,
            system_prompt=config.summary_reaction_prompt,
            messages=[user_msg],
            force_model=None,
            on_update_callback=on_update,
            on_finalize_callback=on_finalize,
        )


async def setup(bot: commands.Bot) -> None:
    await bot.add_cog(ReactionsCog(bot))
