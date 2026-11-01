"""
cogs/reactions.py — 🍌 (banana), 📝 (notepad), 🗑️ (delete), 🎧 (transcribe)
and 🔊 (read aloud) reaction handlers.
"""
from __future__ import annotations

import asyncio

import discord
from discord.ext import commands

from bananabot.attachments import download_image_as_base64, process_attachment
from bananabot.config import config
from bananabot.helpers import (
    ensure_closed_markdown,
    get_footer_text,
    lms_error_msg,
    pick_thinking_act,
    thinking_status,
)
from bananabot.context import ChatMessage
from bananabot.generation import (
    run_managed_request,
)
from bananabot.rate_limiter import check_rate_limit, rate_limit_message
from bananabot.log import get_logger
from bananabot.model_state import model_supports_vision

log = get_logger(__name__)

BANANA = "🍌"
NOTEPAD = "📝"
DELETE = "🗑️"
HEADPHONES = "🎧"
SPEAKER = "🔊"

# Content-result color (see helpers.py's "Embed conventions" section) — its
# own color rather than the bot-identity gold, distinct from tldr's blue and
# translate's green since all three are separate features.
NOTEPAD_COLOR = 0x9C27B0

# One reaction, one operation on one message, so each prompt is the whole
# instruction — neither of these paths carries a persona, a history or a tool.
BANANA_PROMPT = (
    "You are BananaBot, an unhinged banana. Roast the message with absurd "
    "banana-themed chaos. Start immediately, stay punchy, 3 sentences maximum. "
    "Deliver the joke directly without explanation. Same language as the message."
)

NOTEPAD_PROMPT = (
    "State the core point of the message in 1-2 sentences, under 300 "
    "characters. Focus strictly on essential content. Same language as the message."
)


class ReactionsCog(commands.Cog):
    def __init__(self, bot: commands.Bot) -> None:
        self.bot = bot

    @commands.Cog.listener()
    async def on_raw_reaction_add(self, payload: discord.RawReactionActionEvent) -> None:
        emoji = str(payload.emoji)

        # Ignore bot reactions
        if payload.user_id == self.bot.user.id:
            return

        from bananabot.authorization import authorization_manager

        if authorization_manager.has_pending_request(payload.message_id):
            channel = self.bot.get_channel(payload.channel_id)
            if channel is None:
                try:
                    channel = await self.bot.fetch_channel(payload.channel_id)
                except Exception:
                    return
            await authorization_manager.handle_reaction(
                bot=self.bot,
                channel=channel,
                message_id=payload.message_id,
                user_id=payload.user_id,
                emoji=emoji,
            )
            return

        if emoji not in (BANANA, NOTEPAD, DELETE, HEADPHONES, SPEAKER):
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

        requester_name = payload.member.display_name if payload.member else str(payload.user_id)
        if emoji in (HEADPHONES, SPEAKER):
            from bananabot.lockdown_state import is_locked
            from bananabot.permissions import is_admin

            if is_locked() and not is_admin(payload.user_id):
                return
            try:
                if emoji == HEADPHONES:
                    await self._handle_transcribe(message, requester_name)
                else:
                    await self._handle_read_aloud(message)
            except Exception as err:
                log.error(f"Error in {emoji} reaction: {err}", exc_info=True)
                try:
                    await message.reply(f"⚠️ {err}", mention_author=False)
                except Exception:
                    pass
            return

        request_content = message.content if message.content else ""
        img_atts = [a for a in message.attachments if a.content_type and a.content_type.startswith("image/")]
        has_images = bool(img_atts)

        try:
            content_for_llm = request_content or ("(User sent an image with no text)" if has_images else "")
            # A voice message is all sound and no text: what was said is the
            # message, for a roast or a summary alike.
            transcripts = await self._transcripts_for_prompt(message)
            if transcripts:
                content_for_llm = "\n\n".join(filter(None, [request_content, transcripts]))
            user_msg = ChatMessage(role="user", content=content_for_llm)

            if has_images and not model_supports_vision():
                # A text-only model gets the OCR transcription, never pixels
                # it can't read (process_attachment makes that call).
                blob_lists = await asyncio.gather(*(process_attachment(a) for a in img_atts))
                transcripts = [f"<{b.kind} {b.name}>\n{b.text.strip()}\n</{b.kind}>" for blobs in blob_lists for b in blobs if b.text.strip()]
                if transcripts:
                    user_msg.content = "\n\n".join([content_for_llm, *transcripts])
            elif has_images:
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

    # ── Transcribe 🎧 / Read aloud 🔊 ──────────────────────────────────────────

    async def _transcripts_for_prompt(self, message: discord.Message) -> str:
        from bananabot.audio_state import is_transcription_enabled
        from bananabot.audio_ui import sound_attachments, transcribe_all

        clips = sound_attachments(message)
        if not clips or not is_transcription_enabled():
            return ""
        return "\n\n".join(
            f"<AUDIO_TEXT {r.attachment.filename}>\n{r.transcript.text}\n</AUDIO_TEXT>"
            for r in await transcribe_all(clips)
            if r.transcript is not None and r.transcript.text
        )

    async def _handle_transcribe(self, message: discord.Message, requester_name: str) -> None:
        from bananabot.audio_state import is_transcription_enabled
        from bananabot.audio_ui import (
            sound_attachments,
            transcribe_all,
            transcript_embed,
            transcript_file,
            transcription_off_note,
        )

        clips = sound_attachments(message)
        if not clips:
            return
        if not is_transcription_enabled():
            await message.reply(transcription_off_note(), mention_author=False)
            return
        async with message.channel.typing():
            results = await transcribe_all(clips)
        file = transcript_file(results)
        await message.reply(
            embed=transcript_embed(results, by=requester_name),
            **({"file": file} if file else {}),
            mention_author=False,
        )

    async def _handle_read_aloud(self, message: discord.Message) -> None:
        from bananabot.audio_ui import message_text, read_aloud

        async with message.channel.typing():
            file = await read_aloud(message_text(message))
        if file is not None:
            await message.reply(file=file, mention_author=False)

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
        # Own embed callbacks rather than the default LiveView path — same
        # pattern as tldr/translate, content-result convention (see
        # helpers.py). One rough edge those two don't hit: /ftg's
        # cancellation notice (generation.py's _notify_cancelled) appends
        # plain text to `sent_message.content` for a custom callback's
        # tracked message, which does nothing useful on an embed-only
        # message — tldr/translate never surface it because they're
        # interaction-based and get the ephemeral-notice branch instead.
        # A stale embed on a cancelled summary is the extent of it, not a
        # crash, so left as-is rather than widening _notify_cancelled for
        # one caller.
        thinking_act = pick_thinking_act()

        def _embed(desc: str) -> discord.Embed:
            return discord.Embed(
                color=NOTEPAD_COLOR, title="📝 Message Summary", description=desc
            )

        async def on_update(
            partial: str, model: str, state: str, sent: discord.Message | None
        ) -> discord.Message | None:
            desc = (
                thinking_status(thinking_act)
                if state == "animation"
                else ensure_closed_markdown(partial[: config.max_discord_embed_length])
            )
            embed = _embed(desc)
            if sent is None:
                return await message.reply(embed=embed, mention_author=False)
            await sent.edit(embed=embed)
            return sent

        async def on_finalize(
            reply: str,
            model: str,
            used_vision: bool,
            tokens: int,
            tps: float,
            reasoning: str,
            sent: discord.Message | None,
            used_tools: list[dict] | None,
        ) -> None:
            from bananabot.helpers import format_tool_events

            prefix = format_tool_events(used_tools)
            embed = _embed(prefix + ensure_closed_markdown(reply[: config.max_discord_embed_length]))
            embed.set_footer(
                text=get_footer_text(model, used_vision, "", tokens, tps, reasoning, used_tools) or None
            )
            if sent is not None:
                await sent.edit(embed=embed)
            else:
                await message.reply(embed=embed, mention_author=False)

        await run_managed_request(
            bot=self.bot,
            target=message,
            system_prompt=NOTEPAD_PROMPT,
            messages=[user_msg],
            extra_info=f"Requested by {requester_name}",
            requester_id=requester_id,
            requester_name=requester_name,
            on_update_callback=on_update,
            on_finalize_callback=on_finalize,
        )



async def setup(bot: commands.Bot) -> None:
    await bot.add_cog(ReactionsCog(bot))
