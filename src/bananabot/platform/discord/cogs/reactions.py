from __future__ import annotations

import asyncio

import discord
from discord.ext import commands

from bananabot.pipeline.attachments import download_image_as_base64, process_attachment
from bananabot.settings.config import config
from bananabot.rendering.error_messages import lms_error_msg
from bananabot.rendering.markdown_text import ensure_closed_markdown
from bananabot.rendering.reply_footer import get_footer_text
from bananabot.rendering.trace_format import format_tool_events
from bananabot.interfaces.reply import SentMessage
from bananabot.platform.discord.embed_stream import embed_updates
from bananabot.platform.discord.rate_limit_notice import rate_limit_refusal
from bananabot.platform.discord.sent_messages import as_sent, note_sent_message
from bananabot.pipeline import reply_details
from bananabot.pipeline.context import ChatMessage
from bananabot.pipeline.generation import (
    run_managed_request,
)
from bananabot.log import get_logger
from bananabot.platform.discord.reply import DiscordReplySink
from bananabot.models.model_state import model_supports_vision
from bananabot.pipeline.prompts import BANANA_PROMPT, NOTEPAD_PROMPT

log = get_logger(__name__)

BANANA = "🍌"
NOTEPAD = "📝"
DELETE = "🗑️"

# Content-result color (see embed_style.py's "Embed conventions") — its
# own color rather than the bot-identity gold, distinct from tldr's blue and
# translate's green since all three are separate features.
NOTEPAD_COLOR = 0x9C27B0

class ReactionsCog(commands.Cog):
    def __init__(self, bot: commands.Bot) -> None:
        self.bot = bot

    @commands.Cog.listener()
    async def on_raw_reaction_add(self, payload: discord.RawReactionActionEvent) -> None:
        emoji = str(payload.emoji)

        # Ignore bot reactions
        if payload.user_id == self.bot.user.id:
            return

        from bananabot.access.authorization import authorization_manager

        if authorization_manager.has_pending_request(payload.message_id):
            await authorization_manager.handle_reaction(
                bot=self.bot,
                message_id=payload.message_id,
                user_id=payload.user_id,
                emoji=emoji,
            )
            return

        if emoji not in (BANANA, NOTEPAD, DELETE):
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
        refusal = await rate_limit_refusal(payload.user_id)
        if refusal is not None:
            # Send DM to user, fallback to temporary message reply in channel
            try:
                user = self.bot.get_user(payload.user_id) or await self.bot.fetch_user(payload.user_id)
                await user.send(refusal)
            except Exception:
                try:
                    throttle_msg = await message.reply(refusal)
                    await asyncio.sleep(5.0)
                    await throttle_msg.delete()
                except Exception:
                    pass
            return

        log.info(f"Reaction {emoji} from {payload.member or payload.user_id} on: {message.content[:50]}…")

        requester_name = payload.member.display_name if payload.member else str(payload.user_id)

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
                    requester_id=payload.user_id,
                    requester_name=requester_name,
                )
            else:
                await self._handle_notepad(
                    message=message,
                    user_msg=user_msg,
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

    # ── Voice messages ────────────────────────────────────────────────────────

    async def _transcripts_for_prompt(self, message: discord.Message) -> str:
        from bananabot.audio.audio_state import is_transcription_enabled
        from bananabot.platform.discord.voice.audio_ui import sound_attachments, transcribe_all

        clips = sound_attachments(message)
        if not clips or not is_transcription_enabled():
            return ""
        return "\n\n".join(
            f"<AUDIO_TEXT {r.attachment.filename}>\n{r.transcript.text}\n</AUDIO_TEXT>"
            for r in await transcribe_all(clips)
            if r.transcript is not None and r.transcript.text
        )

    # ── Banana 🍌 ─────────────────────────────────────────────────────────────

    async def _handle_banana(
        self,
        message: discord.Message,
        user_msg: ChatMessage,
        requester_id: int,
        requester_name: str,
    ) -> None:
        # No custom callbacks: the default LiveView path handles the live
        # rendering, pagination, code-block squeezing and cancellation, same
        # as /ask and @mentions.
        await run_managed_request(
            sink=DiscordReplySink.from_target(self.bot, message, requester_id, requester_name),
            system_prompt=BANANA_PROMPT,
            messages=[user_msg],
            extra_info=f"Reacted by {requester_name}",
        )

    # ── Notepad 📝 ────────────────────────────────────────────────────────────

    async def _handle_notepad(
        self,
        message: discord.Message,
        user_msg: ChatMessage,
        requester_id: int,
        requester_name: str,
    ) -> None:
        # Own embed callbacks rather than the default LiveView path — same
        # pattern as tldr/translate, content-result convention (see
        # embed_style.py). One rough edge those two don't hit: /ftg's
        # cancellation notice (generation.py's _notify_cancelled) appends
        # plain text to `sent_message.raw.content` for a custom callback's
        # tracked message, which does nothing useful on an embed-only
        # message — tldr/translate never surface it because they're
        # interaction-based and get the ephemeral-notice branch instead.
        # A stale embed on a cancelled summary is the extent of it, not a
        # crash, so left as-is rather than widening _notify_cancelled for
        # one caller.
        def _embed(desc: str) -> discord.Embed:
            return discord.Embed(
                color=NOTEPAD_COLOR, title="📝 Message Summary", description=desc
            )

        async def publish(desc: str, sent: SentMessage | None) -> SentMessage | None:
            embed = _embed(desc)
            if sent is None:
                return as_sent(await message.reply(embed=embed, mention_author=False))
            await sent.raw.edit(embed=embed)
            return sent

        async def on_finalize(
            reply: str,
            model: str,
            used_vision: bool,
            tokens: int,
            tps: float,
            reasoning: str,
            sent: SentMessage | None,
            used_tools: list[dict] | None,
        ) -> None:
            prefix = format_tool_events(used_tools)
            embed = _embed(prefix + ensure_closed_markdown(reply[: config.max_discord_embed_length]))
            embed.set_footer(
                text=get_footer_text(
                    model, used_vision, "", tokens, reasoning, used_tools,
                    details=reply_details.current(),
                ) or None
            )
            if sent is not None:
                await sent.raw.edit(embed=embed)
                reply_details.note_sent(sent.ref.id)
            else:
                note_sent_message(await message.reply(embed=embed, mention_author=False))

        await run_managed_request(
            sink=DiscordReplySink.from_target(self.bot, message, requester_id, requester_name),
            system_prompt=NOTEPAD_PROMPT,
            messages=[user_msg],
            extra_info=f"Requested by {requester_name}",
            on_update_callback=embed_updates(publish),
            on_finalize_callback=on_finalize,
        )



async def setup(bot: commands.Bot) -> None:
    await bot.add_cog(ReactionsCog(bot))
