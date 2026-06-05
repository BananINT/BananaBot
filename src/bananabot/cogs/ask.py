"""
cogs/ask.py — /ask slash command, @mention handler, and DM handler.

Upgrades vs JS version:
  - /ask model choice is populated dynamically from loaded LM Studio models
  - Streaming live-edit every ~1.5 s
  - Proper asyncio cancellation via LM Studio PredictionAbortHandle
"""
from __future__ import annotations

import asyncio
import re
from typing import TYPE_CHECKING

import discord
from discord import app_commands
from discord.ext import commands

from bananabot.config import config
from bananabot.helpers import (
    download_image_as_base64,
    ensure_closed_markdown,
    get_message_footer,
    is_abort_error,
    lms_error_msg,
    split_message,
)
from bananabot.lms import (
    ActiveOp,
    LmsMessage,
    active_ops,
    generate_response,
    list_available_models,
)
from bananabot.cogs.ftg import FtgCog
from bananabot.command_params import SHARED_DESCRIBES, pre_flight
from bananabot.rate_limiter import check_rate_limit, rate_limit_message
from bananabot.log import get_logger

log = get_logger(__name__)


# ── Context builder ───────────────────────────────────────────────────────────

async def _build_context_messages(
    channel: discord.abc.Messageable,
    bot_id: int,
    exclude_id: int | None = None,
    limit: int = 15,
    take: int = 10,
) -> list[LmsMessage]:
    """Fetch recent channel messages and convert them to LmsMessage objects."""
    messages: list[LmsMessage] = []
    try:
        history = [m async for m in channel.history(limit=limit)]
        filtered = [
            m for m in reversed(history)
            if m.id != exclude_id and (m.content.strip() or m.attachments)
        ][-take:]

        for m in filtered:
            is_self = m.author.id == bot_id
            if is_self:
                content = re.sub(r"\n-# [\s\S]*$", "", m.content).strip()
                role = "assistant"
            else:
                if not m.content.strip() and m.attachments:
                    content = f"{m.author.display_name} sent an image."
                else:
                    content = f"{m.author.display_name} said: {m.content}"
                role = "user"

            msg = LmsMessage(role=role, content=content)

            # Download any image attachments
            img_atts = [a for a in m.attachments if a.content_type and a.content_type.startswith("image/")]
            if img_atts:
                results = await asyncio.gather(
                    *(download_image_as_base64(a.url) for a in img_atts),
                    return_exceptions=True,
                )
                msg.images = [r for r in results if isinstance(r, str)]

            messages.append(msg)
    except Exception as exc:
        log.error(f"Failed to fetch channel history: {exc}")
    return messages


# ── Streaming helper ──────────────────────────────────────────────────────────

async def _stream_to_message(
    *,
    reply_target,           # discord.Message or discord.Interaction
    is_interaction: bool,
    system_prompt: str,
    messages: list[LmsMessage],
    username: str,
    force_model: str | None,
    channel_id: int,
    ephemeral_opts: dict,
    extra_info: str = "",
) -> None:
    """
    Run generate_response, stream partial replies, and finalize.
    Works for both regular messages (reply) and slash command interactions (edit_original_response).
    """
    op = active_ops.get(channel_id)

    sent_message: discord.Message | None = None
    send_lock = asyncio.Lock()
    send_pending: bool = False

    async def on_update(partial: str, model: str) -> None:
        nonlocal sent_message, send_pending
        if not partial.strip():
            return
        text = partial[:1950]
        async with send_lock:
            if is_interaction:
                await reply_target.edit_original_response(content=text)
            else:
                if sent_message is None:
                    sent_message = await reply_target.reply(text)
                else:
                    await sent_message.edit(content=text)

    reply, model, used_vision = await generate_response(
        system_prompt=system_prompt,
        messages=messages,
        username=username,
        force_model=force_model,
        on_update=on_update,
        channel_id=channel_id,
    )

    full_reply = reply + get_message_footer(model, used_vision, extra_info)

    if is_interaction:
        if len(full_reply) <= 2000:
            await reply_target.edit_original_response(content=full_reply)
        else:
            chunks = split_message(reply, 1950)
            chunks[-1] += get_message_footer(model, used_vision, extra_info)
            await reply_target.edit_original_response(content=chunks[0])
            for chunk in chunks[1:]:
                await reply_target.followup.send(content=chunk, **ephemeral_opts)
    else:
        if len(full_reply) <= 2000:
            if sent_message:
                await sent_message.edit(content=full_reply)
            else:
                await reply_target.reply(full_reply)
        else:
            chunks = split_message(reply, 1950)
            chunks[-1] += get_message_footer(model, used_vision, extra_info)
            if sent_message:
                await sent_message.edit(content=chunks[0])
            else:
                sent_message = await reply_target.reply(chunks[0])
            for chunk in chunks[1:]:
                await reply_target.channel.send(chunk)


# ── Cog ───────────────────────────────────────────────────────────────────────

class AskCog(commands.Cog):
    def __init__(self, bot: commands.Bot) -> None:
        self.bot = bot

    # ── /ask ─────────────────────────────────────────────────────────────────

    @app_commands.command(name="ask", description="Ask BananaBot anything")
    @app_commands.describe(
        prompt="Your question or message",
        model="Force a specific loaded model (optional)",
        image="Optional image attachment",
        context="Load recent chat history for context? (default: true)",
        private=SHARED_DESCRIBES["private"],
        show_tokens=SHARED_DESCRIBES["show_tokens"],
        system_prompt=SHARED_DESCRIBES["system_prompt"],
    )
    @app_commands.allowed_installs(guilds=True, users=True)
    @app_commands.allowed_contexts(guilds=True, dms=True, private_channels=True)
    async def ask(
        self,
        interaction: discord.Interaction,
        prompt: str,
        model: str | None = None,
        image: discord.Attachment | None = None,
        context: bool | None = None,
        private: bool = False,
        show_tokens: bool = False,
        system_prompt: str | None = None,
    ) -> None:
        # Check rate limit
        allowed, retry_after = await check_rate_limit(interaction.user.id)
        if not allowed:
            await interaction.response.send_message(
                rate_limit_message(retry_after),
                ephemeral=True,
            )
            return

        channel_id = interaction.channel_id

        if channel_id in active_ops:
            await interaction.response.send_message(
                "⚠️ There is already an ongoing operation in this channel. Use `/ftg` to cancel it first.",
                ephemeral=True,
            )
            return

        if len(prompt) > 1000:
            prompt = prompt[:1000]

        ephemeral_opts = {"ephemeral": True} if private else {}
        await interaction.response.defer(**ephemeral_opts)

        op = ActiveOp(
            requester_id=interaction.user.id,
            requester_name=interaction.user.display_name,
        )
        active_ops[channel_id] = op

        try:
            load_ctx = context if context is not None else config.load_chat_context
            user_messages: list[LmsMessage] = []

            if load_ctx and interaction.channel:
                user_messages = await _build_context_messages(
                    interaction.channel,
                    bot_id=self.bot.user.id,
                    limit=15,
                    take=10,
                )

            current = LmsMessage(role="user", content=prompt)
            if image and image.content_type and image.content_type.startswith("image/"):
                b64 = await download_image_as_base64(image.url)
                if b64:
                    current.images = [b64]
            user_messages.append(current)

            # Pick model for pre_flight token calculation
            from bananabot.lms import pick_model
            has_images = bool(current.images)
            model_id = model or pick_model(prompt, has_images)
            active_sys_prompt = system_prompt or config.system_prompt

            # Run preflight check
            await pre_flight(
                interaction,
                show_tokens=show_tokens,
                model_id=model_id,
                messages=user_messages,
                system_prompt=active_sys_prompt,
            )

            extra_info = "🔧 custom prompt" if system_prompt is not None else ""

            await _stream_to_message(
                reply_target=interaction,
                is_interaction=True,
                system_prompt=active_sys_prompt,
                messages=user_messages,
                username=interaction.user.display_name,
                force_model=model,
                channel_id=channel_id,
                ephemeral_opts=ephemeral_opts,
                extra_info=extra_info,
            )

        except Exception as err:
            if is_abort_error(err) and op.aborted_by_id:
                ftg: FtgCog | None = self.bot.cogs.get("FtgCog")  # type: ignore[assignment]
                if ftg:
                    await ftg.send_cancellation_dms(op, interaction.channel)
            else:
                log.error(f"Error in ask command: {err}")
                await interaction.followup.send(lms_error_msg(err), ephemeral=True)
        finally:
            active_ops.pop(channel_id, None)

    # ── @mention + DM ─────────────────────────────────────────────────────────

    @commands.Cog.listener()
    async def on_message(self, message: discord.Message) -> None:
        if message.author.bot:
            return

        is_dm = not message.guild or isinstance(message.channel, discord.DMChannel)
        is_mentioned = self.bot.user in message.mentions

        if not is_dm and not is_mentioned:
            return

        # Strip the mention text
        prompt = message.content
        if is_mentioned:
            prompt = re.sub(rf"<@!?{self.bot.user.id}>", "", prompt).strip()

        has_attachments = bool(message.attachments)

        if not prompt and not has_attachments:
            prompt = "(The user pinged you without saying anything. Say hello or acknowledge them.)"
        elif len(prompt) > 1000:
            prompt = prompt[:1000]

        channel_id = message.channel.id

        if channel_id in active_ops:
            await message.reply("⚠️ There is already an ongoing operation in this channel. Use `/ftg` to cancel it first.")
            return

        # Check rate limit
        allowed, retry_after = await check_rate_limit(message.author.id)
        if not allowed:
            await message.reply(rate_limit_message(retry_after))
            return

        log.info(f"Mention/DM from {message.author.display_name}: {prompt or '(image only)'}")

        op = ActiveOp(
            requester_id=message.author.id,
            requester_name=message.author.display_name,
        )
        active_ops[channel_id] = op

        typing_task = asyncio.create_task(self._keep_typing(message.channel))

        try:
            user_messages: list[LmsMessage] = []

            if config.load_chat_context:
                user_messages = await _build_context_messages(
                    message.channel,
                    bot_id=self.bot.user.id,
                    exclude_id=message.id,
                    limit=15,
                    take=10,
                )

            current_content = prompt
            if not current_content and has_attachments:
                current_content = "(User sent an image with no text)"

            current = LmsMessage(
                role="user",
                content=f"{message.author.display_name} said: {current_content}",
            )

            img_atts = [a for a in message.attachments if a.content_type and a.content_type.startswith("image/")]
            if img_atts:
                results = await asyncio.gather(
                    *(download_image_as_base64(a.url) for a in img_atts),
                    return_exceptions=True,
                )
                current.images = [r for r in results if isinstance(r, str)]

            user_messages.append(current)

            await _stream_to_message(
                reply_target=message,
                is_interaction=False,
                system_prompt=config.system_prompt,
                messages=user_messages,
                username=message.author.display_name,
                force_model=None,
                channel_id=channel_id,
                ephemeral_opts={},
            )

        except Exception as err:
            if is_abort_error(err) and op.aborted_by_id:
                ftg: FtgCog | None = self.bot.cogs.get("FtgCog")  # type: ignore[assignment]
                if ftg:
                    await ftg.send_cancellation_dms(op, message.channel)
            else:
                log.error(f"Error in mention/DM: {err}")
                await message.reply(lms_error_msg(err))
        finally:
            active_ops.pop(channel_id, None)
            typing_task.cancel()

    @staticmethod
    async def _keep_typing(channel: discord.abc.Messageable) -> None:
        """Send typing indicator repeatedly until cancelled."""
        try:
            while True:
                await channel.typing()
                await asyncio.sleep(8)
        except asyncio.CancelledError:
            pass
        except Exception:
            pass

    # ── Dynamic model autocomplete ────────────────────────────────────────────

    @ask.autocomplete("model")
    async def model_autocomplete(
        self, interaction: discord.Interaction, current: str
    ) -> list[app_commands.Choice[str]]:
        available = await list_available_models()
        choices: list[app_commands.Choice[str]] = []
        for m in available:
            label = m
            if config.fast_model and m == config.fast_model:
                label = f"⚡ {m}"
            elif config.smart_model and m == config.smart_model:
                label = f"🧠 {m}"
            if current.lower() in m.lower():
                choices.append(app_commands.Choice(name=label, value=m))
        return choices[:25]


async def setup(bot: commands.Bot) -> None:
    await bot.add_cog(AskCog(bot))
