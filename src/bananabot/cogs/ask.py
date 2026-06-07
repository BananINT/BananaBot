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
from typing import TYPE_CHECKING  # noqa: F401

import discord
from discord import app_commands
from discord.ext import commands

from bananabot.config import config
from bananabot.helpers import (
    download_image_as_base64,
    lms_error_msg,
)
from bananabot.lms import (
    LmsMessage,
    list_available_models,
    run_managed_request,
)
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

        # Collect all image download tasks first to run them in parallel
        download_tasks = []
        message_attachments = [] # List of (message_index, attachments)

        for i, m in enumerate(filtered):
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
            messages.append(msg)

            img_atts = [a for a in m.attachments if a.content_type and a.content_type.startswith("image/")]
            if img_atts:
                message_attachments.append((i, img_atts))
                for a in img_atts:
                    download_tasks.append(download_image_as_base64(a.url))

        if download_tasks:
            results = await asyncio.gather(*download_tasks, return_exceptions=True)
            
            # Re-map results back to their messages
            res_idx = 0
            for msg_idx, atts in message_attachments:
                for _ in atts:
                    res = results[res_idx]
                    if isinstance(res, str):
                        messages[msg_idx].images.append(res)
                    res_idx += 1

    except Exception as exc:
        log.error(f"Failed to fetch channel history: {exc}")
    return messages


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

        if len(prompt) > config.max_llm_input_length:
            prompt = prompt[:config.max_llm_input_length]

        ephemeral_opts = {"ephemeral": True} if private else {}
        await interaction.response.defer(thinking=True, **ephemeral_opts)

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
                else:
                    await interaction.followup.send("⚠️ Failed to process image, sending text only.", ephemeral=True)
            user_messages.append(current)

            # Pick model for pre_flight token calculation
            from bananabot.lms import pick_model
            has_images = bool(current.images)
            model_id = model or pick_model(prompt, has_images)
            active_sys_prompt = system_prompt or config.system_prompt

            # Run preflight check
            await pre_flight(
                interaction,
                model_id=model_id,
                messages=user_messages,
                system_prompt=active_sys_prompt,
            )

            extra_info = "🔧 custom prompt" if system_prompt is not None else ""

            await run_managed_request(
                bot=self.bot,
                target=interaction,
                system_prompt=active_sys_prompt,
                messages=user_messages,
                force_model=model,
                extra_info=extra_info,
            )

        except Exception as err:
            log.error(f"Error in ask command: {err}")
            await interaction.followup.send(lms_error_msg(err), ephemeral=True)

    # ── @mention + DM ─────────────────────────────────────────────────────────

    @commands.Cog.listener()
    async def on_message(self, message: discord.Message) -> None:
        if message.author.bot:
            return

        is_dm = not message.guild or isinstance(message.channel, discord.DMChannel)
        
        # More robust mention detection
        is_mentioned = (
            self.bot.user in message.mentions 
            or f"<@{self.bot.user.id}>" in message.content 
            or f"<@!{self.bot.user.id}>" in message.content
        )

        if not is_dm and not is_mentioned:
            return

        # Strip the mention text
        prompt = message.content
        if is_mentioned:
            prompt = re.sub(rf"<@!?{self.bot.user.id}>", "", prompt).strip()
            log.debug("Ping detected from %s", message.author.display_name)

        has_attachments = bool(message.attachments)

        if not prompt and not has_attachments:
            prompt = "(The user pinged you without saying anything. Say hello or acknowledge them.)"
        elif len(prompt) > config.max_llm_input_length:
            prompt = prompt[:config.max_llm_input_length]

        # Check rate limit
        allowed, retry_after = await check_rate_limit(message.author.id)
        if not allowed:
            await message.reply(rate_limit_message(retry_after))
            return

        log.info(f"Mention/DM from {message.author.display_name}: {prompt or '(image only)'}")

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
                if len(current.images) < len(img_atts):
                    await message.reply("⚠️ Some images failed to process, sending remaining content.")

            user_messages.append(current)

            await run_managed_request(
                bot=self.bot,
                target=message,
                system_prompt=config.system_prompt,
                messages=user_messages,
                force_model=None,
                extra_info="",
            )

        except Exception as err:
            log.error(f"Error in mention/DM: {err}")
            await message.reply(lms_error_msg(err))


    # ── Dynamic model autocomplete ────────────────────────────────────────────

    @ask.autocomplete("model")
    async def model_autocomplete(
        self, interaction: discord.Interaction, current: str
    ) -> list[app_commands.Choice[str]]:
        available = await list_available_models(self.bot.lms_client)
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
