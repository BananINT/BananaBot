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
    process_attachment,
    lms_error_msg,
    _build_context_messages,
)
from bananabot.lms import (
    LmsMessage,
    list_available_models,
    run_managed_request,
)
from bananabot.tools import get_all_tools
from bananabot.command_params import SHARED_DESCRIBES, pre_flight
from bananabot.rate_limiter import check_rate_limit, rate_limit_message
from bananabot.log import get_logger

log = get_logger(__name__)

# ── Cog ───────────────────────────────────────────────────────────────────────

class AskCog(commands.Cog):
    def __init__(self, bot: commands.Bot) -> None:
        self.bot = bot

    # ── /ask ─────────────────────────────────────────────────────────────────

    @app_commands.command(name="ask", description="Ask BananaBot anything")
    @app_commands.describe(
        prompt="Your question or message",
        model="Force a specific loaded model (optional)",
        file="Optional file attachment (image, PDF, text, etc.)",
        context="Load recent chat history for context? (default: true)",
        private=SHARED_DESCRIBES["private"],
        system_prompt=SHARED_DESCRIBES["system_prompt"],
        show_tools="Show tool calls and results in the message? (default: false)",
        chaos="Enable chaos mode? Adds funny/dumb tools and encourages chaotic behavior. (default: false)",
    )
    @app_commands.allowed_installs(guilds=True, users=True)
    @app_commands.allowed_contexts(guilds=True, dms=True, private_channels=True)
    async def ask(
        self,
        interaction: discord.Interaction,
        prompt: str,
        model: str | None = None,
        file: discord.Attachment | None = None,
        context: bool | None = None,
        private: bool = False,
        system_prompt: str | None = None,
        show_tools: bool = False,
        chaos: bool = False,
    ) -> None:
        # Check rate limit
        allowed, retry_after = await check_rate_limit(interaction.user.id)
        if not allowed:
            await interaction.response.send_message(
                rate_limit_message(retry_after),
                ephemeral=True,
            )
            return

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
            if file:
                extracted_text, b64 = await process_attachment(file)
                if extracted_text:
                    current.content += f"\n\n{extracted_text}"
                if b64:
                    current.images = [b64]
                
                if not extracted_text and not b64:
                    await interaction.followup.send(f"⚠️ Failed to process file `{file.filename}`, sending text only.", ephemeral=True)
            
            user_messages.append(current)

            # Pick model for pre_flight token calculation
            from bananabot.lms import pick_model
            has_images = bool(current.images)
            model_id = model or pick_model(prompt, has_images)
            active_sys_prompt = system_prompt or config.system_prompt
            
            if chaos:
                active_sys_prompt += "\n\n--- CHAOS MODE ACTIVE ---\nYou are encouraged to be chaotic, funny, and slightly unhinged. Use the 'funny' tools (brain_rot_translator, vibe_auditor, over_engineer) whenever plausible. Sound like a Gen Alpha sigma from Ohio with peak rizz. fr fr no cap."

            # Run preflight check
            await pre_flight(
                interaction,
                model_id=model_id,
                messages=user_messages,
                system_prompt=active_sys_prompt,
            )

            extra_info = "🔧 custom prompt" if system_prompt is not None else ""
            if chaos:
                extra_info += " 🤪 chaos"

            # Enable tools for everyone
            tools = get_all_tools(include_funny=chaos)

            # Augment system prompt with Tool Guide and MCP Prompts
            if tools:
                import os
                from bananabot.mcp_client import mcp_manager
                
                # 1. Local Guide
                guide_path = os.path.join(os.path.dirname(__file__), "..", "GUIDE.md")
                try:
                    with open(guide_path, "r") as f:
                        active_sys_prompt += f"\n\n{f.read()}"
                except Exception as e:
                    log.warning(f"Could not load local tool guide: {e}")
                
                # 2. MCP Prompts (Server-side guides)
                mcp_prompts = await mcp_manager.get_all_prompts()
                if mcp_prompts:
                    active_sys_prompt += f"\n\n## MCP Server Instructions\n{mcp_prompts}"

            await run_managed_request(
                bot=self.bot,
                target=interaction,
                system_prompt=active_sys_prompt,
                messages=user_messages,
                force_model=model,
                extra_info=extra_info,
                tools=tools,
                show_tools=show_tools,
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
                current_content = "(User sent an attachment with no text)"

            current = LmsMessage(
                role="user",
                content=f"{message.author.display_name} said: {current_content}",
            )

            if has_attachments:
                results = await asyncio.gather(
                    *(process_attachment(a) for a in message.attachments),
                    return_exceptions=True,
                )
                for res in results:
                    if isinstance(res, tuple):
                        extracted_text, b64 = res
                        if extracted_text:
                            current.content += f"\n\n{extracted_text}"
                        if b64:
                            current.images.append(b64)
                
                if not current.content.strip() and not current.images:
                    await message.reply("⚠️ Failed to process any attachments.")

            user_messages.append(current)

            # Enable tools for everyone
            tools = get_all_tools()
            
            active_sys_prompt = config.system_prompt
            
            # Augment system prompt with Tool Guide and MCP Prompts
            if tools:
                import os
                from bananabot.mcp_client import mcp_manager
                
                # 1. Local Guide
                guide_path = os.path.join(os.path.dirname(__file__), "..", "GUIDE.md")
                try:
                    with open(guide_path, "r") as f:
                        active_sys_prompt += f"\n\n{f.read()}"
                except Exception as e:
                    log.warning(f"Could not load local tool guide: {e}")
                
                # 2. MCP Prompts (Server-side guides)
                mcp_prompts = await mcp_manager.get_all_prompts()
                if mcp_prompts:
                    active_sys_prompt += f"\n\n## MCP Server Instructions\n{mcp_prompts}"

            await run_managed_request(
                bot=self.bot,
                target=message,
                system_prompt=active_sys_prompt,
                messages=user_messages,
                force_model=None,
                extra_info="",
                tools=tools,
                show_tools=False,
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
