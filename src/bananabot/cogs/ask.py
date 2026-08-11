"""
cogs/ask.py — /ask slash command, @mention handler, and DM handler.
"""
from __future__ import annotations

import asyncio
import os
import re
from typing import TYPE_CHECKING  # noqa: F401

import discord
from discord import app_commands
from discord.ext import commands

from bananabot.config import config
from bananabot.helpers import (
    DEFAULT_CONTEXT_MESSAGES,
    MAX_CONTEXT_MESSAGES,
    process_attachment,
    lms_error_msg,
    send_private_error,
    _build_context_messages,
)
from bananabot.generation import (
    ChatMessage,
    run_managed_request,
)
from bananabot.tools import get_all_tools
from bananabot.command_params import SHARED_DESCRIBES, pre_flight
from bananabot.rate_limiter import check_rate_limit, rate_limit_message
from bananabot.log import get_logger

log = get_logger(__name__)

_GUIDE_PATH = os.path.join(os.path.dirname(__file__), "..", "GUIDE.md")


async def _with_tool_guidance(system_prompt: str, tools: list) -> str:
    """Append the local tool guide and any MCP server instructions.

    Only when tools are actually being offered: without them the guide
    describes capabilities the model doesn't have, which is worse than
    saying nothing. Shared by /ask and the @mention path so both describe
    the same toolset — a tool documented for one and not the other is
    exactly how a tool stops being called.
    """
    if not tools:
        return system_prompt

    from bananabot.mcp_client import mcp_manager

    try:
        with open(_GUIDE_PATH, "r") as f:
            system_prompt += f"\n\n{f.read()}"
    except Exception as exc:
        log.warning(f"Could not load local tool guide: {exc}")

    mcp_prompts = await mcp_manager.get_all_prompts()
    if mcp_prompts:
        system_prompt += f"\n\n## MCP Server Instructions\n{mcp_prompts}"

    return system_prompt


# ── Cog ───────────────────────────────────────────────────────────────────────

class AskCog(commands.Cog):
    def __init__(self, bot: commands.Bot) -> None:
        self.bot = bot

    # ── /ask ─────────────────────────────────────────────────────────────────

    # Parameter order is the order Discord shows them in, so it runs from
    # "asked on most requests" to "power-user override": the question and its
    # attachment, then how the answer is scoped, then what's shown alongside
    # it, then the tool switches, and finally the prompt override.
    @app_commands.command(name="ask", description="Ask BananaBot anything")
    @app_commands.describe(
        prompt="Your question or message",
        file="Optional file attachment (image, PDF, text, etc.)",
        context=f"How many previous messages to include as context — 0 for none (default: {DEFAULT_CONTEXT_MESSAGES})",
        private=SHARED_DESCRIBES["private"],
        thinking="Let the model reason before answering? Off is faster (default: on)",
        show_thinking="Post the reasoning trace to a thread on the reply? (default: false)",
        show_tools="Show tool calls and results in the message? (default: false)",
        tools="Enable tool calling for this request? (default: true)",
        chaos_tools="Enable chaos mode? Adds funny/dumb tools and encourages chaotic behavior. (default: false)",
        system_prompt=SHARED_DESCRIBES["system_prompt"],
    )
    @app_commands.allowed_installs(guilds=True, users=True)
    @app_commands.allowed_contexts(guilds=True, dms=True, private_channels=True)
    async def ask(
        self,
        interaction: discord.Interaction,
        prompt: str,
        file: discord.Attachment | None = None,
        context: app_commands.Range[int, 0, MAX_CONTEXT_MESSAGES] | None = None,
        private: bool = False,
        thinking: bool | None = None,
        show_thinking: bool = False,
        show_tools: bool = False,
        tools: bool | None = None,
        chaos_tools: bool = False,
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

        ephemeral_opts = {"ephemeral": True} if private else {}
        await interaction.response.defer(thinking=True, **ephemeral_opts)

        try:
            # Unset means the usual depth; an explicit 0 turns history off.
            take = DEFAULT_CONTEXT_MESSAGES if context is None else context

            user_messages: list[ChatMessage] = []
            if take > 0 and interaction.channel:
                user_messages = await _build_context_messages(
                    interaction.channel,
                    bot_id=self.bot.user.id,
                    take=take,
                )

            current = ChatMessage(role="user", content=prompt)
            if file:
                extracted_text, b64 = await process_attachment(file)
                if extracted_text:
                    current.content += f"\n\n{extracted_text}"
                if b64:
                    current.images = [b64]
                
                if not extracted_text and not b64:
                    await interaction.followup.send(f"⚠️ Failed to process file `{file.filename}`, sending text only.", ephemeral=True)
            
            user_messages.append(current)

            from bananabot.model_state import get_active_model
            model_id = get_active_model() or ""
            active_sys_prompt = system_prompt or config.system_prompt

            if chaos_tools:
                active_sys_prompt += "\n\n--- CHAOS MODE ACTIVE ---\nYou are encouraged to be chaotic, funny, and slightly unhinged. Use the 'funny' tools (brain_rot_translator, vibe_auditor, over_engineer) whenever plausible. Sound like a Gen Alpha sigma from Ohio with peak rizz. fr fr no cap."

            # Run preflight check
            await pre_flight(
                interaction,
                model_id=model_id,
                messages=user_messages,
                system_prompt=active_sys_prompt,
            )

            extra_info = "🔧 custom prompt" if system_prompt is not None else ""
            if chaos_tools:
                extra_info += " 🤪 chaos"
            if thinking is False:
                extra_info += " ⚡ no thinking"

            # Which MCP servers are live is an admin setting (/admin mcp),
            # not a per-request one — a caller shouldn't have to know which
            # servers exist to ask a question.
            active_tools = (
                get_all_tools(include_funny=chaos_tools) if tools is not False else []
            )
            active_sys_prompt = await _with_tool_guidance(active_sys_prompt, active_tools)

            await run_managed_request(
                bot=self.bot,
                target=interaction,
                system_prompt=active_sys_prompt,
                messages=user_messages,
                extra_info=extra_info,
                tools=active_tools,
                show_tools=show_tools,
                enable_thinking=thinking,
                show_thinking=show_thinking,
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
            user_messages = await _build_context_messages(
                message.channel,
                bot_id=self.bot.user.id,
                exclude_id=message.id,
            )

            current_content = prompt
            if not current_content and has_attachments:
                current_content = "(User sent an attachment with no text)"

            current = ChatMessage(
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

            active_tools = get_all_tools()
            active_sys_prompt = await _with_tool_guidance(
                config.system_prompt, active_tools
            )

            await run_managed_request(
                bot=self.bot,
                target=message,
                system_prompt=active_sys_prompt,
                messages=user_messages,
                force_model=None,
                extra_info="",
                tools=active_tools,
                show_tools=False,
                # None, not False: forcing the reasoning pass off bought
                # latency at the cost of the decisions reasoning is *for* —
                # a pinged model would name the tool it should call and then
                # ask permission instead of calling it. Left alone, a hybrid
                # model still skips thinking on turns that don't need it.
                #
                # A ping is a conversation, not an inspection, so none of it
                # is shown: no trace thread, and no tool-call lines either.
                enable_thinking=None,
                show_thinking=False,
            )

        except Exception as err:
            log.error(f"Error in mention/DM: {err}")
            await send_private_error(self.bot, message.author.id, lms_error_msg(err), fallback=message)


async def setup(bot: commands.Bot) -> None:
    await bot.add_cog(AskCog(bot))
