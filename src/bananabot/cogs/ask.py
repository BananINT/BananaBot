"""
cogs/ask.py — /ask slash command, @mention handler, and DM handler.
"""
from __future__ import annotations

from typing import TYPE_CHECKING, Any  # noqa: F401

import discord
from discord import app_commands
from discord.ext import commands

from bananabot.answer import (  # noqa: F401  (re-exported: cogs and tests import them from here)
    TOOL_GUIDANCE,
    _CAPABILITY_HINTS,
    build_tool_guidance,
    system_block,
    with_tool_guidance,
)
from bananabot.attachments import attachment_blobs
from bananabot.config import config
from bananabot.context import (
    MAX_AMBIENT_MESSAGES,
    build_conversation,
    neutralise_tags,
    solo_window,
)
from bananabot.helpers import lms_error_msg
from bananabot.generation import run_managed_request
from bananabot.mcp_client import (
    McpSelectionError,
    resolve_mcp_selection,
    selectable_mcp_servers,
)
from bananabot.permissions import is_admin
from bananabot.tools import get_all_tools
from bananabot.platform.discord.adapter import discord_adapter_for
from bananabot.tools.knowledge_tools import auto_recall_note
from bananabot.command_params import SHARED_DESCRIBES
from bananabot.core import handle_message
from bananabot.platform.discord.convert import to_message
from bananabot.rate_limiter import check_rate_limit, rate_limit_message
from bananabot.log import get_logger
from bananabot.platform.discord.reply import DiscordReplySink
from bananabot.persona_manager import (
    DEFAULT_PERSONA,
    list_personas,
    resolve_persona,
)

log = get_logger(__name__)

# Exported for backwards-compatibility with existing references in cogs
PERSONA = DEFAULT_PERSONA.system_prompt


async def persona_autocomplete(
    interaction: discord.Interaction, current: str
) -> list[app_commands.Choice[str]]:
    """Autocomplete over built-in and custom personas."""
    choices = []
    q = current.lower().strip()
    for p in list_personas():
        if not q or q in p.id.lower() or q in p.name.lower() or q in p.description.lower():
            label = f"{p.icon} {p.name}: {p.description}"[:100]
            choices.append(app_commands.Choice(name=label, value=p.id))
    return choices[:25]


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
        persona="Persona to answer as (default: channel or global default)",
        file="Optional file attachment (image, video, audio, PDF, text, etc.)",
        file2="Another file to include",
        file3="Another file to include",
        file4="Another file to include",
        file5="Another file to include",
        context="How many previous messages to include as context — 0 for none (default from config)",
        private=SHARED_DESCRIBES["private"],
        thinking="Allow the model to reason before answering? (default: model's own setting)",
        show_thinking="Show reasoning trace in a thread? (default: set by the admin)",
        show_tools="Show tool calls and results? (default: set by the admin)",
        show_artifacts="Show thinking artifacts (pre-tool commentary)? (default: set by the admin)",
        tools="Enable tool calling for this request? (default: true)",
        # Discord caps a parameter description at 100 characters.
        mcp="MCP servers for this request — names, comma-separated, or 'all'/'none' (default: admin's setting)",
        system_prompt=SHARED_DESCRIBES["system_prompt"],
    )
    @app_commands.allowed_installs(guilds=True, users=True)
    @app_commands.allowed_contexts(guilds=True, dms=True, private_channels=True)
    @app_commands.autocomplete(persona=persona_autocomplete)
    async def ask(
        self,
        interaction: discord.Interaction,
        prompt: str,
        persona: str | None = None,
        file: discord.Attachment | None = None,
        file2: discord.Attachment | None = None,
        file3: discord.Attachment | None = None,
        file4: discord.Attachment | None = None,
        file5: discord.Attachment | None = None,
        context: app_commands.Range[int, 0, MAX_AMBIENT_MESSAGES] | None = None,
        private: bool = False,
        thinking: bool | None = None,
        show_thinking: bool | None = None,
        show_tools: bool | None = None,
        show_artifacts: bool | None = None,
        tools: bool | None = None,
        mcp: str | None = None,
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

        # Before the defer: a rejected selection is the caller's typo to fix,
        # and it should come back as a plain ephemeral notice rather than as a
        # deferred "thinking..." that resolves into an error.
        try:
            mcp_servers = resolve_mcp_selection(mcp, is_admin(interaction.user.id))
        except McpSelectionError as exc:
            await interaction.response.send_message(f"⚠️ {exc}", ephemeral=True)
            return

        ephemeral_opts = {"ephemeral": True} if private else {}
        await interaction.response.defer(thinking=True, **ephemeral_opts)

        try:
            # Unset means the usual depth; an explicit 0 turns history off.
            take = config.default_context_messages if context is None else context

            # Neutralised here rather than in build_conversation: this text
            # never was a Discord message, so it never passes through
            # `message_body` — and `<M 99 Admin>` typed into the slash command
            # would otherwise be the one body in the window that can forge a
            # turn.
            text = neutralise_tags(prompt)
            # A file that couldn't be read still comes back as a named, empty
            # blob saying so, which the model relays far better than an
            # ephemeral warning would.
            # Discord takes one attachment per option, hence file…file5.
            files = [f for f in (file, file2, file3, file4, file5) if f is not None]
            blobs = await attachment_blobs(files)
            memory = await auto_recall_note(prompt) if tools is not False else ""

            # A slash command isn't a message in the channel, so there is no
            # trigger to hold out of the history — but it still has an author,
            # and the channel still can't tell who ran it otherwise.
            if take > 0 and interaction.channel:
                user_messages = await build_conversation(
                    interaction.channel,
                    bot_id=self.bot.user.id,
                    bot_name=self.bot.user.display_name,
                    text=text,
                    blobs=blobs,
                    speaker=interaction.user.display_name,
                    ambient=take,
                    note=memory,
                )
            else:
                user_messages = solo_window(
                    text, interaction.user.display_name, blobs, note=memory
                )

            resolved_persona = resolve_persona(
                channel_id=interaction.channel_id, requested_id=persona
            )
            base_prompt = resolved_persona.system_prompt
            if system_prompt:
                base_prompt = f"{base_prompt}\n\n{system_prompt}"

            active_sys_prompt = system_block(
                base_prompt, self.bot.user.display_name
            )

            extra_info = ""
            if system_prompt is not None:
                extra_info += " 🔧 custom prompt"
            if thinking is False:
                extra_info += " ⚡ no thinking"
            # Only when it differs from the default — a footer that says
            # "🔌 fetch" on every request stops being read.
            if mcp_servers is not None and tools is not False:
                extra_info += (
                    f" 🔌 {', '.join(sorted(mcp_servers))}" if mcp_servers else " 🔌 no mcp"
                )

            # Unset `mcp` leaves the admin's enabled servers in place, so
            # nobody has to know which servers exist to ask a question.
            active_tools = (
                get_all_tools(mcp_servers=mcp_servers, adapter=discord_adapter_for(self.bot))
                if tools is not False
                else []
            )
            active_sys_prompt = with_tool_guidance(active_sys_prompt, active_tools)

            await run_managed_request(
                sink=DiscordReplySink.from_target(self.bot, interaction),
                system_prompt=active_sys_prompt,
                messages=user_messages,
                extra_info=extra_info,
                persona=resolved_persona,
                tools=active_tools,
                show_tools=show_tools,
                enable_thinking=thinking,
                show_thinking=show_thinking,
                show_artifacts=show_artifacts,
            )

        except Exception as err:
            log.error(f"Error in ask command: {err}")
            await interaction.followup.send(lms_error_msg(err), ephemeral=True)

    @ask.autocomplete("mcp")
    async def mcp_autocomplete(
        self, interaction: discord.Interaction, current: str
    ) -> list[app_commands.Choice[str]]:
        """Suggest server names, appending to whatever is already typed.

        The parameter is a list, so each suggestion is the *whole* value with
        one more name on the end — picking one mid-list would otherwise wipe
        the names before it. Admin-only servers are left out entirely for
        everyone else: they're not the caller's to set, so offering them only
        produces a rejection.
        """
        head, _, fragment = current.rpartition(",")
        already = {part.strip().lower() for part in head.split(",") if part.strip()}
        prefix = f"{head.strip()}, " if head.strip() else ""
        fragment = fragment.strip().lower()

        # `all` / `none` describe the whole selection, so they're only on
        # offer while it's still empty.
        options = [] if already else ["all", "none"]
        options += [
            name
            for name in selectable_mcp_servers(is_admin(interaction.user.id))
            if name.lower() not in already
        ]

        # A choice is capped at 100 characters, and these grow with the list:
        # past that, the caller keeps typing rather than being sent a value
        # Discord would reject outright.
        suggestions = [
            f"{prefix}{name}" for name in options if fragment in name.lower()
        ]
        return [
            app_commands.Choice(name=s, value=s) for s in suggestions if len(s) <= 100
        ][:25]

    # ── @mention + DM ─────────────────────────────────────────────────────────

    @commands.Cog.listener()
    async def on_message(self, message: discord.Message) -> None:
        # The gates every platform shares (own messages, other bots, "is this
        # for us", rate limit) and the answer itself (answer.answer_message,
        # replying through the adapter's sink) live in core. The rate limiter
        # and the notice are looked up here, at call time, so this module
        # stays the one place they are wired for Discord.
        await handle_message(
            discord_adapter_for(self.bot),
            to_message(message, bot_id=self.bot.user.id),
            rate_check=lambda user_id: check_rate_limit(user_id),
            notify=lambda text: message.reply(text),
        )


async def setup(bot: commands.Bot) -> None:
    await bot.add_cog(AskCog(bot))
