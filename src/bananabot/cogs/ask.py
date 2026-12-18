"""
cogs/ask.py — /ask slash command, @mention handler, and DM handler.
"""
from __future__ import annotations

import re
from typing import TYPE_CHECKING, Any  # noqa: F401

import discord
from discord import app_commands
from discord.ext import commands

from bananabot.attachments import attachment_blobs
from bananabot.audio_state import is_voice_replies_enabled
from bananabot.bot_chat_state import is_bot_replies_enabled
from bananabot.config import config
from bananabot.context import (
    MAX_AMBIENT_MESSAGES,
    build_conversation,
    message_body,
    neutralise_tags,
    solo_window,
    tag,
    transcript_guide,
)
from bananabot.helpers import (
    lms_error_msg,
    send_private_error,
)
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
from bananabot.rate_limiter import check_rate_limit, rate_limit_message
from bananabot.log import get_logger
from bananabot.persona_manager import (
    DEFAULT_PERSONA,
    list_personas,
    resolve_persona,
)

log = get_logger(__name__)

# Tool policy is TOOL_GUIDANCE, appended as <TOOLS> on requests that offer tools
# (see with_tool_guidance) — it costs nothing on requests with none, and it is
# the last thing the model reads on the ones that have them. Individual tool
# capabilities and schemas ride on each tool's native declaration; nothing
# about individual tools goes here.
#
# CODE exists because the squeeze is invisible from in here. A long block is
# replaced in the sent message by a 💻 summary and a file attachment
# (live_view.py), and a model that reads its own past reply used to find the
# summary where its code had been — so it wrote the summary next time. Both
# halves are repaired now: the summary line is stripped on re-read, and the
# snippet is read back as a code block (context._fill_blobs), which is why the line
# can promise the code comes back either way.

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


def system_block(persona: str, bot_name: str) -> str:
    """The persona and the harness guide, as one `<SYSTEM>` block.

    Wrapped here rather than where it's used, because generation.py appends
    `<ENV>` to whatever it is handed: `<SYSTEM>` has to be closed before that,
    and before `<TOOLS>`, or the whole prompt reads as one open tag.

    The guide goes last, unconditionally, which puts the description of the
    format immediately before the thing it describes — and means a custom
    `/ask system_prompt:` replaces the character without taking the format
    description with it.
    """
    return tag(
        "SYSTEM",
        f"{persona}\n\n{transcript_guide(bot_name)}",
    )


TOOL_GUIDANCE = (
    "Call a tool only when the reply needs something you don't have. Banter, jokes "
    "and casual chat get a direct reply with no tool calls. If the message is about "
    "an attachment whose content was omitted, fetch that attachment by its id first "
    "rather than guessing what it shows. The window is usually enough; look further "
    "back in the channel only when the message depends on something you can't see. "
    "Use as many calls as the task needs: \"find X\" often means listing or searching "
    "first, then acting on what came back. "
    "For bulk data (long lists, files, many pages), filter and count with code "
    "instead of reading it by eye, say which rule you applied, and before trusting "
    "an empty result check that the rule catches an example you know should match. "
    "If a tool fails, times out, or returns an error, do not repeat the identical call. "
    "Adjust arguments, attempt an alternative approach, or explain what is missing. "
    "Formulate your final response only after all required tool calls have completed, "
    "and always finish with a reply to the last <M>."
)

# One line per capability, added only when a tool that provides it is offered,
# so the prompt never points at something disabled. Keyed by the tool names
# that provide it; worded by capability rather than by tool name, since the
# schemas already carry the names and an admin can rename nothing here.
_CAPABILITY_HINTS: list[tuple[frozenset[str], str]] = [
    (
        frozenset({"recall", "remember"}),
        "Memory: when a message involves a person, this server, an earlier decision, "
        "a running joke or someone's preferences, check your saved memory before "
        "answering. When someone shares a lasting fact or preference, or asks you to "
        "remember something, save it.",
    ),
    (
        frozenset({"search_discord", "find_channel", "find_member"}),
        "Discord: questions about who said what, what's in a channel, pins, links, "
        "members or roles are answered by looking them up in the server, never by "
        "saying you can't see it. Chain lookups: resolve the channel, member or role "
        "first, pass its id or tag to the next lookup, and page further back when the "
        "answer isn't in what you read. Files and images in messages a lookup found "
        "can be opened by their id, wherever they were posted.",
    ),
    (
        frozenset({"catch_up"}),
        "Summaries: \"what did I miss\", \"tldr\", a recap of a channel, a debate or a "
        "day, or notes written from a discussion: read the whole stretch in one call "
        "with the catch-up lookup rather than summarising only your window.",
    ),
    (
        frozenset({"list_reminders", "cancel_reminder"}),
        "Reminders: you can list and cancel the requester's own reminders, not only set them.",
    ),
    (
        frozenset({"watch_video"}),
        "Video links (YouTube, Instagram, TikTok, X, Reddit…): watch the video itself "
        "with the video tool; a web page fetch only sees the page around it.",
    ),
    (
        frozenset({"web_search"}),
        "News, prices, versions, recent events or anything you're unsure of: search the "
        "web rather than answer from memory.",
    ),
    (
        frozenset({"sandbox_run_bash"}),
        "Code execution runs as an unprivileged user with no sudo or apt; pip and npm "
        "install into your home and work. If one package won't install, switch library "
        "or approach rather than giving up or retrying the same command.",
    ),
]


def build_tool_guidance(active_families: Any = None, tools: list | None = None) -> str:
    """Build the <TOOLS> guidance text for active tools.

    Returns the tool guidance string if tools are present, or empty string if not.
    """
    if active_families is not None and not active_families:
        return ""
    names = {getattr(t, "__name__", "") for t in (tools or [])}
    hints = [hint for providers, hint in _CAPABILITY_HINTS if names & providers]
    return "\n\n".join([TOOL_GUIDANCE, *hints])


def with_tool_guidance(prompt: str, tools: list) -> str:
    """Append the tool guidance as `<TOOLS>` when tools are present.

    Tool capabilities and schemas are provided natively by each tool's
    function declaration; the prompt adds the general policy and one line per
    capability that is actually on offer.
    """
    if not tools:
        return prompt
    return f"{prompt}\n\n{tag('TOOLS', build_tool_guidance(tools=tools))}"


def _strip_own_mention(text: str, bot_user: discord.ClientUser) -> str:
    """Take our own @mention out of a message addressed to us.

    Both spellings, because the text may or may not have been through
    `clean_content` by the time it gets here: the raw `<@id>` form and the
    `@DisplayName` one it resolves to. Everyone *else's* mentions stay — who
    a message is addressed to is part of what it says.
    """
    text = re.sub(rf"<@!?{bot_user.id}>", "", text)
    return re.sub(rf"@{re.escape(bot_user.display_name)}(?!\w)", "", text).strip()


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
        show_thinking="Show reasoning trace in a thread? (default: from admin panel)",
        show_tools="Show tool calls and results? (default: from admin panel)",
        show_artifacts="Show thinking artifacts (pre-tool commentary)? (default: from admin panel)",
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
                bot=self.bot,
                target=interaction,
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
        # Never our own messages, whatever the settings — that would be the
        # bot answering itself. Other bots get through only when the admin
        # allows it, and then only the same way a person does: by @mentioning
        # us (or in a DM).
        if message.author.id == self.bot.user.id:
            return
        from_bot = message.author.bot
        if from_bot and not is_bot_replies_enabled():
            return

        is_dm = not message.guild or isinstance(message.channel, discord.DMChannel)
        
        # More robust mention detection
        is_mentioned = (
            self.bot.user in message.mentions 
            or f"<@{self.bot.user.id}>" in message.content 
            or f"<@!{self.bot.user.id}>" in message.content
        )

        # A voice message can't hold an @mention, so replying to one of ours
        # with a voice note has to count as addressing us — otherwise there
        # is no way to talk to the bot by voice in a server at all.
        is_voice = any(a.is_voice_message() for a in message.attachments)
        resolved = getattr(message.reference, "resolved", None) if message.reference else None
        is_voice_reply = is_voice and getattr(getattr(resolved, "author", None), "id", None) == self.bot.user.id

        if not is_dm and not is_mentioned and not is_voice_reply:
            return

        # The body the model would see for this message as scroll-back —
        # other people's mentions resolved to @name, anything tag-shaped
        # neutralised — so the question reads the same whether it is being
        # answered now or read back next turn. Ours comes off on top of that:
        # it addressed the bot, it is not part of the question.
        prompt = message_body(message, self.bot.user.id, self.bot.user.display_name)
        if is_mentioned:
            prompt = _strip_own_mention(prompt, self.bot.user)
            log.debug("Ping detected from %s", message.author.display_name)

        has_attachments = bool(message.attachments)

        empty_ping = not prompt and not has_attachments

        # Check rate limit
        allowed, retry_after = await check_rate_limit(message.author.id)
        if not allowed:
            # A bot is told nothing: the notice would ping it, and a bot that
            # answers pings is exactly what got it rate-limited — the reply
            # would just keep the two of us going back and forth.
            if from_bot:
                log.info("Rate-limited bot %s, ignoring its ping", message.author.display_name)
                return
            await message.reply(rate_limit_message(retry_after))
            return

        log.info(f"Mention/DM from {message.author.display_name}: {prompt or '(image only)'}")

        try:
            # A ping with nothing in it is the one place the harness writes
            # a body: there is no text to render and no blob to speak for it.
            # An upload with no text needs no such note — the blob under it
            # already says what happened.
            text = prompt
            if empty_ping:
                text = (
                    f"({message.author.display_name} pinged you without saying "
                    "anything — say hello)"
                )

            blobs = await attachment_blobs(message.attachments)
            memory = "" if empty_ping else await auto_recall_note(prompt)

            # `trigger` keeps this message from appearing twice — the cleaned
            # form here, and again as the last entry of the channel history —
            # and is where the current `<M>` gets its ordinal's reply
            # reference when the ping is itself a reply.
            user_messages = await build_conversation(
                message.channel,
                bot_id=self.bot.user.id,
                bot_name=self.bot.user.display_name,
                text=text,
                blobs=blobs,
                speaker=message.author.display_name,
                trigger=message,
                note=memory,
            )

            active_tools = get_all_tools(adapter=discord_adapter_for(self.bot))
            channel_id = getattr(message.channel, "id", None)
            resolved_persona = resolve_persona(channel_id=channel_id)
            active_sys_prompt = with_tool_guidance(
                system_block(resolved_persona.system_prompt, self.bot.user.display_name), active_tools
            )

            await run_managed_request(
                bot=self.bot,
                target=message,
                system_prompt=active_sys_prompt,
                messages=user_messages,
                extra_info="",
                persona=resolved_persona,
                tools=active_tools,
                show_tools=None,
                enable_thinking=None,
                show_thinking=None,
                show_artifacts=None,
                speak_reply=is_voice and is_voice_replies_enabled(),
            )

        except Exception as err:
            log.error(f"Error in mention/DM: {err}")
            await send_private_error(self.bot, message.author.id, lms_error_msg(err), fallback=message)


async def setup(bot: commands.Bot) -> None:
    await bot.add_cog(AskCog(bot))
