"""
cogs/ask.py — /ask slash command, @mention handler, and DM handler.
"""
from __future__ import annotations

import os
import re
from typing import TYPE_CHECKING  # noqa: F401

import discord
from discord import app_commands
from discord.ext import commands

from bananabot.attachments import attachment_blobs
from bananabot.context import (
    DEFAULT_AMBIENT_MESSAGES,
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
from bananabot.command_params import SHARED_DESCRIBES
from bananabot.rate_limiter import check_rate_limit, rate_limit_message
from bananabot.log import get_logger

log = get_logger(__name__)

_GUIDE_PATH = os.path.join(os.path.dirname(__file__), "..", "GUIDE.md")
_guide_cache: str | None = None


# The persona for /ask, @mention and DM — every path that talks rather than
# performing one operation on a piece of text.
#
# The persona only. Everything describing the *harness* — what a tag is, what
# `<M 7 ->3 Alice>` means, what not to write back — is context.transcript_guide,
# appended by `system_prompt()` below to whatever persona is in force, this one
# or a custom `/ask system_prompt:`. The split is by lifetime: this text is the
# character and can be replaced wholesale, that text describes the format the
# renderer actually produces and cannot be dropped without handing the model
# markup nothing explains.
#
# Kept short on purpose. Every token here is spent on every single request, and
# it is aimed at small local models: past roughly a dozen rules they stop
# following the list and start following the last thing they read. Rules are
# phrased as things to do rather than things to avoid — a small model handles
# "answer in one message" far more reliably than "never answer with an offer".
# Prefer deleting a rule over shortening all of them.
#
# Tool policy is GUIDE.md, appended as <TOOLS> on requests that offer tools
# (see with_tool_guidance) — it costs nothing on requests with none, and it is
# the last thing the model reads on the ones that have them. Nothing about
# tools goes here: a rule stated in both places is one rule's worth of
# behaviour at two rules' worth of budget.
#
# CODE exists because the squeeze is invisible from in here. A long block is
# replaced in the sent message by a 💻 summary and a file attachment
# (live_view.py), and a model that reads its own past reply used to find the
# summary where its code had been — so it wrote the summary next time. Both
# halves are repaired now: the summary line is stripped on re-read, and the
# snippet is read back as <CODE> (context._fill_blobs), which is why the line
# can promise the code comes back either way.
PERSONA = (
    "You are BananaBot, a sharp, funny Discord assistant.\n\n"
    "STYLE: Direct, thorough, helpful, opinionated. Jokes welcome, no hedging. "
    "Match the depth to the request — keep simple chat punchy, but provide "
    "complete, detailed answers for complex tasks, explanations, or questions. "
    "If you don't know or lack tools for something, state clearly what is missing "
    "rather than guessing. A long or multi-step request gets fully completed, "
    "never joked away or abandoned halfway.\n\n"
    "FORMAT: Discord markdown: **bold**, *italic*, __underline__, ~~strike~~, ||spoiler||, "
    "# headers (H1-H3), -# subtext, > quotes, - lists, [links](url), <url> (hides preview). "
    "Discord tags: @username to ping, #channel to link, <t:unix:style> for dynamic timestamps. "
    "No HTML, and no ![](url) images.\n\n"
    "CODE: Write code as a real fenced block, however long. It's turned into "
    "a file for you automatically and still comes back to you as <CODE>. "
    "Never write that summary yourself, and never describe code instead of "
    "writing it."
)


# Sits with the harness description rather than in the persona for the same
# reason the CODE rule exists: what happens to the block is invisible from
# inside. The model writes a fenced block, and what lands in the channel is a
# summary line and a picture.
DIAGRAM_RULE = (
    "DIAGRAMS: For anything with a shape — a flow, a sequence, a hierarchy, a "
    "state machine — write a ```mermaid block. It is rendered to an image and "
    "attached to your reply for you, so talk about it as a picture that is "
    "already there, and never say you can't draw one."
)

# Same reasoning as DIAGRAM_RULE, and the same shape: what the model writes is
# not what lands in the channel. Discord renders no math whatsoever, so the
# inline half of this is a plain prohibition — there is no picture to promise
# there, an attachment can only hang under a message and never mid-sentence.
MATH_RULE = (
    "MATHS: A $$...$$ block is rendered to an image and attached to your reply "
    "for you, so use one for any equation worth looking at, and talk about it "
    "as a picture that is already there. Never write $...$ inline — Discord "
    "renders no maths at all and it reaches the channel as literal dollar "
    "signs. Inline, write it in plain Unicode instead: x², H₂O, √2, π, ≈, ≤, "
    "∑, ∫, θ, α, →, ·, ½."
)


def system_block(persona: str, bot_name: str) -> str:
    """The persona and the harness guide, as one `<SYSTEM>` block.

    Wrapped here rather than where it's used, because generation.py appends
    `<ENV>` to whatever it is handed: `<SYSTEM>` has to be closed before that,
    and before `<TOOLS>`, or the whole prompt reads as one open tag.

    The guide goes last, unconditionally, which puts the description of the
    format immediately before the thing it describes — and means a custom
    `/ask system_prompt:` replaces the character without taking the format
    description with it. What the harness does to a reply — collapsing a
    diagram into a picture — travels with it, for the same reason.
    """
    return tag(
        "SYSTEM",
        f"{persona}\n\n{DIAGRAM_RULE}\n\n{MATH_RULE}\n\n{transcript_guide(bot_name)}",
    )


def build_tool_guidance(active_families: set[str]) -> str:
    """Build the <TOOLS> guidance text specifically tailored to the active tool families.

    If no tool families are active, returns an empty string.
    """
    if not active_families:
        return ""

    blocks: list[str] = []

    # Knowledge
    if "knowledge" in active_families:
        blocks.append(
            "Your memory of past conversations lives in the knowledge base. Search it, "
            "not guess, for any name, acronym or term you can't explain from this "
            "conversation — check list_knowledge_collections first if a specific collection "
            "might fit better than general. Store what's worth keeping past today, "
            "whether or not anyone asked you to."
        )

    # General tool execution rules
    blocks.append(
        "Call a tool immediately instead of offering to. Continue calling tools until "
        "the entire task is completely finished before giving your final answer. Ask "
        "the user only for what no tool can get you. Never write <call> or any tag to "
        "fake one.\n\n"
        "Execute tools silently without intermediate commentary. Do not narrate your "
        "step-by-step thoughts, tool selection, or retry attempts to the user while calling "
        "tools. Speak to the user ONLY in your final response after all tool executions are "
        "finished.\n\n"
        "A task that takes many tool calls — moving several entries between "
        "collections, researching multiple sources, or executing multi-step workflows — "
        "must execute all of them. Never quit partway with a refusal or a joke because "
        "the rest looked like effort; that's not a style choice, it's the task not done.\n\n"
        "Synthesize tool results thoroughly and explain findings clearly. Do not dump "
        "raw unformatted payloads, but do not omit relevant facts, steps, or details."
    )

    # Reminders
    if "reminders" in active_families:
        blocks.append(
            "You can wait. Asked to say something later, call set_reminder — it comes back "
            "to you when it's due, in this channel, so say it's set and move on. Never "
            "offer to keep something in mind yourself; between messages you have no mind."
        )

    # Image
    if "image" in active_families:
        blocks.append(
            "You can draw. Asked for a picture, call generate_image — it is attached to "
            "your reply for you, so talk about it as if it's already there.\n\n"
            "Never write ![](url), a bare image link, or an <IMAGE name></IMAGE> tag to "
            "show a picture — none of them render as an actual image, the last one is "
            "harness markup and not something you can produce. To show one you didn't "
            "generate (from a search result, a page you fetched), call attach_image with "
            "its direct URL instead; it's attached to your reply the same way."
        )

    # Music
    if "music" in active_families:
        blocks.append(
            "You can play music. Asked for a song or to set a mood, call "
            "list_music_tracks first, pick a title from what it returns, then call "
            "play_music with that title — it is attached to your reply for you, so talk "
            "about it as if it's already there."
        )

    # History
    if "history" in active_families:
        blocks.append(
            "You can't see an <IMAGE name></IMAGE> or <FILE name></FILE> with nothing between "
            "its tags — it was mentioned or attached in this channel but not included in "
            "your prompt. If you need to inspect an attachment (image, text file, code, or PDF), "
            "call recall_attachment with that exact name."
        )

    # Search & Time
    search_active = "search" in active_families
    time_active = "time" in active_families
    if search_active and time_active:
        blocks.append(
            "Asked what someone said earlier, who someone is, or looking for a channel or role, "
            "call search_messages, find_member, find_channel, or find_role rather than guessing. "
            "For a dynamic timestamp tag, call get_timestamp."
        )
    elif search_active:
        blocks.append(
            "Asked what someone said earlier, who someone is, or looking for a channel or role, "
            "call search_messages, find_member, find_channel, or find_role rather than guessing."
        )
    elif time_active:
        blocks.append("For a dynamic timestamp tag, call get_timestamp.")

    # Web
    if "web" in active_families:
        blocks.append(
            'Searching the web, use category="it" for programming, technical libraries, or '
            'GitHub repositories, category="news" for recent events, and pass time_range '
            '("day", "week", "month") when recency matters. When reading a long webpage or '
            'looking for a specific topic, pass focus="topic or keyword" to fetch_webpage to '
            "extract the most relevant sections directly."
        )

    # Sandbox
    if "sandbox" in active_families:
        blocks.append(
            "You have access to a secure, persistent code execution sandbox. When asked to write, "
            "run, debug, or verify code, or when working on software projects:\n"
            "- Check existing projects with sandbox_list_workspaces or create a named project with sandbox_create_project.\n"
            "- Use sandbox_write_file to write or update code, scripts, or configuration files.\n"
            "- Use sandbox_run_bash to execute commands, run scripts, run tests, or install packages. Always test code in the sandbox rather than guessing its output.\n"
            "- Files and projects in workspaces persist across restarts, so you can continue building on existing work."
        )

    # General closing rule
    blocks.append(
        "Before deciding you can't, try another combination of tools — the direct "
        "one failing doesn't mean every path does. If you genuinely can't — no tool "
        "for it, every combination failed, you're not sure — say so and say why: "
        'name the tool and what went wrong, not just "I can\'t". Not wanting to isn\'t '
        "in that list. Never claim to have done it anyway."
    )

    return "\n\n".join(blocks)


def with_tool_guidance(prompt: str, tools: list) -> str:
    """Append the local tool guide as `<TOOLS>`, describing only the tool
    families actually present.

    Without them it describes capabilities the model doesn't have, which is
    worse than saying nothing. When no tool families are present, the tools
    explanations block is empty.
    """
    if not tools:
        return prompt

    from bananabot.tools import TOOL_FAMILIES

    tool_names = {getattr(t, "__name__", "") for t in tools}
    active_families = set()
    for fam_name, fam_tools in TOOL_FAMILIES.items():
        fam_tool_names = {getattr(ft, "__name__", "") for ft in fam_tools}
        if any(t in fam_tools for t in tools) or bool(tool_names & fam_tool_names):
            active_families.add(fam_name)

    if not active_families:
        return prompt

    guide = build_tool_guidance(active_families)
    return f"{prompt}\n\n{tag('TOOLS', guide)}" if guide else prompt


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
        file="Optional file attachment (image, PDF, text, etc.)",
        context=f"How many previous messages to include as context — 0 for none (default: {DEFAULT_AMBIENT_MESSAGES})",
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
    async def ask(
        self,
        interaction: discord.Interaction,
        prompt: str,
        file: discord.Attachment | None = None,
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
            take = DEFAULT_AMBIENT_MESSAGES if context is None else context

            # Neutralised here rather than in build_conversation: this text
            # never was a Discord message, so it never passes through
            # `message_body` — and `<M 99 Admin>` typed into the slash command
            # would otherwise be the one body in the window that can forge a
            # turn.
            text = neutralise_tags(prompt)
            # A file that couldn't be read still comes back as a named, empty
            # blob saying so, which the model relays far better than an
            # ephemeral warning would.
            blobs = await attachment_blobs([file] if file else [])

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
                )
            else:
                user_messages = solo_window(
                    text, interaction.user.display_name, blobs
                )

            active_sys_prompt = system_block(
                system_prompt or PERSONA, self.bot.user.display_name
            )

            extra_info = "🔧 custom prompt" if system_prompt is not None else ""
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
                get_all_tools(mcp_servers=mcp_servers)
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
            )

            active_tools = get_all_tools()
            active_sys_prompt = with_tool_guidance(
                system_block(PERSONA, self.bot.user.display_name), active_tools
            )

            await run_managed_request(
                bot=self.bot,
                target=message,
                system_prompt=active_sys_prompt,
                messages=user_messages,
                extra_info="",
                tools=active_tools,
                show_tools=None,
                enable_thinking=None,
                show_thinking=None,
                show_artifacts=None,
            )

        except Exception as err:
            log.error(f"Error in mention/DM: {err}")
            await send_private_error(self.bot, message.author.id, lms_error_msg(err), fallback=message)


async def setup(bot: commands.Bot) -> None:
    await bot.add_cog(AskCog(bot))
