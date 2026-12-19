"""
answer.py — answering a message addressed to the bot, for any platform.

`answer_message` is what the Discord cog's `_answer` used to be, minus every
Discord type: it reads the neutral `Message` the adapter produced, builds the
prompt (history through the adapter's `History` capability or the record),
offers the tools the adapter's capabilities allow, and hands the reply to the
`ReplySink` the adapter made. A new platform gets @mention/DM answers by
implementing an adapter and a sink; nothing here changes.

The prompt text (`system_block`, the tool guidance) lives here too, because it
is the same for every platform; `cogs/ask.py` re-exports it for the callers
that import it from there.
"""
from __future__ import annotations

import re
from typing import Any

from bananabot.attachments import attachment_blobs
from bananabot.audio_state import is_voice_replies_enabled
from bananabot.context import (
    build_conversation,
    message_body,
    tag,
    transcript_guide,
)
from bananabot.generation import run_managed_request
from bananabot.helpers import lms_error_msg
from bananabot.log import get_logger
from bananabot.persona_manager import resolve_persona
from bananabot.platform.adapter import PlatformAdapter
from bananabot.platform.model import Message, split_id
from bananabot.platform.reply import ReplySink
from bananabot.tools import get_all_tools
from bananabot.tools.knowledge_tools import auto_recall_note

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


def system_block(
    persona: str, bot_name: str, markdown: str = "discord"
) -> str:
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
        f"{persona}\n\n{transcript_guide(bot_name, markdown)}",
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


def _native(user_id: str) -> str:
    """The platform's own id inside a namespaced one (what its raw mention
    syntax carries)."""
    try:
        return split_id(user_id)[1]
    except ValueError:
        return user_id


def _mentions_us(adapter: PlatformAdapter, message: Message) -> bool:
    me = adapter.self_user
    native = _native(me.id)
    return (
        any(m.id == me.id for m in message.mentions)
        or f"@{me.name}" in message.text
        or f"<@{native}>" in message.text
        or f"<@!{native}>" in message.text
    )


def strip_own_mention(text: str, adapter: PlatformAdapter) -> str:
    """Take our own @mention out of a message addressed to us.

    Both spellings, because the text may or may not have been through
    the platform's mention resolution by the time it gets here: the raw
    `<@id>` form and the `@Name` one it resolves to. Everyone *else's*
    mentions stay — who a message is addressed to is part of what it says.
    """
    me = adapter.self_user
    text = re.sub(rf"<@!?{re.escape(_native(me.id))}>", "", text)
    return re.sub(rf"@{re.escape(me.name)}(?!\w)", "", text).strip()


async def answer_message(
    adapter: PlatformAdapter, message: Message, sink: ReplySink
) -> None:
    """Answer one message addressed to the bot, replying through `sink`.

    Addressing was already decided (`adapter.is_addressed`); a failure is
    logged and reported privately to the sender rather than raised.
    """
    me = adapter.self_user
    is_mentioned = _mentions_us(adapter, message)

    # A voice message can't hold an @mention, so a voice reply is spoken back
    # (see `speak_reply`).
    is_voice = any(a.is_voice for a in message.attachments)

    # The body the model would see for this message as scroll-back — other
    # people's mentions resolved to @name, anything tag-shaped neutralised —
    # so the question reads the same whether it is being answered now or read
    # back next turn. Ours comes off on top of that: it addressed the bot, it
    # is not part of the question.
    prompt = message_body(message, me.id, me.name)
    if is_mentioned:
        prompt = strip_own_mention(prompt, adapter)
        log.debug("Ping detected from %s", message.author.name)

    has_attachments = bool(message.attachments)
    empty_ping = not prompt and not has_attachments

    log.info(f"Mention/DM from {message.author.name}: {prompt or '(image only)'}")

    try:
        # A ping with nothing in it is the one place the harness writes a
        # body: there is no text to render and no blob to speak for it. An
        # upload with no text needs no such note — the blob under it already
        # says what happened.
        text = prompt
        if empty_ping:
            text = (
                f"({message.author.name} pinged you without saying "
                "anything — say hello)"
            )

        blobs = await attachment_blobs(message.attachments)
        memory = "" if empty_ping else await auto_recall_note(prompt)

        # `trigger` keeps this message from appearing twice — the cleaned form
        # here, and again as the last entry of the history — and is where the
        # current `<M>` gets its ordinal's reply reference when the ping is
        # itself a reply.
        user_messages = await build_conversation(
            adapter=adapter,
            conversation=message.conversation,
            bot_id=me.id,
            bot_name=me.name,
            text=text,
            blobs=blobs,
            speaker=message.author.name,
            trigger=message,
            note=memory,
        )

        active_tools = get_all_tools(adapter=adapter)
        resolved_persona = resolve_persona(channel_id=message.conversation.id)
        active_sys_prompt = with_tool_guidance(
            system_block(resolved_persona.system_prompt, me.name, adapter.limits.markdown),
            active_tools,
        )

        await run_managed_request(
            target=sink,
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
        await sink.notice_private(lms_error_msg(err))
