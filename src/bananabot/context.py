"""
context.py — everything that decides what the model is actually shown.

Three jobs that used to be spread across helpers.py (fetching, cleaning) and
generation.py (budgeting), and that only make sense together:

  - **Assembly.** Turning a Discord channel into a conversation.
  - **Markup.** One convention for every block the harness injects.
  - **Budget.** Keeping the whole thing inside the model's context window.

Written for small local models, which changes the goal: the aim is not to
fit as much as possible, it's to send as little as will do. Scroll-back a
7B model doesn't need is not free — it costs window *and* attention, and an
answer drawn from the wrong half of the channel is worse than one drawn
from nothing.

## Shape of a conversation

    [<recent> transcript]  ← one user message, the ambient channel
    [lineage turns]        ← real user/assistant turns, the reply chain
    [current message]      ← what we're answering

Ambient scroll-back is a transcript rather than N chat turns because it
isn't a dialogue: a dozen humans do not map onto the single `user` role,
and pretending they do is what forced every line to be prefixed
"Alice said:" — a sentence fragment models happily complete, hence the
system-prompt rule telling them not to. As one block it costs no
per-message template overhead, carries speaker names honestly, and is the
first thing the budget drops.

A DM has exactly two speakers, so roles *do* map: there the whole thing is
role-native and no name prefixes are needed at all.

## Markup

One convention, `<lowercase tags>`, for everything the harness injects —
see `tag()`. Previously this codebase had three (`--- FOO ---` fences,
`## markdown headings`, and bare `Name said:`), which is worse than any one
of them: a small model can't generalise "these are all data fences", so it
can't reliably tell an instruction from a PDF's contents. Headings were the
worst of the three, because Discord markdown is also the *output* format —
`## Heading` in the prompt is an invitation to answer in headings — and
because a heading has no terminator, so where the injected block ends is
left to inference.

Tags are cheap (`</file>` is ~3 tokens against ~9 for `--- End of Attached
File ---`), unambiguous at both ends, don't collide with the reply's own
markdown, and read as data rather than prose. One system-prompt line covers
the whole scheme, which is also what keeps an uploaded file's contents from
being read as instructions.
"""
from __future__ import annotations

import asyncio
import inspect
import json
import re
from dataclasses import dataclass, field
from typing import Callable, Sequence

import discord

from bananabot.log import get_logger

log = get_logger(__name__)


# ── The message type ──────────────────────────────────────────────────────────

@dataclass
class ChatMessage:
    role: str  # "user" | "assistant" | "system"
    content: str
    images: list[str] = field(default_factory=list)  # base64-encoded
    # Ambient context (the <recent> transcript) rather than part of the
    # exchange being answered. The budget drops these first, and can drop
    # them a line at a time instead of all at once.
    ambient: bool = False


# ── How much to gather ────────────────────────────────────────────────────────
#
# These are conservative on purpose, and they are *not* "as much as fits".
# What fits an 8k window and what helps a 7B model answer are different
# numbers; this file picks the second one.

# Ambient scroll-back, in messages. /ask exposes it as `context:`.
DEFAULT_AMBIENT_MESSAGES = 12
MAX_AMBIENT_MESSAGES = 50
# Per transcript line. A 3000-character paste from four messages ago
# contributes nothing to answering the current one.
AMBIENT_LINE_CHARS = 200
# How far up a reply chain to walk. Each hop past the first costs an API
# fetch, and a chain this long is already an unusual conversation.
LINEAGE_HOPS = 4

# What one image costs in the prompt, roughly. Counting its base64 length
# would overstate it by an order of magnitude — vision models encode an image
# as a few hundred tokens regardless of file size.
IMAGE_TOKENS = 800

# Ceiling on what's held back for the answer. The system prompt caps replies
# at ~1500 characters (~375 tokens), so reserving more than this buys nothing
# and costs context; on a small window the fraction matters more than the
# ceiling, hence the //8.
MAX_RESERVE_TOKENS = 1024


def response_reserve(context_length: int) -> int:
    """Room left for the answer, plus the tool calls and results a
    multi-round generation appends to the conversation."""
    return min(MAX_RESERVE_TOKENS, max(256, context_length // 8))


# ── Markup ────────────────────────────────────────────────────────────────────

def tag(name: str, body: str, /, **attrs: str) -> str:
    """Wrap injected content in the one convention this bot uses.

    The first two parameters are positional-only so that an attribute can be
    called `name` — `tag("file", text, name="notes.pdf")` is the single most
    common call this has, and it collides with the tag's own name otherwise.

    Attribute values have `"` stripped rather than escaped: the model reads
    this, nothing parses it, and a filename with a quote in it breaking the
    tag shape is a worse outcome than a filename missing a character.
    """
    rendered = "".join(
        f' {key}="{str(value).replace(chr(34), "")}"' for key, value in attrs.items() if value
    )
    return f"<{name}{rendered}>\n{body.strip()}\n</{name}>"


def environment_tag(
    target: discord.Interaction | discord.Message | discord.abc.Messageable,
) -> str:
    """Where this request is happening, as one short line.

    Deliberately not a labelled key/value block: "Server Name: X" spends a
    token on a label whose meaning is obvious from the value's position, and
    this rides on every single request.
    """
    if isinstance(target, (discord.Interaction, discord.Message)):
        user = target.user if isinstance(target, discord.Interaction) else target.author
        channel = target.channel
        guild = target.guild
    else:
        user = None
        channel = target
        guild = getattr(target, "guild", None)

    where = f"#{channel.name}" if getattr(channel, "name", None) else "a DM"
    if guild:
        where += f" in {guild.name}"
    if user:
        where += f", asked by {user.display_name}"
    return "\n\n" + tag("env", where)


# ── Reading our own messages back ─────────────────────────────────────────────
#
# A reply in a channel is not the same thing as what the model wrote. The
# harness adds to it: a footer, a squeeze line standing in for a code block,
# a tool-event block, a marker when a generation was cut short or cancelled.
# All of that has to come off before the message is handed back to the model
# as one of its own turns — it can't tell an artifact from its own prose, so
# whatever is left in becomes a pattern it will reproduce. That is not
# hypothetical: the live "🔧 tool(args) — running…" line (since removed, see
# generation.wrapped_on_update) taught a model to write tool calls as text and
# then wait for results that never arrived.
#
# Ordered most specific first — the tool-event rule has to consume its fenced
# result before the bare-fence case can be considered.

_ARTIFACTS = [
    # Footer, and everything after it. Greedy from the first `-# ` line, so a
    # trailing thread link or attachment note goes with it.
    re.compile(r"\n-# [\s\S]*$"),
    # Inline tool-event block: the call line plus the fenced result under it.
    re.compile(r"^🔧 \*\*[^\n]*\n(?:```[^\n]*\n[\s\S]*?\n```[ \t]*\n?)?", re.MULTILINE),
    # Live tool-call summary. No longer emitted, but it is still sitting in
    # the history of every channel where /ask show_tools:true was ever used.
    re.compile(r"^🔧 `[^\n]*` — \*running…\*[ \t]*\n?", re.MULTILINE),
    # Squeezed code block — a description of content, not the content.
    re.compile(r"^💻 `[^`\n]*` — [^\n]*\*\(\d+ chars, \d+ lines\)\*[ \t]*\n?", re.MULTILINE),
    re.compile(r"^⚠️ \*\(Response cut short[^\n]*\)\*[ \t]*\n?", re.MULTILINE),
    re.compile(r"^🗑️ \*Cancelled\.\*[ \t]*\n?", re.MULTILINE),
]


def clean_bot_message(content: str) -> str:
    """Strip harness artifacts from one of our own Discord messages.

    Everything that survives is text the model actually produced. Collapses
    the blank runs the removals leave behind so the turn doesn't read as
    though it had gaps in it.
    """
    for pattern in _ARTIFACTS:
        content = pattern.sub("", content)
    return re.sub(r"\n{3,}", "\n\n", content).strip()


# ── Assembly ──────────────────────────────────────────────────────────────────

def _speaker(message: discord.Message, bot_id: int, bot_name: str) -> str:
    return bot_name if message.author.id == bot_id else message.author.display_name


def _body(message: discord.Message, bot_id: int) -> str:
    """One message's text, as the model should see it — ours cleaned of
    harness decoration, anyone else's verbatim."""
    if message.author.id == bot_id:
        return clean_bot_message(message.content)
    return message.content.strip()


def _transcript_line(message: discord.Message, bot_id: int, bot_name: str) -> str:
    """One `Name: text` line for the ambient block.

    `Name:` rather than `Name said:` — one token cheaper per line, and it
    reads as a log format rather than as speech, which is why models echo it
    far less. Attachments are named but never fetched here: reconstructing a
    PDF nobody is asking about is seconds of latency and thousands of tokens
    for context that exists to be skimmed.
    """
    body = " ".join(_body(message, bot_id).split())
    if len(body) > AMBIENT_LINE_CHARS:
        body = body[:AMBIENT_LINE_CHARS].rstrip() + "…"

    for attachment in message.attachments:
        body += f" [file: {attachment.filename}]"

    return f"{_speaker(message, bot_id, bot_name)}: {body.strip()}"


def _turn(message: discord.Message, bot_id: int, bot_name: str, *, named: bool) -> ChatMessage:
    """One message as a real chat turn. `named` prefixes the speaker, which
    is needed wherever more than two people can talk and pure noise in a DM."""
    is_self = message.author.id == bot_id
    body = _body(message, bot_id)
    if named and not is_self:
        body = f"{message.author.display_name}: {body}"
    return ChatMessage(role="assistant" if is_self else "user", content=body)


def _is_two_party(channel: discord.abc.Messageable) -> bool:
    """True where the user/assistant roles can carry the conversation on
    their own, so nothing needs a speaker prefix."""
    return isinstance(channel, (discord.DMChannel, discord.GroupChannel)) or getattr(
        channel, "guild", None
    ) is None


async def _reply_lineage(
    trigger: discord.Message | None, bot_id: int
) -> list[discord.Message]:
    """The chain of messages `trigger` is replying to, oldest first.

    This is the part of a channel that is unambiguously *this* conversation,
    so it's the part the budget protects. Discord resolves the immediate
    parent for us most of the time; each further hop is a real fetch, which
    is why LINEAGE_HOPS is small.
    """
    if trigger is None:
        return []

    chain: list[discord.Message] = []
    seen: set[int] = {trigger.id}
    current = trigger

    for _ in range(LINEAGE_HOPS):
        reference = current.reference
        if reference is None or reference.message_id in seen:
            break

        parent = reference.resolved if isinstance(reference.resolved, discord.Message) else None
        if parent is None:
            try:
                parent = await current.channel.fetch_message(reference.message_id)
            except Exception as exc:
                log.debug(f"Could not fetch replied-to message: {exc}")
                break

        seen.add(parent.id)
        chain.append(parent)
        current = parent

    chain.reverse()
    return chain


async def _recent_messages(
    channel: discord.abc.Messageable, *, take: int, exclude: set[int], bot_id: int
) -> list[discord.Message]:
    """The last `take` messages worth showing, oldest first."""
    if take <= 0:
        return []

    try:
        # Over-fetch: empties, excluded messages and our own pure-artifact
        # replies are filtered out below and would otherwise leave us short.
        history = [m async for m in channel.history(limit=take + 10)]
    except Exception as exc:
        log.error(f"Failed to fetch channel history: {exc}")
        return []

    kept = [
        m
        for m in reversed(history)
        if m.id not in exclude and (_body(m, bot_id) or m.attachments)
    ]
    return kept[-take:]


async def build_conversation(
    channel: discord.abc.Messageable,
    *,
    bot_id: int,
    bot_name: str,
    current: ChatMessage,
    trigger: discord.Message | None = None,
    ambient: int = DEFAULT_AMBIENT_MESSAGES,
) -> list[ChatMessage]:
    """Everything the model sees, ending with the message being answered.

    `trigger` is the Discord message that caused this request, when there is
    one (@mention, DM) — its reply chain becomes the protected part of the
    conversation. `/ask` has no such message, so it's all ambient.
    """
    exclude = {trigger.id} if trigger else set()
    lineage = await _reply_lineage(trigger, bot_id)
    exclude |= {m.id for m in lineage}

    recent = await _recent_messages(
        channel, take=ambient, exclude=exclude, bot_id=bot_id
    )

    messages: list[ChatMessage] = []
    two_party = _is_two_party(channel)

    if two_party:
        # Two speakers, so the roles say everything a prefix would.
        turns = [
            (_turn(m, bot_id, bot_name, named=False), m)
            for m in sorted(recent + lineage, key=lambda m: m.created_at)
        ]
    else:
        if recent:
            lines = [_transcript_line(m, bot_id, bot_name) for m in recent]
            messages.append(
                ChatMessage(
                    role="user", content=tag("recent", "\n".join(lines)), ambient=True
                )
            )
        turns = [(_turn(m, bot_id, bot_name, named=True), m) for m in lineage]

    # Attachments are read back only for turns, never for the ambient
    # transcript: a reply chain is where someone is actually asking about the
    # file, and it's at most LINEAGE_HOPS messages. Reconstructing every PDF
    # in the last fifty is seconds of latency and thousands of tokens spent
    # on context that exists to be skimmed — the transcript names the file
    # and stops there.
    with_files = [(turn, m.attachments) for turn, m in turns if m.attachments]
    if with_files:
        from bananabot.attachments import merge_attachments

        await asyncio.gather(
            *(merge_attachments(files, turn) for turn, files in with_files)
        )

    messages.extend(turn for turn, _ in turns)
    messages.append(current)
    return _merge_same_role(messages)


def _merge_same_role(messages: list[ChatMessage]) -> list[ChatMessage]:
    """Fold runs of same-role turns into one.

    Chat templates render one header per turn, so three consecutive user
    turns cost three sets of role tokens to say what one turn says — and
    some backends reject the sequence outright. Messages carrying images are
    left alone: merging their text would strand the picture on a different
    turn from the words describing it.
    """
    merged: list[ChatMessage] = []
    for message in messages:
        previous = merged[-1] if merged else None
        can_merge = (
            previous is not None
            and previous.role == message.role
            and not previous.images
            and not message.images
            and not previous.ambient
            and not message.ambient
        )
        if can_merge:
            previous.content = f"{previous.content}\n\n{message.content}".strip()
        else:
            merged.append(message)
    return merged


# ── Budget ────────────────────────────────────────────────────────────────────
#
# Engine-agnostic on purpose. Backends disagree about oversized prompts —
# some return a 400 the engine can recover from, others accept the request,
# process it, generate nothing and never write to the connection — so the
# only reliable place to respect the context window is before the request
# leaves. CONTEXT_LENGTH must therefore match what the backend actually
# serves; claiming more than it does is what produces the silent-hang case.

def estimate_tokens(text: str) -> int:
    """Rough token count: ~4 characters per token. Deliberately crude — it
    only has to be good enough to keep the prompt off the context ceiling,
    and it errs high on code and non-Latin scripts, which is the safe way to
    be wrong."""
    return len(text) // 4


def _estimate_tool_tokens(tools: Sequence[Callable] | None) -> int:
    """Tool definitions are part of the prompt too, and with a dozen tools
    they're far from free."""
    if not tools:
        return 0

    total = 0
    for tool in tools:
        schema = getattr(tool, "__tool_json_schema__", None)
        if schema:
            total += estimate_tokens(json.dumps(schema))
        else:
            doc = inspect.getdoc(tool) or ""
            total += estimate_tokens(getattr(tool, "__name__", "") + doc)
            total += 60  # the parameter schema this gets rendered into
    return total


def _estimate_message_tokens(message: ChatMessage) -> int:
    return estimate_tokens(message.content) + IMAGE_TOKENS * len(message.images) + 4


def _shrink_ambient(message: ChatMessage, room: int) -> ChatMessage | None:
    """The ambient transcript with its oldest lines dropped until it fits.

    All-or-nothing would throw away the entire channel over one line too
    many; scroll-back is exactly the material where the oldest part is the
    least useful, so it degrades line by line instead.
    """
    lines = [
        line
        for line in message.content.splitlines()
        if line.strip() and not line.startswith("<") and not line.startswith("</")
    ]

    while lines:
        candidate = ChatMessage(
            role=message.role, content=tag("recent", "\n".join(lines)), ambient=True
        )
        if _estimate_message_tokens(candidate) <= room:
            return candidate
        lines.pop(0)

    return None


def _ensure_user_first(messages: list[ChatMessage]) -> list[ChatMessage]:
    """Drop leading assistant turns.

    Only reachable when trimming eats the ambient block off the front of a
    conversation that opens on a reply to one of our own messages. Anthropic
    rejects a leading assistant turn outright, and a chat template that
    accepts one renders a conversation the model appears to have started.
    """
    index = 0
    while index < len(messages) and messages[index].role == "assistant":
        index += 1
    return messages[index:] if index else messages


def fit_messages_to_context(
    *,
    system_prompt: str,
    messages: list[ChatMessage],
    tools: Sequence[Callable] | None,
    context_length: int,
    reserve: int | None = None,
) -> list[ChatMessage]:
    """Drop context until the prompt fits the window, oldest first.

    The system prompt, the tool definitions and the final message (the
    actual request being answered) are never dropped — if those alone don't
    fit, there's nothing useful left to trim and the request goes out as-is
    rather than being silently gutted.
    """
    if not messages:
        return messages

    if reserve is None:
        reserve = response_reserve(context_length)

    overhead = estimate_tokens(system_prompt) + _estimate_tool_tokens(tools) + reserve
    budget = context_length - overhead

    # The newest message is the request itself; keep it whatever it costs.
    kept: list[ChatMessage] = [messages[-1]]
    used = _estimate_message_tokens(messages[-1])

    for message in reversed(messages[:-1]):
        cost = _estimate_message_tokens(message)
        if used + cost > budget:
            # Ambient context is the one thing worth keeping a piece of.
            if message.ambient:
                shrunk = _shrink_ambient(message, budget - used)
                if shrunk is not None:
                    kept.append(shrunk)
                    used += _estimate_message_tokens(shrunk)
            break
        kept.append(message)
        used += cost

    kept.reverse()

    if len(kept) < len(messages):
        log.info(
            f"Context budget: kept {len(kept)}/{len(messages)} messages "
            f"(~{used + overhead} of {context_length} tok est)"
        )
    return _ensure_user_first(kept)


# ── Transcript rendering for callers that want text, not a conversation ───────

async def channel_transcript(
    channel: discord.abc.Messageable, *, bot_id: int, bot_name: str, take: int
) -> tuple[str, int]:
    """The last `take` messages as one `Name: text` transcript.

    For /tldr, which summarises a channel rather than talking in it. Shares
    the fetching, artifact-stripping and line format with the ambient block
    above — when this was a second implementation it quietly summarised its
    own footers and tool-output blocks as though they were conversation.
    Lines aren't truncated here: the whole point of the command is that it
    read what was actually said.
    """
    messages = await _recent_messages(channel, take=take, exclude=set(), bot_id=bot_id)
    lines = [
        f"{_speaker(m, bot_id, bot_name)}: {' '.join(_body(m, bot_id).split())}"
        for m in messages
        if _body(m, bot_id)
    ]
    return "\n".join(lines), len(lines)


def truncate(text: str, limit: int, *, label: str = "truncated") -> str:
    """Cap injected text, saying so where it was cut.

    Silent truncation is the failure that matters here: a model shown half a
    document with no marker answers confidently about the half it can't see.
    """
    if len(text) <= limit:
        return text
    return f"{text[:limit].rstrip()}\n…({label})"
