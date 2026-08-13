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

The whole window — the channel and the message being answered — is **one
`user` turn**, in the order the channel actually happened:

    Alice: anyone got the deploy script
    BananaBot: ops/deploy.sh, yes
    Alice: thanks            ← the message being answered, last

Not one turn per message, and in particular *never* an `assistant` turn
for one of our own past replies. A history rendered as real roles taught
the model to imitate the transcript instead of answering it: every
assistant turn in the window showed it a `↳ quote` line and a
`BananaBot:` prefix as an example of its own output, so it wrote them —
and, being shown a channel log rather than a turn, it ran past where its
own turn ended and wrote the next speaker's line too. One turn removes the
example: there is no assistant-position text in the window at all, and the
boundaries between speakers are in the content, where no chat template can
mangle them.

Roles do not disappear from the codebase — a generation that calls a tool
still appends real `assistant`/`tool` turns (`_Payload.add_assistant_tool_calls`)
— only the channel history stops using them.

There used to be a further split: an ambient `<recent>` transcript plus the
reply chain lifted out of it into real turns. It cost more than it bought:

  - **It made the prompt unstable.** The messages pulled into the chain
    depended on which message was being answered, so two questions in the
    same channel a minute apart shared almost no prefix. A flat history
    changes only by being appended to, which is exactly the shape a KV
    cache can reuse: same channel, same opening tokens, no re-read of the
    scroll-back on every request.
  - **It made the same message look different depending on the route.** A
    message reached through a reply carried its full text and its files; a
    message one line above it in the same channel was a truncated line in a
    tagged blob.

Every message renders the same way, and what a split encoded structurally
is now written on the message itself: what it replies to on the line above
(`↳`), the reactions it drew on the line below. Speakers are always named,
ours included, because a name is the only thing left saying who spoke.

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

import json
import re
from dataclasses import dataclass, field
from typing import Callable, Sequence

import discord

from bananabot.engine_payloads import describe_tool
from bananabot.log import get_logger

log = get_logger(__name__)


# ── The message type ──────────────────────────────────────────────────────────

@dataclass
class Window:
    """The channel and the message being answered, before they are one string.

    Kept structured until the budget has had its say: the whole window is a
    single turn, so trimming means dropping entries from the *front of the
    turn's own content* rather than dropping turns. `history` is one rendered
    block per scroll-back message, oldest first; `current` is the message
    being answered and is never dropped.
    """

    history: list[str]
    current: str

    def render(self) -> str:
        return "\n".join([*self.history, self.current])


@dataclass
class ChatMessage:
    role: str  # "user" | "assistant" | "system"
    content: str
    images: list[str] = field(default_factory=list)  # base64-encoded
    # The structure `content` was rendered from, when this turn is a whole
    # window. Set only by build_conversation, and read only by the budget,
    # which is the one thing that needs to take the turn apart again.
    window: Window | None = None


# ── How much to gather ────────────────────────────────────────────────────────
#
# These are conservative on purpose, and they are *not* "as much as fits".
# What fits an 8k window and what helps a 7B model answer are different
# numbers; this file picks the second one.

# Ambient scroll-back, in messages. /ask exposes it as `context:`.
DEFAULT_AMBIENT_MESSAGES = 12
MAX_AMBIENT_MESSAGES = 50
# Per history line. A 3000-character paste from four messages ago
# contributes nothing to answering the current one. The message being
# answered is never subject to this — it arrives as `current`, whole.
AMBIENT_LINE_CHARS = 200
# The quoted head of a replied-to message, on the `↳` line. Short on
# purpose: it says *which* message, and that message is usually a few lines
# further up in full.
REPLY_EXCERPT_CHARS = 80
# Replies pointing outside the fetched window cost one API fetch each, so
# only this many are resolved; the rest render without their quote.
MAX_REPLY_FETCHES = 4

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

    The place only, never who asked. This sits within the first few dozen
    tokens of every prompt, so anything per-user in it invalidates the
    prefix cache for a channel each time a different person speaks — and it
    would be saying twice what the conversation already says, since every
    message carries its speaker's name.
    """
    if isinstance(target, (discord.Interaction, discord.Message)):
        channel = target.channel
        guild = target.guild
    else:
        channel = target
        guild = getattr(target, "guild", None)

    where = f"#{channel.name}" if getattr(channel, "name", None) else "a DM"
    if guild:
        where += f" in {guild.name}"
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
    # Consumes the rest of the line, not just trailing space: live_view appends
    # " — attached as `snippet-N.ext`" after the char/line count
    # (live_view._squeeze_line), and a rule that stopped at the count left that
    # fragment behind as a line of its own. A dangling "— attached as
    # `snippet-1.py`" is worse than the whole summary was: it reads as prose the
    # model wrote, so the model writes it too — instead of the code.
    re.compile(r"^💻 `[^`\n]*` — [^\n]*\*\(\d+ chars, \d+ lines\)\*[^\n]*\n?", re.MULTILINE),
    re.compile(r"^⚠️ \*\(Response cut short[^\n]*\)\*[ \t]*\n?", re.MULTILINE),
    re.compile(r"^🗑️ \*Cancelled\.\*[ \t]*\n?", re.MULTILINE),
]


def _strip_self_prefix(content: str, name: str) -> str:
    """Drop a `Name:` opener the model wrote for itself.

    Assembly puts our name on our own turns (`_transcript_line`), because a
    model reading a dozen speakers needs to know which one it is. The cost is
    that every assistant turn in the window demonstrates the `BananaBot: …`
    shape, and the system prompt's one line asking for no prefix loses to a
    dozen demonstrations of the opposite.

    When it loses, the prefix is in the Discord message, so the next read of
    the channel prefixes it again — `BananaBot: BananaBot: …`, a shape that
    appears nowhere in the channel and that the model then copies, deeper each
    turn. Stripping it here is what stops it compounding: the name on the line
    is ours to add, so a second one is an artifact like any other.

    Leading only. A reply that quotes `BananaBot: ...` further down is quoting
    something, not mislabeling itself.
    """
    if not name:
        return content

    prefix = f"{name}:"
    while content[: len(prefix)].casefold() == prefix.casefold():
        content = content[len(prefix) :].lstrip()
    return content


def clean_bot_message(content: str, *, name: str = "") -> str:
    """Strip harness artifacts from one of our own Discord messages.

    Everything that survives is text the model actually produced, minus the
    speaker label assembly is about to add back (`name`). Collapses the blank
    runs the removals leave behind so the turn doesn't read as though it had
    gaps in it.
    """
    for pattern in _ARTIFACTS:
        content = pattern.sub("", content)
    content = re.sub(r"\n{3,}", "\n\n", content).strip()
    return _strip_self_prefix(content, name)


# ── Assembly ──────────────────────────────────────────────────────────────────

def _speaker(message: discord.Message, bot_id: int, bot_name: str) -> str:
    return bot_name if message.author.id == bot_id else message.author.display_name


def _body(message: discord.Message, bot_id: int, bot_name: str = "") -> str:
    """One message's text, as the model should see it — ours cleaned of
    harness decoration, anyone else's verbatim."""
    if message.author.id == bot_id:
        return clean_bot_message(message.content, name=bot_name)
    return message.content.strip()


def _transcript_line(message: discord.Message, bot_id: int, bot_name: str) -> str:
    """One `Name: text` line.

    `Name:` rather than `Name said:` — one token cheaper per line, and it
    reads as a log format rather than as speech, which is why models echo it
    far less. Attachments are named but never fetched here: reconstructing a
    PDF nobody is asking about is seconds of latency and thousands of tokens
    for context that exists to be skimmed. The one file that *is* read is the
    one on the message being answered, which arrives through `current`.
    """
    body = " ".join(_body(message, bot_id, bot_name).split())
    if len(body) > AMBIENT_LINE_CHARS:
        body = body[:AMBIENT_LINE_CHARS].rstrip() + "…"

    for attachment in message.attachments:
        body += f" [file: {attachment.filename}]"

    return f"{_speaker(message, bot_id, bot_name)}: {body.strip()}"


def _reply_line(parent: discord.Message, bot_id: int, bot_name: str) -> str:
    """The `↳` line naming what a message is answering.

    A quote of the head of the parent rather than an id: an id is a number
    the model can't resolve to anything, while the first few words are what
    a human scrolling past would use to place the reply. The parent is
    usually a few lines above in full, so this only has to identify it.
    """
    body = " ".join(_body(parent, bot_id, bot_name).split())
    if not body and parent.attachments:
        body = f"[file: {parent.attachments[0].filename}]"
    if len(body) > REPLY_EXCERPT_CHARS:
        body = body[:REPLY_EXCERPT_CHARS].rstrip() + "…"
    return f"↳ {_speaker(parent, bot_id, bot_name)}: {body}".rstrip()


def _reaction_line(message: discord.Message) -> str:
    """The reactions a message drew, as one bracketed line, or "".

    Reactions are the channel's cheapest signal — the answer everyone
    agreed with, the joke that landed — and they are invisible in message
    text. Custom emoji render as `:name:` because their `<:name:id>` form
    is three tokens of id the model can do nothing with.
    """
    parts = []
    for reaction in getattr(message, "reactions", None) or []:
        emoji = getattr(reaction, "emoji", None)
        name = getattr(emoji, "name", None)
        label = f":{name}:" if name else str(emoji)
        count = getattr(reaction, "count", 0) or 0
        parts.append(f"{label} x{count}" if count > 1 else label)
    return f"[{', '.join(parts)}]" if parts else ""


def _entry(
    message: discord.Message,
    bot_id: int,
    bot_name: str,
    *,
    parent: discord.Message | None = None,
) -> str:
    """One message's block in the window: what it answers, what it says,
    what it drew.

        ↳ Alice: quelqu'un a vu le repo ?
        Bob: ouais je regarde
        [👍 x2]

    Ours renders exactly like anyone else's, name included. It used to carry
    the `assistant` role instead, which is what taught the model to write the
    transcript back at us — see this module's docstring.
    """
    lines = []
    if parent is not None:
        lines.append(_reply_line(parent, bot_id, bot_name))
    lines.append(_transcript_line(message, bot_id, bot_name))
    reactions = _reaction_line(message)
    if reactions:
        lines.append(reactions)

    return "\n".join(lines)


async def _resolve_parents(
    messages: list[discord.Message], *, budget: int = MAX_REPLY_FETCHES
) -> dict[int, discord.Message]:
    """Map message id → the message it replies to, for those we can reach.

    Free when the parent is in the window we already fetched, or when
    Discord resolved it for us. Anything else costs a round trip, so only
    `budget` of them are chased and the rest render with no `↳` line —
    a missing quote is a smaller loss than a slow reply.
    """
    known = {m.id: m for m in messages}
    parents: dict[int, discord.Message] = {}
    fetches = 0

    for message in messages:
        reference = getattr(message, "reference", None)
        parent_id = getattr(reference, "message_id", None) if reference else None
        if parent_id is None or parent_id == message.id:
            continue

        parent = known.get(parent_id)
        if parent is None:
            resolved = getattr(reference, "resolved", None)
            if isinstance(resolved, discord.Message):
                parent = resolved
        if parent is None and fetches < budget:
            fetches += 1
            try:
                parent = await message.channel.fetch_message(parent_id)
            except Exception as exc:
                log.debug(f"Could not fetch replied-to message: {exc}")
        if parent is not None:
            parents[message.id] = parent

    return parents


async def _recent_messages(
    channel: discord.abc.Messageable,
    *,
    take: int,
    exclude: set[int],
    bot_id: int,
    bot_name: str = "",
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
        if m.id not in exclude and (_body(m, bot_id, bot_name) or m.attachments)
    ]
    return kept[-take:]


async def build_conversation(
    channel: discord.abc.Messageable,
    *,
    bot_id: int,
    bot_name: str,
    current: ChatMessage,
    speaker: str | None = None,
    trigger: discord.Message | None = None,
    ambient: int = DEFAULT_AMBIENT_MESSAGES,
) -> list[ChatMessage]:
    """Everything the model sees, as one `user` turn ending with the message
    being answered.

    The history is the channel as it happened — no message treated
    differently for having been reached through a reply — so the opening of
    this prompt is the same for every request in the channel until the next
    message lands. That is what makes it worth a backend's prefix cache.

    `current` is the message being answered, already cleaned by its caller
    (mentions stripped, files read). It is the one message rendered from
    something other than channel history, because for `/ask` there is no
    channel message to render: `speaker` names whoever is asking, and
    `trigger` — when the request came from a real message — supplies the
    `↳` line for what that message was replying to.

    One turn, not one per message: see this module's docstring for what the
    per-message roles were teaching the model to write.
    """
    # Only the trigger is held out, because `current` is its cleaned form.
    # Everything else in the window renders, reply chain or not.
    exclude = {trigger.id} if trigger else set()
    recent = await _recent_messages(
        channel, take=ambient, exclude=exclude, bot_id=bot_id, bot_name=bot_name
    )

    parents = await _resolve_parents(recent)
    history = [_entry(m, bot_id, bot_name, parent=parents.get(m.id)) for m in recent]

    # The current message gets the same shape as every line above it: what
    # it answers, then who is speaking. Written here rather than by each
    # caller, which is how the two entry points used to disagree about
    # whether the asker was named at all.
    head = []
    if trigger is not None:
        parent = (await _resolve_parents([trigger], budget=1)).get(trigger.id)
        if parent is not None:
            head.append(_reply_line(parent, bot_id, bot_name))
    if speaker:
        current.content = f"{speaker}: {current.content}"
    if head:
        current.content = "\n".join(head + [current.content])

    window = Window(history=history, current=current.content)
    return [
        ChatMessage(
            role="user",
            content=window.render(),
            images=current.images,
            window=window,
        )
    ]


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
    they're far from free.

    Counted off the same `ToolSchema` the engines put on the wire rather than
    from a second reading of the docstring. That second reading billed the
    whole docstring plus a flat 60 for a parameter schema it never looked at,
    which came out ~20% over the real thing — and every token of the excess is
    scroll-back this function then drops for no reason.
    """
    if not tools:
        return 0

    total = 0
    for tool in tools:
        schema = describe_tool(tool)
        total += estimate_tokens(schema.name + schema.description)
        total += estimate_tokens(json.dumps(schema.parameters))
    return total


def _estimate_message_tokens(message: ChatMessage) -> int:
    return estimate_tokens(message.content) + IMAGE_TOKENS * len(message.images) + 4


def _fit_window(
    message: ChatMessage, window: Window, budget: int
) -> ChatMessage:
    """Trim the oldest entries out of a whole-window turn until it fits.

    The turn is the conversation, so there is nothing to drop *around* it —
    what leaves is the front of its own content, one scroll-back entry at a
    time. `window.current` is the request being answered and stays whatever
    it costs.
    """
    dropped = 0
    while window.history:
        if _estimate_message_tokens(message) <= budget:
            break
        window.history.pop(0)
        dropped += 1
        message = ChatMessage(
            role=message.role,
            content=window.render(),
            images=message.images,
            window=window,
        )

    if dropped:
        log.info(
            f"Context budget: dropped the {dropped} oldest messages from the "
            f"window (~{_estimate_message_tokens(message)} tok est left)"
        )
    return message


def fit_messages_to_context(
    *,
    system_prompt: str,
    messages: list[ChatMessage],
    tools: Sequence[Callable] | None,
    context_length: int,
    reserve: int | None = None,
) -> list[ChatMessage]:
    """Drop context until the prompt fits the window, oldest first.

    The system prompt, the tool definitions and the message being answered
    are never dropped — if those alone don't fit, there's nothing useful
    left to trim and the request goes out as-is rather than being silently
    gutted.

    Trimming is per message, which is the granularity that matters: the
    channel degrades by losing its oldest message, not by losing all of its
    scroll-back over one line too many. A conversation built by
    `build_conversation` is a single turn holding the whole window, so that
    happens inside it (`_fit_window`); anything else — the one-shot
    commands, which send a single message — degrades by losing whole turns.
    """
    if not messages:
        return messages

    if reserve is None:
        reserve = response_reserve(context_length)

    overhead = estimate_tokens(system_prompt) + _estimate_tool_tokens(tools) + reserve
    budget = context_length - overhead

    window = messages[-1].window
    if window is not None:
        return [*messages[:-1], _fit_window(messages[-1], window, budget)]

    # The newest message is the request itself; keep it whatever it costs.
    kept: list[ChatMessage] = [messages[-1]]
    used = _estimate_message_tokens(messages[-1])

    for message in reversed(messages[:-1]):
        cost = _estimate_message_tokens(message)
        if used + cost > budget:
            break
        kept.append(message)
        used += cost

    kept.reverse()

    if len(kept) < len(messages):
        log.info(
            f"Context budget: kept {len(kept)}/{len(messages)} messages "
            f"(~{used + overhead} of {context_length} tok est)"
        )
    return kept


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
    messages = await _recent_messages(
        channel, take=take, exclude=set(), bot_id=bot_id, bot_name=bot_name
    )
    lines = [
        f"{_speaker(m, bot_id, bot_name)}: {' '.join(_body(m, bot_id, bot_name).split())}"
        for m in messages
        if _body(m, bot_id, bot_name)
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
