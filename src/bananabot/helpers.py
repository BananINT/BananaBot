"""
helpers.py — Stateless utility functions shared across cogs.

What the model is *shown* — history, markup, budget — is context.py's job,
not this file's.
"""
from __future__ import annotations

import random
import re
import time
import discord
from typing import TYPE_CHECKING

from bananabot.log import get_logger

if TYPE_CHECKING:
    from bananabot.generation import ActiveOp

log = get_logger(__name__)


# ── Message formatting ────────────────────────────────────────────────────────

def split_message(text: str, max_length: int = 1950) -> list[str]:
    """
    Split a long string into chunks ≤ max_length, respecting Discord markdown
    code blocks so they are not broken mid-block.
    """
    chunks: list[str] = []
    in_code_block = False

    while text:
        if len(text) <= max_length:
            chunk = ("```\n" + text) if in_code_block else text
            chunks.append(chunk)
            break

        split_index = text.rfind("\n", 0, max_length)
        if split_index == -1 or split_index < max_length // 2:
            split_index = text.rfind(" ", 0, max_length)
        if split_index == -1:
            split_index = max_length

        chunk = text[:split_index]
        block_count = len(re.findall(r"```", chunk))
        started_this_chunk = block_count % 2 != 0

        if in_code_block:
            chunk = "```\n" + chunk
        if started_this_chunk:
            in_code_block = not in_code_block
        if in_code_block:
            chunk += "\n```"

        chunks.append(chunk)
        text = text[split_index:].lstrip()

    return chunks


def ensure_closed_markdown(text: str) -> str:
    """Close any unclosed ``` or ** markdown tags."""
    code_blocks = len(re.findall(r"```", text))
    if code_blocks % 2 != 0:
        text += "\n```"

    bold_tags = len(re.findall(r"\*\*", text))
    if bold_tags % 2 != 0:
        text += "**"

    italic_tags = len(re.findall(r"\*", text))
    if italic_tags % 2 != 0:
        text += "*"

    return text


# ── Squeeze preview (long code-block anti-spam) ─────────────────────────────
#
# Only code blocks are ever touched — paragraphs always stream/display raw
# and unchanged. live_view.py decides, the moment a streaming code block
# crosses config.squeeze_code_chars, that it collapses to the one-line
# summary rendered here for the rest of its life, and streams the block
# itself into a snippet-N.<ext> attachment instead. Blocks that close under
# the threshold are shown exactly as generated.

LANG_TO_EXT = {
    "python": "py", "py": "py", "javascript": "js", "js": "js",
    "typescript": "ts", "ts": "ts", "bash": "sh", "sh": "sh", "shell": "sh",
    "json": "json", "yaml": "yaml", "yml": "yaml", "html": "html", "css": "css",
    "sql": "sql", "rust": "rs", "go": "go", "c": "c", "cpp": "cpp", "c++": "cpp",
    "java": "java", "ruby": "rb", "php": "php", "markdown": "md", "md": "md",
    "xml": "xml", "diff": "diff", "toml": "toml",
}


def render_code_squeeze(lang: str, content: str) -> str:
    """One-line summary for a code block over the squeeze threshold.
    Backticks in the snippet are neutralized so they can't break out of the
    inline code span. Uses italics for metadata, never "-# " — that prefix
    is what context.clean_bot_message regex-strips when re-reading the bot's
    own past messages as context; reusing it here would silently truncate
    real content the next time this reply is read back as history."""
    chars = len(content)
    lines = content.count("\n") + 1
    first_line = next((ln.strip() for ln in content.splitlines() if ln.strip()), "")
    snippet = first_line[:60].replace("`", "'")
    if len(first_line) > 60:
        snippet += "…"
    lang_tag = lang or "code"
    return f"💻 `{lang_tag}` — {snippet}… *({chars} chars, {lines} lines)*"


def format_tool_events(events: list[dict] | None) -> str:
    """Format tool calls and results into a CLI-like string for the message
    body. Ignores any "thinking" (reasoning trace) entries — those are only
    ever meant for the thread built by format_thinking_trace()."""
    if not events:
        return ""

    lines = []
    # Map for matching results to calls
    results = {e["id"]: e["content"] for e in events if e["type"] == "result"}

    for e in events:
        if e["type"] == "call":
            name = e.get("name", "unknown")
            args = e.get("args", {})
            arg_strs = [f"{k}={v}" for k, v in args.items()]
            lines.append(f"🔧 **{name}**({', '.join(arg_strs)})")

            result_content = results.get(e["id"])
            if result_content:
                # Truncate very long results
                if len(result_content) > 1000:
                    result_content = result_content[:997] + "..."
                lines.append(f"```\n{result_content}\n```")

    return "\n".join(lines) + "\n\n" if lines else ""


def format_thinking_trace(events: list[dict] | None) -> str:
    """Format a reasoning + tool-call trace for the "thinking" thread, in
    whatever order the events occurred during generation: "thinking"
    (reasoning text), "call", and "result" entries all interleaved."""
    if not events:
        return ""

    lines = []
    results = {e["id"]: e["content"] for e in events if e["type"] == "result"}

    for e in events:
        if e["type"] == "thinking":
            content = e.get("content", "").strip()
            if content:
                lines.append(f"💭 {content}")
        elif e["type"] == "call":
            name = e.get("name", "unknown")
            args = e.get("args", {})
            arg_strs = [f"{k}={v}" for k, v in args.items()]
            lines.append(f"🔧 **{name}**({', '.join(arg_strs)})")

            result_content = results.get(e["id"])
            if result_content:
                if len(result_content) > 1000:
                    result_content = result_content[:997] + "..."
                lines.append(f"```\n{result_content}\n```")

    return "\n\n".join(lines)


# ── Thinking indicator ────────────────────────────────────────────────────────

THINKING_WORDS = [
    # Prep / food
    "Peeling", "Unpeeling", "A-peeling", "Appealing", "Ripening",
    "Overripening", "Bruising", "Spotting", "Freckling", "Browning",
    "Yellowing", "Mashing", "Mushing", "Squishing", "Blending",
    "Smoothie-ing", "Slicing", "Dicing", "Bunching", "Splitting",
    "Split-decision-ing", "Caramelizing", "Flambéing",
    # Banana/peel puns
    "Bananating", "Bananamorphosing", "Bananalyzing", "Bananarama-ing",
    "Bananalogueing", "Top-bananaing", "Unbananable-izing",
    "Bananatomizing", "Bananalicious-ing", "Peel-abrating",
    "Peel-osophizing", "Peel-grimaging",
    # Monkey / chaos
    "Monkeying", "Ape-ing", "Chimping", "Gorilla-ing", "Monkeyshining",
    "Monkeydoodling", "Troop-gathering", "Gorilla-marketing",
    "Ape-prehending", "Barrel-rolling", "Peel-slipping", "Slip-slidin'",
    "Pratfalling", "Clowning", "Going-bananas", "Bonkers-going",
    "Unhinging", "Chaos-summoning",
    # Jungle / tropical
    "Fruit-loopin'", "Junglebogglin'", "Vine-vestigating", "Vine-swinging",
    "Tree-climbing", "Canopy-hopping", "Rainforest-romping", "Palm-swaying",
    # Misc
    "Potassium-boosting", "Electrolyte-replenishing", "Snack-prepping",
    "Bunch-hoarding", "Rotting", "Machete-swinging", "Leaf-rustling",
    "Banana-boating", "Sundae-topping",
]


# Short, internally-coherent animated "acts" — each one a shape/density
# pulse or a two/three-way swap, so it reads as one thing breathing rather
# than unrelated glyphs flickering. One act is picked at random per
# generation (pick_thinking_act()) and held fixed for its whole duration —
# switching acts mid-generation would read as a scene change rather than
# one consistent bit — while the frame within it still cycles quickly.
THINKING_ACTS: list[list[str]] = [
    # Banana breathing
    ["🍌", "🍌🍌", "🍌🍌🍌", "🍌🍌🍌🍌", "🍌🍌🍌", "🍌🍌"],
    # Monkey business (matched see/hear/speak-no-evil trio)
    ["🐒", "🙈", "🙉", "🙊", "🐒"],
    # Monkey journey through the jungle (ping-pongs so it loops smoothly)
    ["🐒🌴🌴🌴", "🌴🐒🌴🌴", "🌴🌴🐒🌴", "🌴🌴🌴🐒", "🌴🌴🐒🌴", "🌴🐒🌴🌴"],
    # Bunch getting eaten — monkey's there from the start, watching its stash shrink
    ["🐒🍌🍌🍌", "🐒🍌🍌", "🐒🍌", "🐒"],
    # Troop gathering — same density pulse as the banana breathing, but monkeys
    ["🐒", "🐒🐒", "🐒🐒🐒", "🐒🐒", "🐒"],
    # Tree bearing fruit — tree anchors the frame, bananas ripen/multiply beside it
    ["🌴🍌", "🌴🍌🍌", "🌴🍌🍌🍌", "🌴🍌🍌", "🌴🍌"],
    # Peekaboo — a face pops out from behind the tree and ducks back
    ["🌴", "🙈🌴", "🐒🌴", "🙈🌴", "🌴"],
    # Breeze through the leaves — low-key filler between the busier acts
    ["🍃", "🍃🍃", "🍃🍃🍃", "🍃🍃", "🍃"],
]

# The frame is the moving part and the word is the caption beside it, so the
# word is deliberately much slower — four frames to a word. FRAME_SECONDS is
# also the rate the animation ticker in generation.py runs at whenever nothing
# is streaming, so an act plays one frame at a time there rather than being
# sampled every few seconds and reading as unrelated glyphs.
FRAME_SECONDS = 1.5
WORD_SECONDS = 6.0

# Discord renders every inline emoji at one width, so a frame's width is its
# emoji count and a short frame can be padded back to the act's longest one.
# Without that the word slides left and right as the act pulses — a caption
# skating about is more movement than the animation it belongs to, and it is
# the thing being read. Five spaces is about an emoji wide in Discord's font;
# a pixel or two out is invisible, a whole emoji of drift is not.
SPACES_PER_EMOJI = 5

# Between the frame and the word. Tabs rather than spaces so the gap reads as
# a column: the frame is a picture and the word is a label, not a sentence.
FRAME_GAP = "\t\t"

# How long a generation can go without producing anything before the indicator
# admits it. Under this, a silent stretch is just latency and saying so would
# be noise; past it the animation on its own claims progress we can't vouch
# for — a tool that has been running for a minute looks exactly like a hang.
STALL_AFTER = 30.0


def pick_thinking_act() -> int:
    """Pick one THINKING_ACTS index at random. Call this once per
    generation and thread the same value through every thinking_status()
    call for it, so the animation stays one consistent bit throughout
    rather than jumping between scenes."""
    return random.randrange(len(THINKING_ACTS))


def _padded(frame: str, act: list[str]) -> str:
    """A frame widened to the act's longest, so the word after it never moves.

    Padding rather than right-alignment: the act should still grow rightwards
    from a fixed point, which is what makes a pulse read as a pulse.
    """
    missing = max(len(other) for other in act) - len(frame)
    return frame + " " * (SPACES_PER_EMOJI * missing)


def thinking_status(act_index: int, stalled_for: float = 0.0) -> str:
    """A live "model is thinking" status line: a small banana/monkey/jungle
    animation ("act") + gerund. `act_index` (from pick_thinking_act(),
    fixed for the whole generation) selects which act plays; the frame
    within it still cycles quickly, and the word keeps changing on its own
    cadence independent of which act is showing.

    `stalled_for` is how long it has been since the generation last produced
    anything (see generation.py's ticker). Past STALL_AFTER the line says so
    and starts counting: the animation is designed to look alive whether or
    not anything is happening, which is the point while a tool runs and a
    liability once "alive" is all it can honestly claim.
    """
    now = time.monotonic()
    act = THINKING_ACTS[act_index % len(THINKING_ACTS)]
    frame = _padded(act[int(now / FRAME_SECONDS) % len(act)], act)
    word = THINKING_WORDS[int(now / WORD_SECONDS) % len(THINKING_WORDS)]
    if stalled_for >= STALL_AFTER:
        return f"{frame}{FRAME_GAP}{word}. *(still going — {int(stalled_for)}s)*"
    return f"{frame}{FRAME_GAP}{word}."


# ── Footer helpers ────────────────────────────────────────────────────────────

def capability_badges(
    used_vision: bool = False,
    reasoning: str = "",
    tool_events: list | None = None,
) -> str:
    """Emoji badges for capabilities actually engaged by this response."""
    badges = []
    if used_vision:
        badges.append("👁️")
    if reasoning and reasoning.strip():
        badges.append("💭")
    if tool_events:
        badges.append("🧰")
    return "".join(badges) or "💬"


def get_footer_text(
    model: str,
    used_vision: bool = False,
    extra_info: str = "",
    tokens: int | None = None,
    tps: float | None = None,
    reasoning: str = "",
    tool_events: list | None = None,
) -> str:
    tag = capability_badges(used_vision, reasoning, tool_events)

    parts = [f"{tag} {model}"]
    if tokens is not None:
        parts.append(f"{tokens} tok")
    if tps is not None and tps > 0:
        parts.append(f"{tps:.1f} tok/s")
    if extra_info:
        parts.append(extra_info)

    return " • ".join(parts)


def get_message_footer(
    model: str,
    used_vision: bool = False,
    extra_info: str = "",
    tokens: int | None = None,
    tps: float | None = None,
    reasoning: str = "",
    tool_events: list | None = None,
) -> str:
    return f"\n-# {get_footer_text(model, used_vision, extra_info, tokens, tps, reasoning, tool_events)}"


# ── Error messages ────────────────────────────────────────────────────────────

def lms_error_msg(err: Exception) -> str:
    from bananabot.engines import engine
    msg = str(err)
    is_connection = "Connection" in type(err).__name__ or "connect" in msg.lower() or "refused" in msg.lower()
    if is_connection:
        return engine.connection_error_hint()
    return f"⚠️ Something went wrong: `{msg}`"


async def send_private_error(
    bot: discord.Client,
    user_id: int,
    error_text: str,
    fallback: discord.Message | None = None,
) -> None:
    """DM the calling user with an error instead of posting it publicly in the
    channel. Falls back to a channel reply only if the DM itself fails (e.g.
    the user has DMs disabled), so the error isn't silently dropped."""
    try:
        user = bot.get_user(user_id) or await bot.fetch_user(user_id)
        await user.send(error_text)
    except Exception:
        if fallback is not None:
            try:
                await fallback.reply(error_text)
            except Exception:
                pass


async def send_cancellation_dms(
    bot: discord.Client,
    op: "ActiveOp",
    channel: discord.abc.Messageable,
) -> None:
    """DM the requester and the aborter about the cancellation."""
    if not op.aborted_by_id:
        return

    channel_name = getattr(channel, "name", None)
    guild = getattr(channel, "guild", None)

    if channel_name and guild:
        location = f"in #{channel_name} of \"{guild.name}\""
    else:
        location = "in DM"

    # DM requester
    try:
        requester = await bot.fetch_user(op.requester_id)
        if op.requester_id == op.aborted_by_id:
            await requester.send(
                f"🗑️ **Forget This Garbage!** Your active operation {location} has been cancelled."
            )
        else:
            await requester.send(
                f"🗑️ **Forget This Garbage!** Your active operation {location} "
                f"was cancelled by **{op.aborted_by_name}**."
            )
    except Exception:
        pass

    # DM aborter (if different)
    if op.aborted_by_id != op.requester_id:
        try:
            aborter = await bot.fetch_user(op.aborted_by_id)
            await aborter.send(
                f"🗑️ **Forget This Garbage!** You cancelled the active operation "
                f"requested by **{op.requester_name}** {location}."
            )
        except Exception:
            pass


def is_abort_error(err: Exception) -> bool:
    """Return True if the error represents a user-requested cancellation."""
    name = type(err).__name__
    msg = str(err)
    return (
        "Abort" in name
        or "Cancel" in name
        or "aborted" in msg.lower()
        or "cancelled" in msg.lower()
    )
