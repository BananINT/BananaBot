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
from typing import TYPE_CHECKING, Any, Iterable

from bananabot.settings.flags import is_footer_enabled
from bananabot.interfaces.engine import ReplyDetails
from bananabot.pipeline.reply_details import tools_from_events
from bananabot.log import get_logger
from bananabot.interfaces.messages import ensure_id, native_int

if TYPE_CHECKING:
    from bananabot.pipeline.generation import ActiveOp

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
    """Close any unclosed ```, **, *, ||, __, ~~ markdown tags."""
    code_blocks = len(re.findall(r"```", text))
    if code_blocks % 2 != 0:
        text += "\n```"

    bold_tags = len(re.findall(r"\*\*", text))
    if bold_tags % 2 != 0:
        text += "**"

    italic_tags = len(re.findall(r"(?<!\*)\*(?!\*)", text))
    if italic_tags % 2 != 0:
        text += "*"

    spoiler_tags = len(re.findall(r"\|\|", text))
    if spoiler_tags % 2 != 0:
        text += "||"

    underline_tags = len(re.findall(r"__", text))
    if underline_tags % 2 != 0:
        text += "__"

    strike_tags = len(re.findall(r"~~", text))
    if strike_tags % 2 != 0:
        text += "~~"

    return text


_ANSI_BLOCK_RE = re.compile(r"```ansi\n([\s\S]*?)(?:```|$)", re.IGNORECASE)


def unescape_ansi_blocks(text: str) -> str:
    """
    In Discord, ```ansi code blocks require raw ESC bytes (\\x1b) to render colors.
    LLMs almost always output literal string escapes like \\u001b, \\033, or \\e.
    This replaces those escape representations with actual byte \\x1b inside ```ansi blocks.
    """
    def _repl(match: re.Match) -> str:
        content = match.group(1)
        is_closed = match.group(0).endswith("```")
        content = re.sub(r"\\(?:u001b|033|e|x1b)", "\x1b", content)
        closer = "```" if is_closed else ""
        return f"```ansi\n{content}{closer}"

    return _ANSI_BLOCK_RE.sub(_repl, text)


_HR_LINE_RE = re.compile(r"^[ \t]*[-*_]{3,}[ \t]*$", re.MULTILINE)
_CODE_BLOCK_RE = re.compile(r"(```[\s\S]*?(?:```|$))")


def strip_horizontal_rules(text: str) -> str:
    """
    Remove horizontal markdown rules (---, ***, ___) outside of code blocks.
    Discord does not render thematic breaks and displays them as literal dashes.
    """
    if not text or ("---" not in text and "***" not in text and "___" not in text):
        return text

    parts = _CODE_BLOCK_RE.split(text)
    for i in range(0, len(parts), 2):
        if not parts[i]:
            continue
        parts[i] = _HR_LINE_RE.sub("", parts[i])
        parts[i] = re.sub(r"\n{3,}", "\n\n", parts[i])

    return "".join(parts)


_CHEVRON_MENTION_RE = re.compile(r"<@([^>\n]+)>")
_CHEVRON_CHANNEL_RE = re.compile(r"<#([^>\n]+)>")
_BARE_CHANNEL_RE = re.compile(r"(?<![\w<#/&?=:;])#([a-zA-Z0-9_\-]+)\b")
_BARE_MENTION_RE = re.compile(r"(?<![\w<])@(&?[a-zA-Z0-9_\-]+(?:\.[a-zA-Z0-9_\-]+)*)\b")
_PROTECTED_SPLIT_RE = re.compile(r"(```[\s\S]*?(?:```|$)|`[^`\n]+`|https?://[^\s>]+)")


def resolve_discord_mentions(
    text: str,
    guild: discord.Guild | None,
    extra_users: Iterable[discord.abc.User] | None = None,
) -> str:
    """
    Resolve user, channel, and role mentions into Discord snowflake IDs.
    Handles both tag-style (<@name>, <@&role>, <#channel>) and bare mentions (@username, @role, #channel).
    Never modifies code blocks, inline code spans, or URLs.
    """
    if not text:
        return text

    if "<@" not in text and "<#" not in text and "@" not in text and "#" not in text:
        return text

    candidates: list[discord.abc.User] = []
    if guild is not None:
        candidates.extend(getattr(guild, "members", []))
    if extra_users:
        candidates.extend(u for u in extra_users if u is not None)

    guild_roles = list(getattr(guild, "roles", [])) if guild else []

    def _resolve_mention_target(val: str) -> str | None:
        raw = val.strip()
        is_role_hint = raw.startswith("&")
        clean = raw.lstrip("@&!").strip()
        if not clean:
            return None

        if clean.isdigit():
            uid = int(clean)
            if is_role_hint:
                return f"<@&{clean}>"
            if guild and guild.get_role(uid):
                return f"<@&{clean}>"
            is_known = (
                (guild and guild.get_member(uid) is not None)
                or any(getattr(u, "id", None) == uid for u in candidates)
            )
            if is_known or len(clean) < 17:
                return f"<@{clean}>"
            # Unrecognized snowflake (17+ digits): resolve to requester if available, else strip
            if extra_users:
                for u in extra_users:
                    if getattr(u, "id", None):
                        return f"<@{u.id}>"
            return ""

        needle = clean.lower()
        if needle in ("everyone", "here"):
            return None

        if is_role_hint:
            for role in guild_roles:
                if role.name.lower() == needle:
                    return f"<@&{role.id}>"
            for member in candidates:
                names = [member.name.lower(), member.display_name.lower()]
                disp = getattr(member, "display_name", "")
                base = re.sub(r"\s*[\(\[\{].*?[\)\]\}]\s*$", "", disp).strip().lower()
                if base and base != disp.lower():
                    names.append(base)
                global_name = getattr(member, "global_name", None)
                if global_name:
                    names.append(global_name.lower())
                if needle in names:
                    return f"<@{member.id}>"
            return None

        for member in candidates:
            names = [member.name.lower(), member.display_name.lower()]
            disp = getattr(member, "display_name", "")
            base = re.sub(r"\s*[\(\[\{].*?[\)\]\}]\s*$", "", disp).strip().lower()
            if base and base != disp.lower():
                names.append(base)
            global_name = getattr(member, "global_name", None)
            if global_name:
                names.append(global_name.lower())
            if needle in names:
                return f"<@{member.id}>"

        for role in guild_roles:
            if role.name.lower() == needle:
                return f"<@&{role.id}>"

        return None

    def _resolve_channel_val(val: str, *, from_tag: bool = False) -> str | None:
        clean = val.strip().lstrip("#")
        if not clean:
            return None

        if clean.isdigit():
            if from_tag:
                return f"<#{clean}>"
            if guild and guild.get_channel(int(clean)):
                return f"<#{clean}>"
            return None

        if not guild:
            return None

        needle = clean.lower()
        for channel in getattr(guild, "channels", []):
            if getattr(channel, "name", "").lower() == needle:
                return f"<#{channel.id}>"
        return None

    def _resolve_prose(chunk: str) -> str:
        # 1. Structured tags: <@...>, <#...>
        def _resolve_tag_mention(match: re.Match) -> str:
            res = _resolve_mention_target(match.group(1))
            return res if res is not None else match.group(0)

        def _resolve_tag_channel(match: re.Match) -> str:
            res = _resolve_channel_val(match.group(1), from_tag=True)
            return res if res is not None else match.group(0)

        chunk = _CHEVRON_MENTION_RE.sub(_resolve_tag_mention, chunk)
        chunk = _CHEVRON_CHANNEL_RE.sub(_resolve_tag_channel, chunk)

        # 2. Candidate display names, base names, global names, and role names
        names_to_replace: list[tuple[str, str]] = []
        first_word_counts: dict[str, int] = {}
        for m in candidates:
            disp = getattr(m, "display_name", "")
            if disp:
                words = disp.split()
                if len(words) > 1 and len(words[0]) >= 3:
                    w = words[0].lower()
                    first_word_counts[w] = first_word_counts.get(w, 0) + 1

        for m in candidates:
            disp = getattr(m, "display_name", "")
            if disp:
                names_to_replace.append((disp, f"<@{m.id}>"))
                # Base name without parenthesized or bracketed suffixes (e.g. "Flo vice-primate (VP)" -> "Flo vice-primate")
                base = re.sub(r"\s*[\(\[\{].*?[\)\]\}]\s*$", "", disp).strip()
                if base and base.lower() != disp.lower() and len(base) >= 2:
                    names_to_replace.append((base, f"<@{m.id}>"))
                # Unique first word if server display name is multi-word
                words = disp.split()
                if len(words) > 1 and len(words[0]) >= 3:
                    w = words[0]
                    if first_word_counts.get(w.lower()) == 1 and w.lower() != base.lower():
                        names_to_replace.append((w, f"<@{m.id}>"))

            gname = getattr(m, "global_name", None)
            if gname and gname.lower() != disp.lower():
                names_to_replace.append((gname, f"<@{m.id}>"))

            uname = getattr(m, "name", "")
            if uname and uname.lower() != disp.lower():
                names_to_replace.append((uname, f"<@{m.id}>"))

        for r in guild_roles:
            rname = getattr(r, "name", "")
            if rname and rname.lower() not in ("@everyone", "@here"):
                names_to_replace.append((rname, f"<@&{r.id}>"))

        names_to_replace.sort(key=lambda x: len(x[0]), reverse=True)
        for name, replacement in names_to_replace:
            pattern = rf"(?<![\w<])@&?{re.escape(name)}(?!\w)"
            chunk = re.sub(pattern, replacement, chunk, flags=re.IGNORECASE)

        # 3. Bare mentions: @username or @role
        def _resolve_bare_mention(match: re.Match) -> str:
            res = _resolve_mention_target(match.group(1))
            return res if res is not None else match.group(0)

        chunk = _BARE_MENTION_RE.sub(_resolve_bare_mention, chunk)

        # 4. Bare channels: #channel-name
        def _resolve_bare_channel(match: re.Match) -> str:
            res = _resolve_channel_val(match.group(1), from_tag=False)
            return res if res is not None else match.group(0)

        chunk = _BARE_CHANNEL_RE.sub(_resolve_bare_channel, chunk)
        return chunk

    parts = _PROTECTED_SPLIT_RE.split(text)
    for i in range(0, len(parts), 2):
        if parts[i]:
            parts[i] = _resolve_prose(parts[i])

    return "".join(parts)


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
    # Also what tells a rendered diagram's or formula's source apart from a
    # code snippet when it is read back out of a message (context._SNIPPET).
    "mermaid": "mmd",
    "math": "tex",
    "table": "md",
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


def render_math_squeeze(content: str) -> str:
    """One-line summary for a `$$…$$` block on its way to becoming a picture.

    No char or line count, unlike render_code_squeeze: nothing here was
    withheld for being too long to read — a formula is short by nature, and it
    is the picture that stands in for it. The source itself stays visible
    because it is all a reader gets if the render fails.

    Same constraint as render_code_squeeze on the markers it may use: this line
    is regex-stripped when the bot reads its own message back as history
    (context._ARTIFACTS), so its shape is load-bearing.
    """
    formula = " ".join(content.split())
    if len(formula) > 120:
        formula = formula[:120] + "…"
    # Backticks neutralized so they can't break out of the inline code span.
    return f"🧮 `{formula.replace('`', chr(39))}`"


def render_table_squeeze(content: str) -> str:
    """One-line summary for a table block on its way to becoming a picture."""
    first_line = next((ln.strip() for ln in content.splitlines() if ln.strip()), "")
    header = first_line[:120].replace("`", "'")
    return f"📊 `{header}`"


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
        elif e["type"] == "artifact":
            content = e.get("content", "").strip()
            if content:
                lines.append(f"💬 **Artifact:**\n> *{content}*")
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
FRAMES_PER_WORD = max(1, round(WORD_SECONDS / FRAME_SECONDS))

# The lit window is markdown bold, and the line is plain message text.
#
# Colour would read better, and Discord has exactly one way to give it to
# part of a line — an ```ansi code block, its markdown having no inline colour
# at all and `-# subtext` grey being all-or-nothing per line. But ANSI in a
# code block is a desktop and web feature. A phone is where that colour
# quietly fails to arrive, and an indicator that animates on one client and
# sits still on another is worse than one that never had colour to lose.
# Bold is in the markdown every client renders.
#
# Two things come back with the code block gone, both accepted rather than
# solved. The line is in a proportional font, so nothing in it can be held
# exactly still by padding — the dots are still padded to their longest, which
# gets close, and the act is last, so the act is all that is left to drift.
# And emoji are large inline images again rather than the text-sized glyphs
# they were inside the box.
_GLOW = "**"
_RESET = "**"

# The glow: a lit window travelling along the word and sliding off its right
# edge. It is positioned by how far through the *word's* life the frame is,
# so every word gets exactly one sweep however long it is, rather than a
# fixed number of characters per frame — which, at four frames to a word,
# would light the first few letters and never reach the rest. Four positions
# is all the motion there is to have: an edit only reaches Discord once a
# frame, so anything between two frames is a position nobody sees.
GLOW_WIDTH = 5

# `. → .. → ... → ..` — a ping-pong rather than a reset, so the dots breathe
# with the act instead of snapping back from three to one. Padded out to the
# longest of them in the line, since these are the one part that must not
# shove what follows around as it cycles.
DOT_CYCLE = (".", "..", "...", "..")
DOT_WIDTH = max(len(dots) for dots in DOT_CYCLE)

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


# ── One clock for the whole line ──────────────────────────────────────────────
#
# Every moving part of the status line — the glow, the dots, the act's frame,
# the caption — is a function of the frame index and nothing else. Two things
# follow, and both are the point.
#
# Rendering twice inside one frame produces the *same string*, so a redundant
# draw costs nothing: LiveView._show already drops an edit whose content
# matches what's displayed, and the embed cogs' single edit per push lands on
# an unchanged embed. While the glow was positioned by the raw clock the line
# was never twice the same, so that check could never fire and every draw
# became a Discord edit — several per visible frame, spending a rate-limit
# budget on sub-frame motion nobody can see.
#
# And a redraw can be *scheduled* against the grid rather than against the
# last edit. Both drivers used to measure "one frame" from whenever they last
# drew, which included the edit's own round trip: ~1.5s of sleep plus a few
# hundred ms of Discord, against a 1.5s grid. The phase slipped a little every
# frame until a whole frame fell between two draws — the act jumping two
# glyphs, the skip the eye actually catches.


def frame_index(at: float | None = None) -> int:
    """Which frame of the animation a moment belongs to.

    Absolute rather than relative to when a generation started: two things
    drawing the same line have to agree about what frame it is, and the only
    clock they share is the wall.
    """
    return int((time.monotonic() if at is None else at) / FRAME_SECONDS)


def seconds_to_next_frame(at: float | None = None) -> float:
    """How long until the next frame begins.

    What an animation ticker should sleep for. Sleeping a flat FRAME_SECONDS
    instead measures from the end of the last draw, so every edit's own
    latency pushes the next tick further off the grid until one frame is
    skipped outright.
    """
    now = time.monotonic() if at is None else at
    return FRAME_SECONDS - (now % FRAME_SECONDS)


def _glowed(word: str, progress: float) -> str:
    """The word with a GLOW_WIDTH window of it lit, `progress` (0–1) of the
    way through one sweep.

    The window starts off the front of the word and finishes off the end of
    it, so the light slides in and out rather than appearing and vanishing
    mid-letter. Both endpoints are therefore *dark* — which is why the caller
    samples the middle of each frame and never 0 or 1.

    Nothing in THINKING_WORDS contains a markdown character, so the word goes
    between the markers unescaped; a word with an underscore in it would need
    escaping before this could wrap part of it.
    """
    start = int(progress * (len(word) + GLOW_WIDTH)) - GLOW_WIDTH
    lit, end = max(start, 0), start + GLOW_WIDTH
    if lit >= end:  # still off the front
        return word
    return f"{word[:lit]}{_GLOW}{word[lit:end]}{_RESET}{word[end:]}"


def thinking_status(act_index: int, stalled_for: float = 0.0) -> str:
    """A live "model is thinking" status line: a gerund with a glow running
    along it, the dots after it breathing, and a small banana/monkey/jungle
    animation ("act") at the end. `act_index` (from pick_thinking_act(),
    fixed for the whole generation) selects which act plays; the frame
    within it still cycles quickly, and the word keeps changing on its own
    cadence independent of which act is showing.

    The word leads and the act trails, which is what keeps the line as still
    as a proportional font allows: the act is the part whose width changes
    most, so everything its pulse would shove about is placed to its left
    instead, and the act itself has nothing to its right to shove.

    `stalled_for` is how long it has been since the generation last produced
    anything (see generation.py's ticker). Past STALL_AFTER the line says so
    and starts counting: the animation is designed to look alive whether or
    not anything is happening, which is the point while a tool runs and a
    liability once "alive" is all it can honestly claim.

    Everything here comes off `step` — the glow included — so the line is one
    string per frame rather than a fresh one per draw. See `frame_index` for
    why that matters more than the sub-frame smoothness it gives up.
    """
    step = frame_index()
    act = THINKING_ACTS[act_index % len(THINKING_ACTS)]
    frame = act[step % len(act)]
    word = THINKING_WORDS[step // FRAMES_PER_WORD % len(THINKING_WORDS)]
    dots = DOT_CYCLE[step % len(DOT_CYCLE)]

    # The middle of the frame, not its edge. A frame stands for the whole
    # interval it covers, and its two edges are the degenerate positions: at
    # 0 the window is still entirely off the front of the word and nothing is
    # lit at all, and at 1 it has slid entirely past the end.
    sweep = (step % FRAMES_PER_WORD + 0.5) / FRAMES_PER_WORD

    line = f"{_glowed(word, sweep)}{dots:<{DOT_WIDTH}}"
    if stalled_for >= STALL_AFTER:
        line += f"  (still going — {int(stalled_for)}s)"
    return f"{line}  {frame}"


# ── Embed conventions ─────────────────────────────────────────────────────────
#
# Two distinct embed styles live in this codebase. Reaching for the wrong one
# out of habit is how one screen ends up looking like it belongs to a
# different bot. The question that picks between them: is this screen
# showing what the bot *is* (its own state, its own config, its own
# commands), or what a model just *said*?
#
# Bot-identity / admin surfaces — /help (platform/discord/cogs/help.py),
# /knowledge add/search/forget (platform/discord/cogs/knowledge.py's
# _kb_embed): a title starting "🍌 BananaBot" ("🍌 BananaBot — Help" and
# "🍌 BananaBot — Knowledge Base" both occur; either is fine, the bot name always
# leads), and a static footer naming the bot and the command
# (bot_identity_footer below). Nothing on these screens comes from a model,
# so nothing needs attributing.
#
# The interactive ones in this group — /admin panel, /knowledge collections
# (admin_panel.py, platform/discord/cogs/knowledge.py's _CollectionsView) — use Components V2
# (a Container's accent_colour) instead of a classic Embed, because a
# button or select next to a classic embed always renders as a separate
# block below the whole thing; putting the listing and its controls in one
# Container keeps them visually one screen. Same BOT_IDENTITY_COLOR and the
# same title/footer idea either way — reach for Components V2 here only
# when the screen actually needs a button or select inline with content,
# not by default.
#
# AI-generated content results — /tldr, /translate (platform/discord/cogs/tldr.py,
# platform/discord/cogs/translate.py): title is just "<emoji> Feature → context", no
# "BananaBot" prefix, one color per feature rather than a shared one (tldr
# is blue, translate is green), and the footer is always get_footer_text()
# below — because unlike the surfaces above, these embeds *are* a model's
# output and have to say which model, how many tokens, and whether it
# reasoned to produce it.
BOT_IDENTITY_COLOR = 0xFFE135


def bot_identity_footer(command: str) -> str:
    """The static footer for a bot-identity embed, e.g. `"BananaBot · /help"`."""
    return f"BananaBot · /{command}"


# ── Footer helpers ────────────────────────────────────────────────────────────

def capability_badges(
    used_vision: bool = False,
    reasoning: str = "",
    tool_events: list | None = None,
) -> str:
    """Emoji badges for capabilities actually engaged by this response; empty
    when there were none."""
    badges = []
    if used_vision:
        badges.append("👁️")
    if reasoning and reasoning.strip():
        badges.append("💭")
    if any(e.get("type") == "call" for e in tool_events or []):
        badges.append("🧰")
    return "".join(badges)


_FOOTER_TOOLS = 3
_FOOTER_TOOL_NAME_CHARS = 30
# A served name that only adds one of these to the requested one is the same
# model: a release date, "latest", a quantisation, a file type.
_VARIANT_SUFFIX = re.compile(
    r"(?:[-@:.](?:\d{4}-\d{2}-\d{2}|\d{4}|\d{6}|\d{8}|latest|i?q\d\w*|gguf))+$", re.IGNORECASE
)


def short_model_name(model: str) -> str:
    """A model id without its provider path or `-GGUF`."""
    name = re.split(r"[/\\]", model.rstrip("/\\"))[-1]
    return re.sub(r"[-.]gguf$", "", name, flags=re.IGNORECASE) or model


def _footer_model(requested: str, served: str | None) -> str:
    if served:
        same = [_VARIANT_SUFFIX.sub("", short_model_name(m)).lower() for m in (requested, served)]
        if same[0] != same[1]:
            return short_model_name(served)
    return short_model_name(requested)


def clean_tool_name(name: object) -> str:
    """A name is whatever the model wrote: keep it from breaking the line, its
    markdown, or pinging anyone."""
    name = re.sub(r"[\s`*~|<>@\[\]\x00-\x1f]+", " ", str(name or "")).strip()
    return name[:_FOOTER_TOOL_NAME_CHARS].rstrip() or "unknown"


def _footer_tools(tools: list[dict]) -> str:
    """`🧰 WebSearch ×3, Bash +1 (1 failed)`: names in order of first use."""
    counts: dict[str, int] = {}
    for tool in tools:
        name = clean_tool_name(tool.get("name"))
        counts[name] = counts.get(name, 0) + 1
    if not counts:
        return ""
    shown = ", ".join(
        f"{name} ×{n}" if n > 1 else name for name, n in list(counts.items())[:_FOOTER_TOOLS]
    )
    if len(counts) > _FOOTER_TOOLS:
        shown += f" +{len(counts) - _FOOTER_TOOLS}"
    failed = sum(1 for tool in tools if tool.get("failed"))
    return f"🧰 {shown} ({failed} failed)" if failed else f"🧰 {shown}"


def is_default_persona(persona: Any) -> bool:
    from bananabot.knowledge.persona_manager import resolve_persona

    return getattr(persona, "id", None) == resolve_persona().id


def get_footer_text(
    model: str,
    used_vision: bool = False,
    extra_info: str = "",
    tokens: int | None = None,
    reasoning: str = "",
    tool_events: list | None = None,
    persona: Any = None,
    *,
    details: "ReplyDetails | None" = None,
) -> str:
    """One line: model, persona, tools, tokens. Everything else is in the
    details card. `details`, when known, adds what the other arguments can't."""
    if not is_footer_enabled():
        return ""

    thinking = None
    thinking_mark = output_mark = ""
    served = None
    if details is not None:
        served = details.served_model
        tokens = details.output_tokens
        output_mark = "~" if details.output_estimated else ""
        thinking = details.thinking_tokens
        thinking_mark = "~" if details.thinking_estimated else ""
        if details.reasoned:
            reasoning = reasoning or "yes"
    tools = (details.tools if details is not None else []) or tools_from_events(tool_events)

    badges = capability_badges(used_vision, reasoning)
    if not badges and not tools:
        badges = "💬"

    parts = [f"{badges} {_footer_model(model, served)}".lstrip()]
    if persona:
        persona_label = getattr(persona, "display_label", None) or str(persona).strip()
        if persona_label:
            parts.append(persona_label)
    if tools:
        parts.append(_footer_tools(tools))
    if tokens:
        count = f"{output_mark}{tokens} tok"
        if thinking:
            count += f" (💭 {thinking_mark}{thinking})"
        parts.append(count)
    if extra_info:
        parts.append(extra_info)

    return " • ".join(parts)


FOOTER_DELIMITER = "\u200b\u2060\u200d\u200b"


def get_message_footer(
    model: str,
    used_vision: bool = False,
    extra_info: str = "",
    tokens: int | None = None,
    reasoning: str = "",
    tool_events: list | None = None,
    persona: Any = None,
    *,
    details: "ReplyDetails | None" = None,
) -> str:
    text = get_footer_text(
        model, used_vision, extra_info, tokens, reasoning, tool_events, persona, details=details
    )
    return f"\n-# {FOOTER_DELIMITER}{text}" if text else ""


# ── Error messages ────────────────────────────────────────────────────────────

def lms_error_msg(err: Exception) -> str:
    from bananabot.engines import engine
    msg = str(err)
    is_connection = "Connection" in type(err).__name__ or "connect" in msg.lower() or "refused" in msg.lower()
    if is_connection:
        return f"⚠️ {engine.connection_error_hint()}"
    return f"⚠️ Something went wrong: `{msg}`"


async def send_private_error(
    bot: discord.Client,
    user_id: int,
    error_text: str,
    fallback: discord.Message | discord.abc.Messageable | None = None,
    view: discord.ui.View | None = None,
) -> discord.Message | None:
    """DM the calling user with an error instead of posting it publicly in the
    channel. Falls back to a channel reply only if the DM itself fails (e.g.
    the user has DMs disabled), so the error isn't silently dropped.

    A message is replied to and a channel is posted in: a request the bot
    raised itself (ChannelTarget — a reminder coming due) has no
    message behind it, and `.reply` on the channel would only fail into the
    same silence this function exists to avoid."""
    error_text = (error_text or "").strip() or "⚠️ An unexpected error occurred."
    try:
        user = bot.get_user(user_id) or await bot.fetch_user(user_id)
        kwargs: dict[str, Any] = {"content": error_text}
        if view is not None:
            kwargs["view"] = view
        return await user.send(**kwargs)
    except Exception:
        if fallback is not None:
            send = getattr(fallback, "reply", None) or getattr(fallback, "send", None)
            if send is None:
                return None
            try:
                kwargs = {"content": error_text}
                if view is not None:
                    kwargs["view"] = view
                return await send(**kwargs)
            except Exception:
                pass
    return None


async def send_cancellation_dms(
    bot: discord.Client,
    op: "ActiveOp",
    channel: discord.abc.Messageable,
) -> None:
    """DM the requester and the aborter about the cancellation."""
    if not op.aborted_by_id:
        return

    def _native(user_id: int | str) -> int:
        # Ids are native ints for Discord requests and may be namespaced
        # strings ("discord:1") when they came through a neutral sink.
        return user_id if isinstance(user_id, int) else native_int(user_id)

    same_person = ensure_id(op.requester_id) == ensure_id(op.aborted_by_id)

    channel_name = getattr(channel, "name", None)
    guild = getattr(channel, "guild", None)

    if channel_name and guild:
        location = f"in #{channel_name} of \"{guild.name}\""
    else:
        location = "in DM"

    # DM requester
    try:
        requester = await bot.fetch_user(_native(op.requester_id))
        if same_person:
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
    if not same_person:
        try:
            aborter = await bot.fetch_user(_native(op.aborted_by_id))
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
