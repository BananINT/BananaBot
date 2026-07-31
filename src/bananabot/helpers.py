"""
helpers.py — Stateless utility functions shared across cogs.
"""
from __future__ import annotations

import re
import aiohttp
import asyncio
import discord
from typing import TYPE_CHECKING

from bananabot.log import get_logger
from bananabot.lms import LmsMessage

if TYPE_CHECKING:
    from bananabot.lms import ActiveOp

log = get_logger(__name__)


# ── Image downloading ─────────────────────────────────────────────────────────

async def download_image_as_base64(url: str) -> str | None:
    """Download an image URL and return it as a base64-encoded string."""
    try:
        async with aiohttp.ClientSession() as session:
            async with session.get(url) as resp:
                resp.raise_for_status()
                data = await resp.read()
                import base64
                return base64.b64encode(data).decode("utf-8")
    except Exception as exc:
        log.error(f"Failed to download image {url}: {exc}")
        return None


# ── File processing ───────────────────────────────────────────────────────────

def get_environment_context(target: discord.Interaction | discord.Message | discord.TextChannel | discord.Thread | discord.abc.Messageable) -> str:
    """Return a string containing Discord context for the LLM system prompt."""
    if isinstance(target, discord.Interaction):
        user = target.user
        channel = target.channel
        guild = target.guild
    elif isinstance(target, discord.Message):
        user = target.author
        channel = target.channel
        guild = target.guild
    else:
        user = None
        channel = target
        guild = getattr(target, "guild", None)

    ctx = ["\n\n--- Current Environment Context ---"]
    if user:
        ctx.append(f"Requesting User: {user.display_name} (ID: {user.id})")
    else:
        ctx.append("Requesting User: Unknown")

    if guild:
        ctx.append(f"Server Name: {guild.name}")
    else:
        ctx.append("Server Name: Direct Message (No Server)")

    if channel:
        if hasattr(channel, "name"):
            ctx.append(f"Channel Name: #{channel.name}")
        if hasattr(channel, "type"):
            ctx.append(f"Channel Type: {channel.type.name}")

    ctx.append("--- End of Environment Context ---")
    return "\n".join(ctx)

async def _build_context_messages(
    channel: discord.abc.Messageable,
    bot_id: int,
    exclude_id: int | None = None,
    limit: int = 15,
    take: int = 10,
) -> list[LmsMessage]:
    """Fetch recent channel messages and convert them to LmsMessage objects."""
    messages: list[LmsMessage] = []
    try:
        history = [m async for m in channel.history(limit=limit)]
        filtered = [
            m for m in reversed(history)
            if m.id != exclude_id and (m.content.strip() or m.attachments)
        ][-take:]

        # Collect all attachment processing tasks
        processing_tasks = []
        message_attachments = [] # List of (message_index, attachments)

        for i, m in enumerate(filtered):
            is_self = m.author.id == bot_id
            if is_self:
                content = re.sub(r"\n-# [\s\S]*$", "", m.content).strip()
                role = "assistant"
            else:
                if not m.content.strip() and m.attachments:
                    content = f"{m.author.display_name} sent an attachment."
                else:
                    content = f"{m.author.display_name} said: {m.content}"
                role = "user"

            msg = LmsMessage(role=role, content=content)
            messages.append(msg)

            if m.attachments:
                message_attachments.append((i, m.attachments))
                for a in m.attachments:
                    processing_tasks.append(process_attachment(a))

        if processing_tasks:
            results = await asyncio.gather(*processing_tasks, return_exceptions=True)
            
            # Re-map results back to their messages
            res_idx = 0
            for msg_idx, atts in message_attachments:
                for _ in atts:
                    res = results[res_idx]
                    if isinstance(res, tuple):
                        extracted_text, b64 = res
                        if extracted_text:
                            messages[msg_idx].content += f"\n\n{extracted_text}"
                        if b64:
                            messages[msg_idx].images.append(b64)
                    res_idx += 1

    except Exception as exc:
        log.error(f"Failed to fetch channel history: {exc}")
    return messages

async def process_attachment(attachment: discord.Attachment) -> tuple[str | None, str | None]:
    """
    Process a Discord attachment based on its type.
    Returns a tuple: (extracted_text, image_b64)
    """
    if not attachment.content_type:
        return None, None

    try:
        if attachment.content_type.startswith("image/"):
            b64 = await download_image_as_base64(attachment.url)
            
            # Optional: Try OCR if tesseract is available
            extracted_text = None
            try:
                import io
                import base64
                from PIL import Image
                import pytesseract
                
                img_bytes = base64.b64decode(b64)
                img = Image.open(io.BytesIO(img_bytes))
                # Check if tesseract is installed by running a dummy call
                # We do this once or just try-except
                ocr_text = pytesseract.image_to_string(img).strip()
                if ocr_text:
                    extracted_text = f"--- OCR from Image ({attachment.filename}) ---\n{ocr_text}\n--- End of OCR ---"
            except Exception:
                # Silently fail if tesseract is not installed or image is invalid
                pass
                
            return extracted_text, b64

        elif attachment.content_type == "application/pdf":
            async with aiohttp.ClientSession() as session:
                async with session.get(attachment.url) as resp:
                    resp.raise_for_status()
                    data = await resp.read()
                    
                    import io
                    from pypdf import PdfReader
                    
                    reader = PdfReader(io.BytesIO(data))
                    text = ""
                    for page in reader.pages:
                        page_text = page.extract_text()
                        if page_text:
                            text += page_text + "\n"
                    
                    if text.strip():
                        return f"--- Attached PDF Content ({attachment.filename}) ---\n{text.strip()}\n--- End of PDF ---", None
                    return f"(The PDF file {attachment.filename} appeared to be empty or only contained images)", None

        elif (
            attachment.content_type.startswith("text/") 
            or attachment.filename.endswith((".py", ".js", ".ts", ".md", ".json", ".yaml", ".yml", ".txt", ".c", ".cpp", ".h", ".rs", ".go"))
        ):
            async with aiohttp.ClientSession() as session:
                async with session.get(attachment.url) as resp:
                    resp.raise_for_status()
                    text = await resp.text()
                    if text.strip():
                        return f"--- Attached File Content ({attachment.filename}) ---\n{text.strip()}\n--- End of File ---", None
                    return f"(The file {attachment.filename} is empty)", None

    except Exception as exc:
        log.error(f"Failed to process attachment {attachment.filename}: {exc}")
        return f"(Error processing attachment {attachment.filename}: {exc})", None

    return None, None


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
    "Accomplishing", "Actioning", "Actualizing", "Architecting", "Baking",
    "Beaming", "Beboppin'", "Befuddling", "Billowing", "Blanching",
    "Bloviating", "Boogieing", "Boondoggling", "Booping", "Bootstrapping",
    "Brewing", "Burrowing", "Calculating", "Canoodling", "Caramelizing",
    "Cascading", "Catapulting", "Cerebrating", "Channeling", "Channelling",
    "Choreographing", "Churning", "Clauding", "Coalescing", "Cogitating",
    "Combobulating", "Composing", "Computing", "Concocting", "Considering",
    "Contemplating", "Cooking", "Crafting", "Creating", "Crunching",
    "Crystallizing", "Cultivating", "Deciphering", "Deliberating",
    "Determining", "Dilly-dallying", "Discombobulating", "Doing", "Doodling",
    "Drizzling", "Ebbing", "Effecting", "Elucidating", "Embellishing",
    "Enchanting", "Envisioning", "Evaporating", "Fermenting",
    "Fiddle-faddling", "Finagling", "Flambeing", "Flibbertigibbeting",
    "Flowing", "Flummoxing", "Fluttering", "Forging", "Forming",
    "Frolicking", "Frosting", "Gallivanting", "Galloping", "Garnishing",
    "Generating", "Germinating", "Gitifying", "Grooving", "Gusting",
    "Harmonizing", "Hashing", "Hatching", "Herding", "Honking",
    "Hullaballooing", "Hyperspacing", "Ideating", "Imagining", "Improvising",
    "Incubating", "Inferring", "Infusing", "Ionizing", "Jitterbugging",
    "Julienning", "Kneading", "Leavening", "Levitating", "Lollygagging",
    "Manifesting", "Marinating", "Meandering", "Metamorphosing", "Misting",
    "Moonwalking", "Moseying", "Mulling", "Mustering", "Musing",
    "Nebulizing", "Nesting", "Newspapering", "Noodling", "Nucleating",
    "Orbiting", "Orchestrating", "Osmosing", "Perambulating", "Percolating",
    "Perusing", "Philosophising", "Photosynthesizing", "Pollinating",
    "Pondering", "Pontificating", "Pouncing", "Precipitating",
    "Prestidigitating", "Processing", "Proofing", "Propagating",
    "Puttering", "Puzzling", "Quantumizing", "Razzle-dazzling",
    "Razzmatazzing", "Recombobulating", "Reticulating", "Roosting",
    "Ruminating", "Sauteing", "Scampering", "Schlepping", "Scurrying",
    "Seasoning", "Shenaniganing", "Shimmying", "Simmering", "Skedaddling",
    "Sketching", "Slithering", "Smooshing", "Sock-hopping", "Spelunking",
    "Spinning", "Sprouting", "Stewing", "Sublimating", "Swirling",
    "Swooping", "Symbioting", "Synthesizing", "Tempering", "Thinking",
    "Thundering", "Tinkering", "Tomfoolering", "Topsy-turvying",
    "Transfiguring", "Transmuting", "Twisting", "Undulating", "Unfurling",
    "Unravelling", "Vibing", "Waddling", "Wandering", "Warping",
    "Whatchamacalliting", "Whirlpooling", "Whirring", "Whisking",
    "Wibbling", "Working", "Wrangling", "Zesting", "Zigzagging",
]


# Blooming star/flower frames, cycled alongside the word — similar in spirit
# to Claude Code's CLI spinner.
THINKING_EMOJIS = ["✢", "✳", "✻", "✽", "❀", "✿", "❃", "✦"]


def thinking_status(partial_reasoning: str = "") -> str:
    """A live "model is thinking" status line: a randomly picked flower/star
    frame + gerund (Claude Code style), followed by the reasoning streamed
    so far. Refreshed every time this is called (the caller is already
    throttled between live-update calls)."""
    import random
    text = f"{random.choice(THINKING_EMOJIS)} {random.choice(THINKING_WORDS)}:"
    partial_reasoning = partial_reasoning.strip()
    if partial_reasoning:
        text += f" {partial_reasoning}"
    return text[:1950]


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
