"""
helpers.py — Stateless utility functions shared across cogs.
"""
from __future__ import annotations

import re
import aiohttp
import discord
from typing import TYPE_CHECKING

from bananabot.log import get_logger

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


# ── Footer helpers ────────────────────────────────────────────────────────────

def get_footer_text(
    model: str,
    used_vision: bool = False,
    extra_info: str = "",
    tokens: int | None = None,
    tps: float | None = None,
) -> str:
    from bananabot.config import config
    if used_vision:
        tag = "👁️"
    elif model == config.fast_model:
        tag = "⚡"
    else:
        tag = "🧠"
    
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
) -> str:
    return f"\n-# {get_footer_text(model, used_vision, extra_info, tokens, tps)}"


# ── Error messages ────────────────────────────────────────────────────────────

def lms_error_msg(err: Exception) -> str:
    from bananabot.config import config
    msg = str(err)
    is_connection = "Connection" in type(err).__name__ or "connect" in msg.lower() or "refused" in msg.lower()
    if is_connection:
        return f"⚠️ Can't reach LM Studio at `{config.lms_host}`. Is it running with the local server enabled?"
    return f"⚠️ Something went wrong: `{msg}`"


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
