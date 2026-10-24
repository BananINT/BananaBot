"""
tools/history_tools.py — pulling attachments back out of scroll-back.

context.py deliberately never sends the model a scroll-back attachment's
content or pixels (the "named, never fetched" rule) — attachments cost
latency and window budget whether or not anyone ends up asking about them,
so build_conversation renders them as empty `<IMAGE name></IMAGE>` or
`<FILE name></FILE>` tag pairs: something existed, you weren't given it.
This module provides the on-demand escape hatch: `recall_attachment` asks
for one by name, and this tool retrieves it — text and PDF documents have
their content returned directly as text, while images have their pixels
spliced back into the conversation turn and OCR text extracted.
"""
from __future__ import annotations

from contextvars import ContextVar
from typing import NamedTuple

import discord

from bananabot.log import get_logger

log = get_logger(__name__)

# How far back to look for the named attachment. Deep enough to reach past
# the ambient window the model was shown (context.DEFAULT_AMBIENT_MESSAGES),
# since the whole point is reaching an image the current window dropped or
# never carried; bounded so a bogus name doesn't walk the entire channel.
HISTORY_SEARCH_LIMIT = 200


class ReloadedImage(NamedTuple):
    name: str
    data: str  # base64


_pending: ContextVar[list[ReloadedImage] | None] = ContextVar(
    "bananabot_pending_reloads", default=None
)


def start_collecting() -> None:
    """Open a fresh holding area for this request. Called by generation.py
    at the top of a request, same as image_tools.start_collecting."""
    _pending.set([])


def take_pending() -> list[ReloadedImage]:
    """Hand over everything reloaded since the last call, and reset.

    Called once per tool round by the engines that support splicing (not
    once per whole request), so an image reloaded early in a multi-round
    generation is spliced in for the very next round rather than sitting
    unused until the reply is already written.
    """
    images = _pending.get() or []
    _pending.set([])
    return images


_IMAGE_EXTS = (".png", ".jpg", ".jpeg", ".gif", ".webp", ".bmp")


def _is_image(attachment: discord.Attachment) -> bool:
    ctype = (attachment.content_type or "").lower()
    fname = attachment.filename.lower()
    return ctype.startswith("image/") or fname.endswith(_IMAGE_EXTS)


def _is_pdf(attachment: discord.Attachment) -> bool:
    ctype = (attachment.content_type or "").lower()
    fname = attachment.filename.lower()
    return ctype == "application/pdf" or fname.endswith(".pdf")


def _normalize_name(name: str) -> str:
    cleaned = (name or "").strip().strip("\"'").strip("<>").strip()
    if cleaned in ("FILE", "IMAGE"):
        return ""
    if cleaned.startswith("FILE ") or cleaned.startswith("IMAGE "):
        parts = cleaned.split(None, 1)
        cleaned = parts[1].strip() if len(parts) > 1 else ""
    if cleaned.startswith("name="):
        cleaned = cleaned[5:].strip("\"'")
    return cleaned


async def recall_attachment(
    filename: str, offset: int = 0, max_chars: int = 8000
) -> str:
    """
    Retrieve any file, document, code, or image attached to a recent message in
    this channel when you've only seen it named.

    An empty tag pair like <FILE name></FILE> or <IMAGE name></IMAGE> in history
    means the attachment exists in this channel but was omitted from your prompt.
    Call this with that exact filename to inspect it:
      - For text files, code, and PDFs: returns the document's text content.
      - For images: brings the picture back into view and extracts OCR text.

    Args:
        filename: The attachment's filename, exactly as it appears in the tag.
        offset: Character offset to start reading from for text files (defaults to 0).
        max_chars: Maximum characters to return for text files (defaults to 8000).
    """
    import asyncio
    import os
    from bananabot.attachments import (
        _ocr_text,
        _pdf_text,
        download_attachment_bytes,
        download_image_as_base64,
    )
    from bananabot.context import tag
    from bananabot.tools.discord_context import current

    ctx = current()
    if ctx.channel is None:
        log.warning("recall_attachment called outside a bound request; refusing it.")
        return "Error: no channel to search from here."

    clean_name = _normalize_name(filename)
    if not clean_name:
        return "Error: no filename given — use the name from the attachment's tag."

    try:
        offset_val = max(0, int(offset))
    except (TypeError, ValueError):
        offset_val = 0

    try:
        max_chars_val = max(100, int(max_chars))
    except (TypeError, ValueError):
        max_chars_val = 8000

    target_attachment: discord.Attachment | None = None
    recent_names: list[str] = []
    clean_lower = clean_name.lower()
    clean_stem = os.path.splitext(clean_lower)[0]

    try:
        candidates: list[tuple[int, discord.Attachment]] = []
        async for message in ctx.channel.history(limit=HISTORY_SEARCH_LIMIT):
            for att in message.attachments:
                att_name = att.filename
                if att_name not in recent_names and len(recent_names) < 10:
                    recent_names.append(att_name)

                att_lower = att_name.lower()
                att_stem = os.path.splitext(att_lower)[0]

                if att_name == clean_name:
                    candidates.append((4, att))
                elif att_lower == clean_lower:
                    candidates.append((3, att))
                elif clean_stem and (att_stem == clean_stem or att_lower.startswith(clean_lower)):
                    candidates.append((2, att))
                elif clean_lower in att_lower:
                    candidates.append((1, att))

            if candidates and any(score >= 3 for score, _ in candidates):
                break

        if candidates:
            candidates.sort(key=lambda x: x[0], reverse=True)
            target_attachment = candidates[0][1]

    except Exception as exc:
        log.warning(f"recall_attachment failed searching history: {exc}")
        return f"Error searching the channel for '{clean_name}': {exc}"

    if target_attachment is None:
        if recent_names:
            formatted_recent = ", ".join(f"'{name}'" for name in recent_names)
            return (
                f"Error: no attachment matching '{clean_name}' found in recent messages. "
                f"Recent attachments in this channel: {formatted_recent}."
            )
        return (
            f"Error: no attachment named '{clean_name}' found in the last "
            f"{HISTORY_SEARCH_LIMIT} messages of this channel."
        )

    # 1. Handle image attachments
    if _is_image(target_attachment):
        data = await download_image_as_base64(target_attachment)
        if data is None:
            return f"Error: image '{target_attachment.filename}' could not be downloaded."

        images = _pending.get()
        if images is not None:
            images.append(ReloadedImage(target_attachment.filename, data))
            log.info(f"Reloaded image '{target_attachment.filename}' from channel history.")

        raw_bytes = await download_attachment_bytes(target_attachment)
        ocr_result = ""
        if raw_bytes:
            ocr_result = await asyncio.to_thread(_ocr_text, raw_bytes)

        msg = (
            f"Done — '{target_attachment.filename}' is back in view, in a fresh message "
            "just above. Look at it before answering."
        )
        if ocr_result:
            msg += f"\n\n{tag('IMAGE_TEXT', ocr_result, name=target_attachment.filename)}"
        return msg

    # 2. Handle PDF attachments
    if _is_pdf(target_attachment):
        raw_bytes = await download_attachment_bytes(target_attachment)
        if raw_bytes is None:
            return f"Error: PDF '{target_attachment.filename}' could not be downloaded."

        text = await asyncio.to_thread(_pdf_text, raw_bytes)
        if not text:
            return (
                f"Error: '{target_attachment.filename}' contains no extractable text "
                "— it is most likely scanned pages rather than a text document."
            )
        total_len = len(text)
        slice_end = offset_val + max_chars_val
        body = text[offset_val:slice_end]
        if slice_end < total_len:
            body += (
                f"\n\n[... File truncated: showing characters {offset_val} to {slice_end} of {total_len}. "
                f"Call recall_attachment('{target_attachment.filename}', offset={slice_end}) to read further ...]"
            )
        return tag("FILE", body, name=target_attachment.filename)

    # 3. Handle Text / Code / Data attachments
    raw_bytes = await download_attachment_bytes(target_attachment)
    if raw_bytes is None:
        return f"Error: file '{target_attachment.filename}' could not be downloaded."

    if b"\x00" in raw_bytes[:1024]:
        return (
            f"Error: '{target_attachment.filename}' appears to be a binary file "
            f"({len(raw_bytes)} bytes) and cannot be read as text."
        )

    text = raw_bytes.decode("utf-8", errors="replace").strip()
    if not text:
        return f"(File '{target_attachment.filename}' is empty)"

    total_len = len(text)
    slice_end = offset_val + max_chars_val
    body = text[offset_val:slice_end]
    if slice_end < total_len:
        body += (
            f"\n\n[... File truncated: showing characters {offset_val} to {slice_end} of {total_len}. "
            f"Call recall_attachment('{target_attachment.filename}', offset={slice_end}) to read further ...]"
        )
    return tag("FILE", body, name=target_attachment.filename)


# Aliases for compatibility and alternate tool invocation shapes
reload_image = recall_attachment
read_file = recall_attachment
reload_file = recall_attachment
read_attachment = recall_attachment
