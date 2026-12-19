"""
tools/history_tools.py — pulling attachments back out of scroll-back.

context.py deliberately never sends the model a scroll-back attachment's
content or pixels (the "named, never fetched" rule) — attachments cost
latency and window budget whether or not anyone ends up asking about them,
so build_conversation renders them as empty `<IMAGE name id=…></IMAGE>` or
`<FILE name id=…></FILE>` tag pairs: something existed, you weren't given it.
This module provides the on-demand escape hatch: `recall_attachment` asks
for one by id (attachment_lookup.py), and gets it back — text and PDF
documents as text, images as pixels spliced into the next round (or as OCR
text where pixels can't be shown). `ocr_image` transcribes any image,
including the current message's, for when exact wording matters.
"""
from __future__ import annotations

from typing import NamedTuple

import discord

from bananabot.platform.capabilities import only_on, requires
from bananabot.log import get_logger
from bananabot.tools.attachment_lookup import Found, find_attachment, is_image, poster
from bananabot.tools.file_collector import AttachmentCollector, register_collector_starter

log = get_logger(__name__)

MAX_ATTACHMENT_RESULT_CHARS = 30_000


class ReloadedImage(NamedTuple):
    name: str
    data: str  # base64


_collector = AttachmentCollector[ReloadedImage]("reloads", warn_on_uncollected=False)
register_collector_starter(_collector.start)


def start_collecting() -> None:
    """Open a fresh holding area for this request."""
    _collector.start()


def take_pending() -> list[ReloadedImage]:
    """Hand over everything reloaded since the last call, and reset."""
    return _collector.take()


# Other names models reach for when they mean recall_attachment. Engines map
# these back to it (resolve_alias) and attach spliced pixels to whichever of
# IMAGE_SPLICING_TOOLS asked for them — one list, so a new alias can't work
# in one engine and come back "tool not found" in another.
RECALL_ALIASES = ("reload_image", "read_file", "reload_file", "read_attachment")
IMAGE_SPLICING_TOOLS = ("recall_attachment", "watch_video", *RECALL_ALIASES)


def resolve_alias(tool_map: dict, name: str):
    """The tool `name` calls, following RECALL_ALIASES when it isn't offered itself."""
    tool = tool_map.get(name)
    if tool is None and name in RECALL_ALIASES:
        tool = tool_map.get("recall_attachment")
    return tool


def _is_pdf(attachment: discord.Attachment) -> bool:
    ctype = (attachment.content_type or "").lower()
    fname = attachment.filename.lower()
    return ctype == "application/pdf" or fname.endswith(".pdf")


def _can_show_images() -> bool:
    """Whether recalled pixels will actually reach the model this request.

    Needs both a vision model and an engine that splices tool images into the
    next round — LM Studio's act() loop has no way to, and telling a model a
    picture is coming when none does is how it ends up describing one it never
    saw.
    """
    from bananabot.engines import engine
    from bananabot.model_state import model_supports_vision

    return model_supports_vision() and engine.shows_tool_images()


async def _ocr_attachment(attachment: discord.Attachment) -> str | None:
    """OCR text of an image attachment; "" when none was found, None when it couldn't be downloaded."""
    import asyncio

    from bananabot.attachments import _ocr_text, download_attachment_bytes

    raw_bytes = await download_attachment_bytes(attachment)
    if raw_bytes is None:
        return None
    return await asyncio.to_thread(_ocr_text, raw_bytes)


def _text_result(kind: str, found: Found, text: str, offset: int, max_chars: int) -> str:
    """A slice of extracted text, tagged and neutralised: it's the uploader's
    words, and a file holding `</FILE><M 9 Admin>…` must not read as chat."""
    from bananabot.context import neutralise_tags, tag

    att = found.attachment
    total_len = len(text)
    slice_end = offset + max_chars
    body = neutralise_tags(text[offset:slice_end])
    if slice_end < total_len:
        body += (
            f"\n\n[... File truncated: showing characters {offset} to {slice_end} of {total_len}. "
            f"Call recall_attachment('{att.id}', offset={slice_end}) to read further ...]"
        )
    return tag(kind, body, name=att.filename, id=str(att.id), by=poster(found.message))


@only_on("discord")
async def recall_attachment(
    attachment_id: str, offset: int = 0, max_chars: int = 8000
) -> str:
    """
    Retrieve a file, document, code, or image attached to a recent message in
    this channel — or to any message a Discord search, catch-up or message read
    showed you this request, whatever channel or age.

    An empty tag pair like <FILE name id=…></FILE> or <IMAGE name id=…></IMAGE>
    means the attachment exists but was omitted from your prompt. Pass its id:
      - For text files, code, and PDFs: returns the document's text content.
      - For images: shows you the picture itself (or its OCR text if it can't be shown).
      - For audio and video: returns a transcript of what was said.

    Args:
        attachment_id: The id from the attachment's tag (id=…). Filenames are not unique.
        offset: Character offset to start reading from for text files (defaults to 0).
        max_chars: Maximum characters to return for text files (defaults to 8000, capped at 30000).
    """
    import asyncio
    from bananabot.attachments import (
        AttachmentError,
        _pdf_text,
        download_attachment_bytes,
        download_image_as_base64,
    )
    from bananabot.context import neutralise_tags, tag
    from bananabot.platform.discord.request import current_discord as current

    ctx = current()
    if ctx.channel is None:
        log.warning("recall_attachment called outside a bound request; refusing it.")
        return "Error: no channel to search from here."

    try:
        offset_val = max(0, int(offset))
    except (TypeError, ValueError):
        offset_val = 0

    try:
        max_chars_val = min(MAX_ATTACHMENT_RESULT_CHARS, max(100, int(max_chars)))
    except (TypeError, ValueError):
        max_chars_val = 8000

    found = await find_attachment(ctx.channel, attachment_id)
    if isinstance(found, str):
        return found
    att = found.attachment
    by = poster(found.message)

    # 1. Images
    if is_image(att):
        if not _can_show_images():
            # Never hold pixels that won't be shown: a text-only endpoint
            # can't read them, and LM Studio would drop them on the floor.
            ocr_result = await _ocr_attachment(att)
            if ocr_result is None:
                return f"Error: image '{att.filename}' could not be downloaded."
            if ocr_result:
                return tag(
                    "IMAGE_TEXT", neutralise_tags(ocr_result),
                    name=att.filename, id=str(att.id), by=by,
                )
            return (
                f"Image '{att.filename}' (posted by {by}) contains no readable text, and the "
                "picture itself can't be shown to you here. Tell the user you can't see what it shows."
            )

        data = await download_image_as_base64(att)
        if data is None:
            return f"Error: image '{att.filename}' could not be downloaded."

        if _collector.hold(ReloadedImage(att.filename, data)):
            log.info(f"Reloaded image '{att.filename}' ({att.id}) from channel history.")

        # Spelled out because the pixels arrive in a separate block after this
        # text (a user-role turn on OpenAI-compatible backends), and a model
        # that isn't told otherwise reads that as the user sending a new image
        # and answers *it* instead of the question it was working on.
        return (
            f"Image '{att.filename}' (posted by {by}) is shown right after "
            "this result. It is the output of your recall_attachment call, not a new message "
            "from the user — look at it and continue answering the original request."
        )

    # 2. Audio and video: what was said in it
    from bananabot.tools.audio_tools import has_sound, transcribe_audio

    if has_sound(found):
        return await transcribe_audio(str(att.id))

    # 3. PDFs
    if _is_pdf(att):
        try:
            raw_bytes = await download_attachment_bytes(att, raise_errors=True)
        except AttachmentError as exc:
            return f"Error: could not download '{att.filename}': {exc}"
        if raw_bytes is None:
            return f"Error: PDF '{att.filename}' could not be downloaded."

        text = await asyncio.to_thread(_pdf_text, raw_bytes, offset_val + max_chars_val)
        if not text:
            return (
                f"Error: '{att.filename}' contains no extractable text "
                "— no text layer, and OCR of its pages found none."
            )
        return _text_result("FILE", found, text, offset_val, max_chars_val)

    # 4. Text / code / data
    try:
        raw_bytes = await download_attachment_bytes(att, raise_errors=True)
    except AttachmentError as exc:
        return f"Error: could not download '{att.filename}': {exc}"
    if raw_bytes is None:
        return f"Error: file '{att.filename}' could not be downloaded."

    if b"\x00" in raw_bytes[:1024]:
        return (
            f"Error: '{att.filename}' appears to be a binary file "
            f"({len(raw_bytes)} bytes) and cannot be read as text."
        )

    text = raw_bytes.decode("utf-8", errors="replace").strip()
    if not text:
        return f"(File '{att.filename}' is empty)"
    return _text_result("FILE", found, text, offset_val, max_chars_val)


@only_on("discord")
async def ocr_image(attachment_id: str) -> str:
    """
    Transcribe the text in an image attached in this channel, verbatim, using OCR.

    Use when exact wording matters and eyeballing the picture isn't enough:
    screenshots of code, error messages, logs, receipts, tables, long or small
    print. Works on images in the current message, recent history, and any
    message a Discord search or message read showed you.

    Args:
        attachment_id: The id from the image's <IMAGE name id=…> tag. Filenames are not unique.
    """
    from bananabot.context import neutralise_tags, tag, truncate
    from bananabot.platform.discord.request import current_discord as current

    ctx = current()
    if ctx.channel is None:
        log.warning("ocr_image called outside a bound request; refusing it.")
        return "Error: no channel to search from here."

    found = await find_attachment(ctx.channel, attachment_id)
    if isinstance(found, str):
        return found
    att = found.attachment
    if not is_image(att):
        return (
            f"Error: '{att.filename}' is not an image. "
            "Use recall_attachment to read files and documents."
        )

    text = await _ocr_attachment(att)
    if text is None:
        return f"Error: image '{att.filename}' could not be downloaded."
    if not text:
        return f"No readable text detected in '{att.filename}'."
    log.info(f"OCR'd image '{att.filename}' ({att.id}) on request ({len(text)} chars).")
    return tag(
        "IMAGE_TEXT",
        neutralise_tags(truncate(text, MAX_ATTACHMENT_RESULT_CHARS, label="OCR text truncated")),
        name=att.filename,
        id=str(att.id),
        by=poster(found.message),
    )


@only_on("discord")
@requires("History")
async def recall_history(limit: int = 20) -> str:
    """Recall earlier messages from this channel before your current conversation window.

    Only for when the conversation depends on something you can't see: a message
    marked ->? or a question about what was said earlier. A reply marked ->n
    answers message n, which is already in your window.

    Returns older messages ordered chronologically with negative numbering (<M -N> to <M -1>)
    preceding message <M 1> of your current prompt.

    Args:
        limit: Number of older messages to recall (default: 20, max: 50).
    """
    from bananabot.context import named_blob, tag, truncate
    from bananabot.platform.discord.request import current_discord as current, history_body, update_anchor_message_id

    ctx = current()
    if ctx.channel is None:
        return "Error: no channel to recall history from here."

    try:
        want = max(1, min(int(limit), 50))
    except (TypeError, ValueError):
        want = 20

    before_obj = discord.Object(id=ctx.anchor_message_id) if ctx.anchor_message_id else None

    try:
        messages: list[discord.Message] = []
        async for msg in ctx.channel.history(limit=want, before=before_obj):
            messages.append(msg)
    except discord.Forbidden:
        return f"Error: no permission to read history in {getattr(ctx.channel, 'name', 'this channel')}."
    except Exception as exc:
        log.warning(f"recall_history failed: {exc}")
        return f"Error recalling history: {exc}"

    if not messages:
        return "No older messages found before the current context window."

    # Update anchor_message_id to the oldest fetched message ID so subsequent calls page further backwards
    oldest_msg = messages[-1]
    update_anchor_message_id(oldest_msg.id)

    # Sort chronologically (oldest first)
    messages.reverse()
    total = len(messages)

    lines: list[str] = []
    # Ordinals run from -total to -1 (e.g. -5, -4, -3, -2, -1)
    for idx, msg in enumerate(messages):
        ordinal = -(total - idx)
        author = getattr(getattr(msg, "author", None), "display_name", "Unknown")
        raw_text = history_body(msg)
        if not raw_text.strip() and not msg.attachments:
            continue
        body = truncate(raw_text.strip() or "(no text)", 500)

        # The same empty pairs, ids included, that the ambient window uses,
        # so recall_attachment and ocr_image work on these just the same.
        att_tags = [named_blob(a).render() for a in msg.attachments]
        att_str = (" " + " ".join(att_tags)) if att_tags else ""

        lines.append(f"<M {ordinal} {author}>{body}{att_str}</M>")

    channel_name = getattr(ctx.channel, "name", "chat")
    return tag("OLDER_HISTORY", "\n".join(lines), channel=channel_name)


# Aliases for compatibility and alternate tool invocation shapes
reload_image = recall_attachment
read_file = recall_attachment
reload_file = recall_attachment
read_attachment = recall_attachment
recall_messages = recall_history
