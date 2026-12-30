"""
audio_ui.py — transcribing a Discord message's clips for use as context.

Used where a message's sound has to become words outside the attachment
pipeline: the 🍌/📝 reactions read what a voice message said.
"""
from __future__ import annotations

from typing import NamedTuple, Sequence

import discord

from bananabot.pipeline.attachments import AttachmentError, VIDEO_EXTENSIONS, download_attachment_bytes
from bananabot.audio.audio import AudioError, Transcript, is_audio_name, transcribe_cached
from bananabot.log import get_logger

log = get_logger(__name__)


def has_sound(attachment: discord.Attachment) -> bool:
    ctype = (attachment.content_type or "").lower()
    name = attachment.filename.lower()
    return (
        is_audio_name(attachment.filename, ctype)
        or ctype.startswith("video/")
        or name.endswith(VIDEO_EXTENSIONS)
    )


def sound_attachments(message: discord.Message) -> list[discord.Attachment]:
    return [a for a in message.attachments if has_sound(a)]


class Result(NamedTuple):
    attachment: discord.Attachment
    transcript: Transcript | None
    error: str = ""


async def transcribe_attachment(attachment: discord.Attachment, language: str | None = None) -> Result:
    """One attachment's transcript, or the reason there isn't one. Never raises."""
    try:
        data = await download_attachment_bytes(attachment, raise_errors=True)
        if data is None:
            return Result(attachment, None, "could not be downloaded")
        return Result(attachment, await transcribe_cached(str(attachment.id), data, language))
    except (AttachmentError, AudioError) as exc:
        return Result(attachment, None, str(exc))
    except Exception as exc:
        log.error(f"Transcribing {attachment.filename} failed: {exc}", exc_info=True)
        return Result(attachment, None, f"failed ({type(exc).__name__})")


async def transcribe_all(
    attachments: Sequence[discord.Attachment], language: str | None = None
) -> list[Result]:
    import asyncio

    return list(await asyncio.gather(*(transcribe_attachment(a, language) for a in attachments)))
