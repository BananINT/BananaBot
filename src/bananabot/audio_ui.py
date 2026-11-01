"""
audio_ui.py — the Discord-facing half of transcription and read-aloud.

Reactions (🎧/🔊), the "Transcribe" and "Read aloud" context menus,
voice-message auto-transcription and /audio all show a transcript or send a
spoken clip; this is the one copy of how they look, so the four entry points
can't drift into four different embeds.
"""
from __future__ import annotations

import io
from typing import NamedTuple, Sequence

import discord

from bananabot.attachments import AttachmentError, VIDEO_EXTENSIONS, download_attachment_bytes
from bananabot.audio import AudioError, Transcript, is_audio_name, speakable, transcribe_cached
from bananabot.log import get_logger

log = get_logger(__name__)

# Content-result color (see helpers.py's "Embed conventions"): its own, like
# tldr's blue and translate's green.
TRANSCRIPT_COLOR = 0x00ACC1

# One embed description holds 4096 characters; the rest is cut with a note.
MAX_EMBED_TRANSCRIPT = 3800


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


def transcript_embed(results: Sequence[Result], *, timestamps: bool = False, by: str = "") -> discord.Embed:
    """One embed for one or several clips' transcripts."""
    parts = []
    for result in results:
        name = result.attachment.filename
        label = "🎤 Voice message" if result.attachment.is_voice_message() else f"`{name}`"
        if result.transcript is None:
            parts.append(f"{label}\n⚠️ {result.error}")
            continue
        body = (result.transcript.timestamped() if timestamps else result.transcript.text) or "*(no speech detected)*"
        parts.append(f"{label}\n-# {result.transcript.header().strip('[]')}\n{body}")
    text = "\n\n".join(parts)
    if len(text) > MAX_EMBED_TRANSCRIPT:
        text = text[:MAX_EMBED_TRANSCRIPT].rsplit(" ", 1)[0] + "… *(truncated)*"
    embed = discord.Embed(color=TRANSCRIPT_COLOR, title="🎧 Transcript", description=text)
    embed.set_footer(text="BananaBot · Transcript" + (f" · for {by}" if by else ""))
    return embed


def transcript_file(results: Sequence[Result]) -> discord.File | None:
    """The full timestamped transcript as a .txt, when it won't fit an embed."""
    full = "\n\n".join(
        f"# {r.attachment.filename}\n{r.transcript.timestamped()}"
        for r in results if r.transcript is not None and r.transcript.text
    )
    if len(full) <= MAX_EMBED_TRANSCRIPT:
        return None
    return discord.File(io.BytesIO(full.encode("utf-8")), filename="transcript.txt")


def message_text(message: discord.Message) -> str:
    """What a message says, for reading aloud: its text, else its embeds'."""
    text = message.clean_content or ""
    if not text.strip():
        text = "\n".join(
            part for e in message.embeds for part in (e.title, e.description) if part
        )
    return text


async def read_aloud(text: str, voice: str | None = None) -> discord.File | None:
    """`text` made speakable and synthesized; None when there's nothing to say."""
    from bananabot.tools.speech_tools import MAX_SPEECH_CHARS, synthesize_speech

    cleaned = speakable(text, MAX_SPEECH_CHARS)
    if not cleaned:
        return None
    wav = await synthesize_speech(cleaned, voice)
    return discord.File(io.BytesIO(wav), filename="speech.wav")


def transcription_off_note() -> str:
    return "🎧 Transcription is turned off by the bot's admin."

