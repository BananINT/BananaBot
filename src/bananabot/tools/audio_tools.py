"""
tools/audio_tools.py — listening to, remixing and composing audio.

Three tools over audio.py:
  - transcribe_audio: what was said in a voice message, audio file or video,
    with timestamps — the on-demand version of what attachments.py already
    does for the current message, for clips in scroll-back.
  - edit_audio: effects (nightcore, reverb, robot, reverse, ...) on any clip
    in the channel, sent back as an MP3.
  - compose_tune: a short melody from note text, synthesized.

Produced files go into a per-request holding area that generation.py drains
onto the outgoing message, the same way speech and music do.
"""
from __future__ import annotations

import asyncio
from typing import Literal, NamedTuple

from bananabot.audio import (
    EFFECTS,
    AudioError,
    apply_effects,
    format_seconds,
    is_audio_name,
    parse_effects,
    render_tune,
    transcribe_cached,
)
from bananabot.attachments import AttachmentError, VIDEO_EXTENSIONS, download_attachment_bytes
from bananabot.config import config
from bananabot.context import neutralise_tags, tag, truncate
from bananabot.log import get_logger
from bananabot.tools.attachment_lookup import Found, find_attachment, poster
from bananabot.tools.file_collector import AttachmentCollector, register_collector_starter
from bananabot.tools.image_tools import destination_upload_limit

log = get_logger(__name__)

MAX_TRANSCRIPT_CHARS = 30_000


class SentAudio(NamedTuple):
    filename: str
    data: bytes
    label: str


_collector = AttachmentCollector[SentAudio]("audio")
register_collector_starter(_collector.start)


def start_collecting() -> None:
    """Open a fresh holding area for this request."""
    _collector.start()


def take_pending() -> list[SentAudio]:
    """Hand over every audio file produced during this request, and reset."""
    return _collector.take()


def has_sound(found: Found) -> bool:
    att = found.attachment
    ctype = (att.content_type or "").lower()
    return (
        is_audio_name(att.filename, ctype)
        or ctype.startswith("video/")
        or att.filename.lower().endswith(VIDEO_EXTENSIONS)
    )


async def _find_clip(attachment_id: str) -> tuple[Found, bytes] | str:
    """The attachment and its bytes, or an error string for the model."""
    from bananabot.tools.discord_context import current

    ctx = current()
    if ctx.channel is None:
        return "Error: no channel to search from here."
    found = await find_attachment(ctx.channel, attachment_id)
    if isinstance(found, str):
        return found
    if not has_sound(found):
        return f"Error: '{found.attachment.filename}' is not an audio or video file."
    try:
        data = await download_attachment_bytes(found.attachment, raise_errors=True)
    except AttachmentError as exc:
        return f"Error: could not download '{found.attachment.filename}': {exc}"
    if data is None:
        return f"Error: '{found.attachment.filename}' could not be downloaded."
    return found, data


async def transcribe_audio(attachment_id: str, language: str = "", timestamps: bool = True) -> str:
    """
    Transcribe the speech in a voice message, audio file or video posted in this channel.

    Use for an <AUDIO name id=…></AUDIO> or video tag whose content you weren't
    given, or when someone asks what was said, when, or by whom in a clip.

    Args:
        attachment_id: The id from the clip's tag (id=…). Filenames are not unique.
        language: ISO code like "fr" or "en" when you know it; empty to auto-detect.
        timestamps: Prefix each line with its [m:ss] start time (default true).
    """
    result = await _find_clip(attachment_id)
    if isinstance(result, str):
        return result
    found, data = result
    att = found.attachment
    try:
        transcript = await transcribe_cached(
            str(att.id), data, (language or "").strip().lower() or None
        )
    except AudioError as exc:
        return f"Error: could not transcribe '{att.filename}': {exc}"

    body = (transcript.timestamped() if timestamps else transcript.text) or "(no speech detected)"
    log.info(f"Transcribed '{att.filename}' ({att.id}): {transcript.seconds:.0f}s, {len(body)} chars.")
    return tag(
        "AUDIO_TEXT",
        transcript.header() + "\n"
        + neutralise_tags(truncate(body, MAX_TRANSCRIPT_CHARS, label="transcript truncated")),
        name=att.filename,
        id=str(att.id),
        by=poster(found.message),
    )


transcribe_audio.__tool_timeout__ = 300.0


async def edit_audio(attachment_id: str, effects: str, start: float = 0.0, end: float = 0.0) -> str:
    # Docstring is generated from EFFECTS below the function.
    result = await _find_clip(attachment_id)
    if isinstance(result, str):
        return result
    found, data = result
    att = found.attachment
    try:
        names = parse_effects(effects)
        mp3, seconds = await asyncio.to_thread(
            apply_effects,
            data,
            names,
            max(0.0, float(start or 0)),
            float(end) if end and float(end) > 0 else None,
            config.max_voice_playback_seconds,
        )
    except (AudioError, ValueError) as exc:
        return f"Error: {exc}"

    if len(mp3) > destination_upload_limit():
        return "Error: the edited clip is over this channel's upload limit; pick a shorter start/end window."
    stem = att.filename.rsplit(".", 1)[0][:40] or "audio"
    filename = f"{stem}_{'_'.join(names)}.mp3"
    _collector.hold(SentAudio(filename, mp3, ", ".join(names)))
    log.info(f"Applied {names} to '{att.filename}' ({seconds:.1f}s, {len(mp3) // 1024}KB).")
    return f"[Edited audio '{filename}' ({format_seconds(seconds)}) attached to reply]"


edit_audio.__doc__ = f"""
Apply sound effects to a voice message, audio file or video's sound posted in
this channel, and attach the result to your reply as an MP3.

Effects chain left to right, comma separated, e.g. "nightcore, reverb" or
"deep, echo". Use start/end (seconds) to keep only part of the clip.

Effects:
{chr(10).join(f"- {name}: {desc}" for name, (desc, _) in EFFECTS.items())}

Args:
    attachment_id: The id from the clip's tag (id=…). Filenames are not unique.
    effects: One or more effect names, comma separated (at most 6).
    start: Seconds into the clip to start from (default 0).
    end: Seconds into the clip to stop at; 0 for the end of the clip.
"""
edit_audio.__tool_timeout__ = 120.0

# Spelled out for the schema; tests check it against audio.INSTRUMENTS.
InstrumentName = Literal["square", "sine", "triangle", "saw", "organ", "pluck", "bell"]


async def compose_tune(notes: str, tempo: int = 120, instrument: InstrumentName = "square") -> str:
    """
    Compose and play a short melody (jingle, fanfare, ringtone, theme, sad
    trombone...) from note text, attached to your reply as an MP3.

    Notation, space separated: a note name with optional sharp/flat and
    octave, then /length (1 whole, 2 half, 4 quarter, 8 eighth, 16 sixteenth;
    a trailing "." makes it dotted). R is a rest. Join notes with + for a chord.
    Octave defaults to 4, length to a quarter.
    Example: "C4/8 E4/8 G4/8 C5/4. R/8 G4/8 C5/2 C4+E4+G4/1"

    Args:
        notes: The melody (at most 512 notes and 90 seconds).
        tempo: Beats per minute, 30 to 300 (default 120).
        instrument: square (chiptune), sine, triangle, saw, organ, pluck or bell.
    """
    try:
        mp3, seconds = await asyncio.to_thread(render_tune, notes, tempo, instrument)
    except AudioError as exc:
        return f"Error: {exc}"
    _collector.hold(SentAudio("tune.mp3", mp3, "tune"))
    log.info(f"Composed a {seconds:.1f}s {instrument} tune ({len(mp3) // 1024}KB).")
    return f"[Tune ({format_seconds(seconds)}, {instrument}) attached to reply]"


AUDIO_TOOLS = [transcribe_audio, edit_audio, compose_tune]
