"""
Transcribe_audio, the model's way to hear a clip.

What was said in a voice message, audio file or video, with timestamps: the
on-demand version of what attachments.py already does for the current
message, for clips in scroll-back.
"""
from __future__ import annotations

from bananabot.interfaces.tools import set_tool_metadata
from bananabot.pipeline.attachments import AttachmentError, VIDEO_EXTENSIONS, download_attachment_bytes
from bananabot.audio.audio import AudioError, is_audio_name, transcribe_cached
from bananabot.pipeline.context import neutralise_tags, tag, truncate
from bananabot.log import get_logger
from bananabot.platform.capabilities import only_on
from bananabot.platform.discord.tools.attachment_lookup import Found, find_attachment, poster

log = get_logger(__name__)

MAX_TRANSCRIPT_CHARS = 30_000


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
    from bananabot.platform.discord.request import current_discord as current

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


@only_on("discord")  # finds the attachment in a Discord channel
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


set_tool_metadata(transcribe_audio, timeout=300.0)


AUDIO_TOOLS = [transcribe_audio]
