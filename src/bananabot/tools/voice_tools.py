"""
The model's way into a voice channel.

Always the *requester's* channel: the model can't pick one, so it can't be
talked into playing into a channel the person asking isn't in. Same queue as
/voice (voice_player.py).
"""
from __future__ import annotations

from typing import Any

from bananabot.interfaces.tools import set_tool_metadata
from bananabot.interfaces.capabilities import VoiceChannels
from bananabot.platform.capabilities import requires
from bananabot.settings.config import config
from bananabot.log import get_logger
from bananabot.interfaces.messages import Conversation
from bananabot.interfaces.request import current_request
from bananabot.tools.music_tools import download_track, resolve_track
from bananabot.tools.speech_tools import (
    MAX_SPEECH_CHARS,
    VOICE_NOTE,
    VOICES,
    VoiceName,
    resolve_voice,
    synthesize_speech,
)

log = get_logger(__name__)


async def _join_requester() -> tuple[Any, Conversation] | str:
    """Join the requester's voice channel: (adapter, conversation), or an
    error string for the model."""
    ctx = current_request()
    adapter = ctx.adapter
    if adapter is None or ctx.conversation is None or ctx.requester is None:
        return "Error: no active conversation to join a voice channel from."
    if not isinstance(adapter, VoiceChannels):
        return "Error: this platform has no voice channels."
    reason = await adapter.join_voice(ctx.conversation, ctx.requester)
    if reason is not None:
        return f"Error: {reason}"
    return adapter, ctx.conversation


@requires("VoiceChannels")
async def speak_in_voice(text: str, voice: VoiceName | None = None) -> str:
    # Docstring is generated from VOICES below the function.
    cleaned = (text or "").strip()
    if not cleaned:
        return "Error: no text provided to speak."
    if len(cleaned) > MAX_SPEECH_CHARS:
        cleaned = cleaned[:MAX_SPEECH_CHARS].rsplit(" ", 1)[0] + "..."
    if resolve_voice(voice) is None:
        return f"Error: unknown voice '{voice}'. Available voices: {', '.join(VOICES)}"

    joined = await _join_requester()
    if isinstance(joined, str):
        return joined
    adapter, conversation = joined
    try:
        wav = await synthesize_speech(cleaned, voice)
    except Exception as exc:
        log.error(f"Voice speech synthesis failed: {exc}", exc_info=True)
        return f"Error: speech synthesis failed: {exc}"
    preview = cleaned if len(cleaned) <= 60 else cleaned[:57] + "..."
    return f"[{await adapter.play_audio(conversation, f'speech: {preview!r}', wav)}]"


speak_in_voice.__doc__ = f"""
Say something out loud in the voice channel the requester is in (the bot
joins it). Use only when they ask you to talk, announce or do a voice in
voice chat / vc; to send a voice note in the text channel, use speak.

{VOICE_NOTE}

Args:
    text: The exact words to say (max 1000 characters), in the voice's language.
    voice: Which voice says it (omit for the server's default voice).
"""


@requires("VoiceChannels")
async def play_music_in_voice(title: str) -> str:
    """
    Play a track from the banana music library in the voice channel the
    requester is in (the bot joins it; tracks queue up). Call
    list_music_tracks first and pass an exact title from it.

    Args:
        title: Exact track title chosen from list_music_tracks.
    """
    track = await resolve_track(title)
    if isinstance(track, str):
        return track
    joined = await _join_requester()
    if isinstance(joined, str):
        return joined
    adapter, conversation = joined
    data = await download_track(track, config.max_attachment_bytes, "the attachment limit")
    if isinstance(data, str):
        return data
    return f"[{await adapter.play_audio(conversation, f'**{track.title}**', data)}]"


set_tool_metadata(play_music_in_voice, timeout=120.0)


@requires("VoiceChannels")
async def stop_voice() -> str:
    """
    Stop whatever is playing in this server's voice channel, clear the
    queue, and leave. Use when asked to stop, shut up, or leave vc.
    """
    ctx = current_request()
    adapter = ctx.adapter
    if adapter is None or ctx.conversation is None:
        return "Error: no active conversation to leave a voice channel from."
    if not isinstance(adapter, VoiceChannels):
        return "Error: this platform has no voice channels."
    return f"[{await adapter.leave_voice(ctx.conversation)}]"


VOICE_TOOLS = [speak_in_voice, play_music_in_voice, stop_voice]
