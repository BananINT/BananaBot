"""
tools/voice_tools.py — the model's way into a voice channel.

Always the *requester's* channel: the model can't pick one, so it can't be
talked into playing into a channel the person asking isn't in. Same queue as
/voice (voice_player.py).
"""
from __future__ import annotations

import discord

from bananabot import voice_player
from bananabot.platform.capabilities import requires
from bananabot.config import config
from bananabot.log import get_logger
from bananabot.platform.discord.request import current_discord as current
from bananabot.tools.music_tools import download_track, resolve_track
from bananabot.tools.speech_tools import (
    MAX_SPEECH_CHARS,
    VOICES,
    VoiceName,
    resolve_voice,
    synthesize_speech,
)

log = get_logger(__name__)


async def _requester_voice_client() -> discord.VoiceClient | str:
    ctx = current()
    guild = ctx.guild
    if guild is None:
        return "Error: voice channels only exist in servers, not here."
    member = guild.get_member(ctx.requester_id)
    if member is None:
        try:
            member = await guild.fetch_member(ctx.requester_id)
        except discord.HTTPException:
            return "Error: could not find the requester in this server."
    vc = await voice_player.connect(member)
    return f"Error: {vc}" if isinstance(vc, str) else vc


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

    vc = await _requester_voice_client()
    if isinstance(vc, str):
        return vc
    try:
        wav = await synthesize_speech(cleaned, voice)
    except Exception as exc:
        log.error(f"Voice speech synthesis failed: {exc}", exc_info=True)
        return f"Error: speech synthesis failed: {exc}"
    preview = cleaned if len(cleaned) <= 60 else cleaned[:57] + "..."
    return f"[{await voice_player.enqueue(vc, f'speech: {preview!r}', wav)}]"


speak_in_voice.__doc__ = f"""
Say something out loud in the voice channel the requester is in (the bot
joins it). Use only when they ask you to talk, announce or do a voice in
voice chat / vc; to send a voice note in the text channel, use speak.

Voices:
{chr(10).join(f"- {name}: {spec.label}" for name, spec in VOICES.items())}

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
    vc = await _requester_voice_client()
    if isinstance(vc, str):
        return vc
    data = await download_track(track, config.max_attachment_bytes, "the attachment limit")
    if isinstance(data, str):
        return data
    return f"[{await voice_player.enqueue(vc, f'**{track.title}**', data)}]"


play_music_in_voice.__tool_timeout__ = 120.0


@requires("VoiceChannels")
async def stop_voice() -> str:
    """
    Stop whatever is playing in this server's voice channel, clear the
    queue, and leave. Use when asked to stop, shut up, or leave vc.
    """
    guild = current().guild
    if guild is None:
        return "Error: voice channels only exist in servers, not here."
    return f"[{await voice_player.leave(guild)}]"


VOICE_TOOLS = [speak_in_voice, play_music_in_voice, stop_voice]
