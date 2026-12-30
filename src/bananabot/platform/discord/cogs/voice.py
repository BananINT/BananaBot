"""
platform/discord/cogs/voice.py — /voice: the bot in a voice channel.

Joins the caller's channel, speaks with the Piper voices, plays the music
library or an uploaded file, and keeps one queue per guild (voice_player.py).
Guild-only: a voice channel needs the bot to be a member of its server.
"""
from __future__ import annotations

import asyncio

import discord
from discord import app_commands
from discord.ext import commands

from bananabot.platform.discord.voice import voice_player
from bananabot.pipeline.attachments import download_attachment_bytes
from bananabot.audio.audio import EFFECTS, AudioError, apply_effects
from bananabot.platform.discord.command_gate import refused
from bananabot.settings.config import config
from bananabot.log import get_logger
from bananabot.tools.music_tools import download_track, resolve_track
from bananabot.tools.speech_tools import MAX_SPEECH_CHARS, VOICES, resolve_voice, synthesize_speech

log = get_logger(__name__)

# Grace period before leaving a channel everyone else has left: someone
# dropping out and straight back in shouldn't end their music.
ALONE_GRACE_SECONDS = 30

VOICE_CHOICES = [app_commands.Choice(name=spec.label, value=name) for name, spec in VOICES.items()]
# Languages /voice live can be told to hear. Telling it is what stops a
# speech model from hearing a French "euh" as Chinese, or French as Dutch.
LANGUAGE_CHOICES = [
    app_commands.Choice(name=name, value=code)
    for code, name in (
        ("fr", "Français"), ("en", "English"), ("es", "Español"), ("de", "Deutsch"),
        ("it", "Italiano"), ("pt", "Português"), ("nl", "Nederlands"), ("pl", "Polski"),
        ("ru", "Русский"), ("uk", "Українська"), ("tr", "Türkçe"), ("ar", "العربية"),
        ("ja", "日本語"), ("zh", "中文"), ("ko", "한국어"),
    )
]

EFFECT_CHOICES = [
    app_commands.Choice(name=f"{name} — {desc}"[:100], value=name) for name, (desc, _) in EFFECTS.items()
]


async def _with_effect(data: bytes, effect: str | None, label: str) -> tuple[bytes, str]:
    """`data` with `effect` applied (if any), and the label saying so."""
    if not effect:
        return data, label
    mp3, _ = await asyncio.to_thread(
        apply_effects, data, [effect], 0.0, None, config.max_voice_playback_seconds
    )
    return mp3, f"{label} ({effect})"


def _preview(text: str, width: int = 60) -> str:
    text = text.replace("\n", " ")
    return text if len(text) <= width else text[: width - 3] + "..."


class VoiceCog(commands.Cog):
    def __init__(self, bot: commands.Bot) -> None:
        self.bot = bot

    @commands.Cog.listener()
    async def on_voice_state_update(
        self, member: discord.Member, before: discord.VoiceState, after: discord.VoiceState
    ) -> None:
        """Leave once the bot is the only one left listening."""
        if member.bot or before.channel is None or before.channel == after.channel:
            return
        vc = member.guild.voice_client
        if not isinstance(vc, discord.VoiceClient) or vc.channel != before.channel:
            return
        if not voice_player.is_alone(vc):
            return
        await asyncio.sleep(ALONE_GRACE_SECONDS)
        if vc.is_connected() and voice_player.is_alone(vc):
            await voice_player.leave(member.guild)
            log.info(f"🔇 Left voice in {member.guild.name}: everyone else left.")

    voice = app_commands.Group(
        name="voice",
        description="Talk and play audio in your voice channel",
        guild_only=True,
    )

    async def _connected(self, interaction: discord.Interaction) -> discord.VoiceClient | None:
        """Join the caller's channel, or answer the interaction with why not."""
        member = interaction.user
        if not isinstance(member, discord.Member):
            await interaction.followup.send("⚠️ This only works in a server.", ephemeral=True)
            return None
        vc = await voice_player.connect(member)
        if isinstance(vc, str):
            await interaction.followup.send(f"⚠️ {vc}", ephemeral=True)
            return None
        return vc

    @voice.command(name="join", description="Join your voice channel")
    async def join_cmd(self, interaction: discord.Interaction) -> None:
        if await refused(interaction):
            return
        await interaction.response.defer(ephemeral=True)
        vc = await self._connected(interaction)
        if vc is not None:
            await interaction.followup.send(f"🔊 Joined {vc.channel.mention}.", ephemeral=True)

    @voice.command(name="live", description="Talk with the bot in your voice channel (run again to stop listening)")
    @app_commands.describe(language="The language you'll speak (default: detect it, which mishears more)")
    @app_commands.choices(language=LANGUAGE_CHOICES)
    async def live_cmd(self, interaction: discord.Interaction, language: str | None = None) -> None:
        from bananabot.platform.discord.voice import live_session
        from bananabot.audio.audio_state import is_transcription_enabled
        from bananabot.platform.discord.voice.voice_receive import ReceivingVoiceClient

        if live_session.session_for(interaction.guild) is not None:
            await live_session.stop(interaction.guild)
            await interaction.response.send_message("🎙️ Stopped listening.")
            return
        if await refused(interaction):
            return
        if not is_transcription_enabled():
            await interaction.response.send_message(
                "⚠️ Transcription is turned off on the admin page, so I can't hear anyone.", ephemeral=True
            )
            return
        await interaction.response.defer()
        vc = await self._connected(interaction)
        if vc is None:
            return
        if not isinstance(vc, ReceivingVoiceClient):
            # Joined before live mode existed in this process: rejoin as a listener.
            channel = vc.channel
            await vc.disconnect()
            vc = await channel.connect(cls=ReceivingVoiceClient, self_deaf=True)
        await live_session.start(self.bot, vc, language)
        await interaction.followup.send(
            f"🎙️ Listening in {vc.channel.mention}. Just talk — I'll join in when I have something to say. "
            "`/voice live` again to stop."
        )

    @voice.command(name="leave", description="Leave the voice channel and clear the queue")
    async def leave_cmd(self, interaction: discord.Interaction) -> None:
        await interaction.response.send_message(
            f"🔇 {await voice_player.leave(interaction.guild)}", ephemeral=True
        )

    @voice.command(name="say", description="Speak text aloud in your voice channel")
    @app_commands.describe(
        text="The exact words to speak",
        voice="Who speaks it (default: the server's default voice)",
        effect="A sound effect on top (default: none)",
    )
    @app_commands.choices(voice=VOICE_CHOICES, effect=EFFECT_CHOICES)
    async def say_cmd(
        self,
        interaction: discord.Interaction,
        text: str,
        voice: str | None = None,
        effect: str | None = None,
    ) -> None:
        cleaned = text.strip()
        if not cleaned or len(cleaned) > MAX_SPEECH_CHARS:
            await interaction.response.send_message(
                f"⚠️ Text must be 1–{MAX_SPEECH_CHARS} characters.", ephemeral=True
            )
            return
        if await refused(interaction):
            return
        await interaction.response.defer()
        vc = await self._connected(interaction)
        if vc is None:
            return
        try:
            wav = await synthesize_speech(cleaned, voice)
        except Exception as exc:
            log.error(f"/voice say synthesis failed: {exc}", exc_info=True)
            await interaction.followup.send(f"⚠️ Failed to synthesize speech: {exc}")
            return
        name = resolve_voice(voice).label.split(" (")[0]
        try:
            wav, label = await _with_effect(wav, effect, f'{name}: "{_preview(cleaned)}"')
        except AudioError as exc:
            await interaction.followup.send(f"⚠️ {exc}")
            return
        status = await voice_player.enqueue(vc, label, wav)
        await interaction.followup.send(f"🎙️ {status}")

    @voice.command(name="play", description="Play a music library track or an uploaded file in your voice channel")
    @app_commands.describe(
        track="A music library title (fuzzy matched)",
        file="An audio or video file to play instead",
        effect="A sound effect on top (default: none)",
    )
    @app_commands.choices(effect=EFFECT_CHOICES)
    async def play_cmd(
        self,
        interaction: discord.Interaction,
        track: str | None = None,
        file: discord.Attachment | None = None,
        effect: str | None = None,
    ) -> None:
        if not track and file is None:
            await interaction.response.send_message(
                "⚠️ Give a `track` title or attach a `file`.", ephemeral=True
            )
            return
        if await refused(interaction):
            return
        await interaction.response.defer()
        vc = await self._connected(interaction)
        if vc is None:
            return

        if file is not None:
            data = await download_attachment_bytes(file)
            if data is None:
                await interaction.followup.send(f"⚠️ Could not download {file.filename}.")
                return
            label = file.filename
        else:
            found = await resolve_track(track or "")
            if isinstance(found, str):
                await interaction.followup.send(f"⚠️ {found.removeprefix('Error: ')}")
                return
            data = await download_track(found, config.max_attachment_bytes, "the attachment limit")
            if isinstance(data, str):
                await interaction.followup.send(f"⚠️ {data.removeprefix('Error: ')}")
                return
            label = f"**{found.title}**"

        try:
            data, label = await _with_effect(data, effect, label)
        except AudioError as exc:
            await interaction.followup.send(f"⚠️ {exc}")
            return
        await interaction.followup.send(f"🎵 {await voice_player.enqueue(vc, label, data)}")

    @play_cmd.autocomplete("track")
    async def _track_autocomplete(self, interaction: discord.Interaction, current: str):
        from bananabot.tools.music_tools import _fetch_manifest

        try:
            tracks = await _fetch_manifest()
        except Exception:
            return []
        lowered = current.lower()
        return [
            app_commands.Choice(name=t.title[:100], value=t.title[:100])
            for t in tracks
            if lowered in t.title.lower()
        ][:25]

    @voice.command(name="skip", description="Skip what's playing")
    async def skip_cmd(self, interaction: discord.Interaction) -> None:
        await interaction.response.send_message(f"⏭️ {voice_player.skip(interaction.guild)}")

    @voice.command(name="stop", description="Stop playback and clear the queue")
    async def stop_cmd(self, interaction: discord.Interaction) -> None:
        await interaction.response.send_message(f"⏹️ {voice_player.stop(interaction.guild)}")

    @voice.command(name="queue", description="Show what's playing and what's next")
    async def queue_cmd(self, interaction: discord.Interaction) -> None:
        await interaction.response.send_message(
            voice_player.describe_queue(interaction.guild), ephemeral=True
        )


async def setup(bot: commands.Bot) -> None:
    await bot.add_cog(VoiceCog(bot))
