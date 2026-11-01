"""
cogs/audio.py — audio for people, not just for the model.

  - /audio transcribe | effects | tune — the model's audio tools, direct.
  - "Transcribe" and "Read aloud" message context menus (right-click →
    Apps), which work on any message including other people's.
  - Auto-transcription: when the admin turns it on, every voice message in
    a server gets its transcript replied under it.
"""
from __future__ import annotations

import asyncio
import io

import discord
from discord import app_commands
from discord.ext import commands

from bananabot.audio import (
    EFFECTS,
    INSTRUMENTS,
    AudioError,
    apply_effects,
    format_seconds,
    parse_effects,
    render_tune,
)
from bananabot.audio_state import is_auto_transcribe_enabled, is_transcription_enabled
from bananabot.audio_ui import (
    has_sound,
    message_text,
    read_aloud,
    sound_attachments,
    transcribe_all,
    transcript_embed,
    transcript_file,
    transcription_off_note,
)
from bananabot.attachments import download_attachment_bytes
from bananabot.config import config
from bananabot.log import get_logger
from bananabot.rate_limiter import check_rate_limit, rate_limit_message

log = get_logger(__name__)

INSTRUMENT_CHOICES = [app_commands.Choice(name=i, value=i) for i in INSTRUMENTS]


async def _effects_autocomplete(interaction: discord.Interaction, current: str):
    """Completes the last name in a comma-separated chain."""
    head, _, last = current.rpartition(",")
    prefix = f"{head}, " if head else ""
    last = last.strip().lower()
    return [
        app_commands.Choice(name=f"{prefix}{name} — {desc}"[:100], value=f"{prefix}{name}"[:100])
        for name, (desc, _) in EFFECTS.items()
        if name.startswith(last)
    ][:25]


async def _rate_limited(interaction: discord.Interaction) -> bool:
    allowed, retry_after = await check_rate_limit(interaction.user.id)
    if not allowed:
        await interaction.response.send_message(rate_limit_message(retry_after), ephemeral=True)
    return not allowed


class AudioCog(commands.Cog):
    def __init__(self, bot: commands.Bot) -> None:
        self.bot = bot
        self._menus = [
            app_commands.ContextMenu(name="Transcribe audio", callback=self.transcribe_menu),
            app_commands.ContextMenu(name="Read aloud", callback=self.read_aloud_menu),
        ]
        for menu in self._menus:
            menu.allowed_installs = app_commands.AppInstallationType(guild=True, user=True)
            menu.allowed_contexts = app_commands.AppCommandContext(
                guild=True, dm_channel=True, private_channel=True
            )
            self.bot.tree.add_command(menu)

    async def cog_unload(self) -> None:
        for menu in self._menus:
            self.bot.tree.remove_command(menu.name, type=menu.type)

    audio = app_commands.Group(
        name="audio",
        description="Transcribe, remix and compose audio",
        allowed_installs=app_commands.AppInstallationType(guild=True, user=True),
        allowed_contexts=app_commands.AppCommandContext(guild=True, dm_channel=True, private_channel=True),
    )

    # ── /audio transcribe ─────────────────────────────────────────────────────

    @audio.command(name="transcribe", description="Transcribe a voice message, audio file or video")
    @app_commands.describe(
        file="The audio or video file",
        language='ISO code like "fr" or "en" (default: auto-detect)',
        timestamps="Show [m:ss] times per line (default: false)",
        private="Only you can see the transcript (default: true)",
    )
    async def transcribe_cmd(
        self,
        interaction: discord.Interaction,
        file: discord.Attachment,
        language: str | None = None,
        timestamps: bool = False,
        private: bool = True,
    ) -> None:
        if not has_sound(file):
            await interaction.response.send_message(f"⚠️ `{file.filename}` isn't audio or video.", ephemeral=True)
            return
        if not is_transcription_enabled():
            await interaction.response.send_message(transcription_off_note(), ephemeral=True)
            return
        if await _rate_limited(interaction):
            return
        await interaction.response.defer(ephemeral=private, thinking=True)
        results = await transcribe_all([file], (language or "").strip().lower() or None)
        file_out = transcript_file(results)
        await interaction.followup.send(
            embed=transcript_embed(results, timestamps=timestamps),
            **({"file": file_out} if file_out else {}),
            ephemeral=private,
        )

    # ── /audio effects ────────────────────────────────────────────────────────

    @audio.command(name="effects", description="Apply sound effects to an audio or video file")
    @app_commands.describe(
        file="The audio or video file",
        effects='One or more, comma separated, e.g. "nightcore, reverb"',
        start="Seconds into the clip to start from (default 0)",
        end="Seconds into the clip to stop at (default: the end)",
    )
    @app_commands.autocomplete(effects=_effects_autocomplete)
    async def effects_cmd(
        self,
        interaction: discord.Interaction,
        file: discord.Attachment,
        effects: str,
        start: float = 0.0,
        end: float | None = None,
    ) -> None:
        if not has_sound(file):
            await interaction.response.send_message(f"⚠️ `{file.filename}` isn't audio or video.", ephemeral=True)
            return
        try:
            names = parse_effects(effects)
        except AudioError as exc:
            await interaction.response.send_message(f"⚠️ {exc}", ephemeral=True)
            return
        if await _rate_limited(interaction):
            return
        await interaction.response.defer(thinking=True)
        data = await download_attachment_bytes(file)
        if data is None:
            await interaction.followup.send(f"⚠️ Could not download `{file.filename}`.")
            return
        try:
            mp3, seconds = await asyncio.to_thread(
                apply_effects, data, names, max(0.0, start), end if end and end > 0 else None,
                config.max_voice_playback_seconds,
            )
        except AudioError as exc:
            await interaction.followup.send(f"⚠️ {exc}")
            return
        limit = getattr(interaction.guild, "filesize_limit", 10 * 1024 * 1024)
        if len(mp3) > limit:
            await interaction.followup.send("⚠️ The result is over this channel's upload limit; try a shorter start/end window.")
            return
        stem = file.filename.rsplit(".", 1)[0][:40] or "audio"
        await interaction.followup.send(
            f"🎛️ **{', '.join(names)}** · {format_seconds(seconds)}",
            file=discord.File(io.BytesIO(mp3), filename=f"{stem}_{'_'.join(names)}.mp3"),
        )

    # ── /audio tune ───────────────────────────────────────────────────────────

    @audio.command(name="tune", description="Compose a short melody from note text")
    @app_commands.describe(
        notes='Space-separated notes, e.g. "C4/8 E4/8 G4/4 R/8 C5/2" (R = rest, + = chord)',
        tempo="Beats per minute, 30–300 (default 120)",
        instrument="Sound of the synth (default: square)",
    )
    @app_commands.choices(instrument=INSTRUMENT_CHOICES)
    async def tune_cmd(
        self,
        interaction: discord.Interaction,
        notes: str,
        tempo: app_commands.Range[int, 30, 300] = 120,
        instrument: str = "square",
    ) -> None:
        await interaction.response.defer(thinking=True)
        try:
            mp3, seconds = await asyncio.to_thread(render_tune, notes, tempo, instrument)
        except AudioError as exc:
            await interaction.followup.send(f"⚠️ {exc}")
            return
        await interaction.followup.send(
            f"🎹 {instrument} · {tempo} bpm · {format_seconds(seconds)}",
            file=discord.File(io.BytesIO(mp3), filename="tune.mp3"),
        )

    # ── Context menus ─────────────────────────────────────────────────────────

    async def transcribe_menu(self, interaction: discord.Interaction, message: discord.Message) -> None:
        clips = sound_attachments(message)
        if not clips:
            await interaction.response.send_message("⚠️ That message has no audio or video.", ephemeral=True)
            return
        if not is_transcription_enabled():
            await interaction.response.send_message(transcription_off_note(), ephemeral=True)
            return
        if await _rate_limited(interaction):
            return
        await interaction.response.defer(ephemeral=True, thinking=True)
        results = await transcribe_all(clips)
        file_out = transcript_file(results)
        await interaction.followup.send(
            embed=transcript_embed(results),
            **({"file": file_out} if file_out else {}),
            ephemeral=True,
        )

    async def read_aloud_menu(self, interaction: discord.Interaction, message: discord.Message) -> None:
        if await _rate_limited(interaction):
            return
        await interaction.response.defer(ephemeral=True, thinking=True)
        try:
            file = await read_aloud(message_text(message))
        except Exception as exc:
            log.error(f"Read aloud failed: {exc}", exc_info=True)
            await interaction.followup.send(f"⚠️ Failed to synthesize speech: {exc}", ephemeral=True)
            return
        if file is None:
            await interaction.followup.send("⚠️ That message has no text to read.", ephemeral=True)
            return
        await interaction.followup.send(file=file, ephemeral=True)

    # ── Auto-transcription ────────────────────────────────────────────────────

    @commands.Cog.listener()
    async def on_message(self, message: discord.Message) -> None:
        if message.author.bot or message.guild is None:
            return
        if not (is_auto_transcribe_enabled() and is_transcription_enabled()):
            return
        voice_notes = [a for a in message.attachments if a.is_voice_message()]
        if not voice_notes:
            return
        # A voice reply to the bot is a request (cogs/ask.py), and that
        # answer already carries what was said.
        resolved = getattr(message.reference, "resolved", None) if message.reference else None
        if getattr(getattr(resolved, "author", None), "id", None) == self.bot.user.id:
            return
        from bananabot.lockdown_state import is_locked

        if is_locked():
            return

        results = await transcribe_all(voice_notes)
        if not any(r.transcript is not None and r.transcript.text for r in results):
            return
        try:
            await message.reply(embed=transcript_embed(results), mention_author=False, silent=True)
        except discord.HTTPException as exc:
            log.warning(f"Could not post auto-transcript in #{getattr(message.channel, 'name', '?')}: {exc}")


async def setup(bot: commands.Bot) -> None:
    await bot.add_cog(AudioCog(bot))
