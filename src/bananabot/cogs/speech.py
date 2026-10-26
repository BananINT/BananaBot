"""
cogs/speech.py — /speak slash command for direct Piper TTS synthesis.
"""
from __future__ import annotations

import io
import discord
from discord import app_commands
from discord.ext import commands

from bananabot.log import get_logger
from bananabot.tools.speech_tools import MAX_SPEECH_CHARS, synthesize_speech

log = get_logger(__name__)


class SpeechCog(commands.Cog):
    def __init__(self, bot: commands.Bot) -> None:
        self.bot = bot

    @app_commands.command(
        name="speak",
        description="Speak text aloud using the French Gilles voice via Piper TTS",
    )
    @app_commands.describe(
        text="The exact words or sentence for Gilles to speak aloud",
        private="Only you can see this response (default: false)",
    )
    async def speak_cmd(
        self,
        interaction: discord.Interaction,
        text: str,
        private: bool = False,
    ) -> None:
        cleaned = text.strip()
        if not cleaned:
            await interaction.response.send_message(
                "⚠️ Please provide text to speak.", ephemeral=True
            )
            return

        if len(cleaned) > MAX_SPEECH_CHARS:
            await interaction.response.send_message(
                f"⚠️ Text too long ({len(cleaned)} chars). Max length is {MAX_SPEECH_CHARS}.",
                ephemeral=True,
            )
            return

        await interaction.response.defer(ephemeral=private)

        try:
            audio_bytes = await synthesize_speech(cleaned)
            file = discord.File(io.BytesIO(audio_bytes), filename="speech.wav")
            preview = cleaned if len(cleaned) <= 120 else cleaned[:117] + "..."
            await interaction.followup.send(
                content=f"🎙️ **Gilles** says: *\"{preview}\"*",
                file=file,
                ephemeral=private,
            )
        except Exception as exc:
            log.error(f"Error in /speak command: {exc}", exc_info=True)
            await interaction.followup.send(
                f"⚠️ Failed to synthesize speech: {exc}", ephemeral=True
            )


async def setup(bot: commands.Bot) -> None:
    await bot.add_cog(SpeechCog(bot))
