"""
cogs/translate.py — /translate: translate text to a target language.
"""
from __future__ import annotations

import discord
from discord import app_commands
from discord.ext import commands

from bananabot.config import config
from bananabot.helpers import ensure_closed_markdown, get_footer_text, lms_error_msg
from bananabot.lms import LmsMessage, run_managed_request
from bananabot.command_params import SHARED_DESCRIBES, pre_flight
from bananabot.rate_limiter import check_rate_limit, rate_limit_message
from bananabot.log import get_logger

log = get_logger(__name__)


class TranslateCog(commands.Cog):
    def __init__(self, bot: commands.Bot) -> None:
        self.bot = bot

    @app_commands.command(name="translate", description="Translate text to another language")
    @app_commands.describe(
        text="Text to translate",
        language="Target language (e.g. French, Spanish, Japanese)",
        private=SHARED_DESCRIBES["private"],
    )
    @app_commands.allowed_installs(guilds=True, users=True)
    @app_commands.allowed_contexts(guilds=True, dms=True, private_channels=True)
    async def translate(
        self,
        interaction: discord.Interaction,
        text: str,
        language: str,
        private: bool = True,
    ) -> None:
        # Check rate limit
        allowed, retry_after = await check_rate_limit(interaction.user.id)
        if not allowed:
            await interaction.response.send_message(
                rate_limit_message(retry_after),
                ephemeral=True,
            )
            return

        if len(text) > config.max_llm_input_length:
            text = text[:config.max_llm_input_length]

        await interaction.response.defer(thinking=True, ephemeral=private)

        try:
            sys_prompt = config.translate_prompt.replace("{LANGUAGE}", language)

            # Run preflight check
            model_id = config.smart_model or config.fast_model or ""
            await pre_flight(
                interaction,
                model_id=model_id,
                messages=[LmsMessage(role="user", content=text)],
                system_prompt=sys_prompt,
            )

            async def on_update(partial: str, model: str, state: str, sent: discord.Message | None) -> discord.Message | None:
                desc = ensure_closed_markdown(partial[:config.max_discord_embed_length])

                embed = (
                    discord.Embed(color=0x4CAF50, title=f"🌐 Translation → {language}")
                    .add_field(name="Original", value=text[:config.max_discord_embed_length], inline=False)
                    .add_field(
                        name=language,
                        value=desc,
                        inline=False,
                    )
                )
                await interaction.edit_original_response(embeds=[embed])
                return None

            async def on_finalize(reply: str, model: str, used_vision: bool, tokens: int, tps: float, reasoning: str, sent: discord.Message | None) -> None:
                embed = (
                    discord.Embed(color=0x4CAF50, title=f"🌐 Translation → {language}")
                    .add_field(name="Original", value=text[:config.max_discord_embed_length], inline=False)
                    .add_field(
                        name=language,
                        value=ensure_closed_markdown(reply[:config.max_discord_embed_length]),
                        inline=False,
                    )
                    .set_footer(text=get_footer_text(model, used_vision, "Translation", tokens, tps))
                )
                await interaction.edit_original_response(embeds=[embed])

            await run_managed_request(
                bot=self.bot,
                target=interaction,
                system_prompt=sys_prompt,
                messages=[LmsMessage(role="user", content=text)],
                force_model=config.smart_model or None,
                on_update_callback=on_update,
                on_finalize_callback=on_finalize,
            )

        except Exception as err:
            log.error(f"Error in translate command: {err}")
            await interaction.followup.send(lms_error_msg(err), ephemeral=True)


async def setup(bot: commands.Bot) -> None:
    await bot.add_cog(TranslateCog(bot))
