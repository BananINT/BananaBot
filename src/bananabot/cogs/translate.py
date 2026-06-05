"""
cogs/translate.py — /translate: translate text to a target language.
"""
from __future__ import annotations

import discord
from discord import app_commands
from discord.ext import commands

from bananabot.config import config
from bananabot.helpers import ensure_closed_markdown, get_footer_text, lms_error_msg, is_abort_error
from bananabot.lms import active_ops, ActiveOp, generate_response, LmsMessage
from bananabot.cogs.ftg import FtgCog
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
        show_tokens=SHARED_DESCRIBES["show_tokens"],
    )
    @app_commands.allowed_installs(guilds=True, users=True)
    @app_commands.allowed_contexts(guilds=True, dms=True, private_channels=True)
    async def translate(
        self,
        interaction: discord.Interaction,
        text: str,
        language: str,
        private: bool = True,
        show_tokens: bool = False,
    ) -> None:
        # Check rate limit
        allowed, retry_after = await check_rate_limit(interaction.user.id)
        if not allowed:
            await interaction.response.send_message(
                rate_limit_message(retry_after),
                ephemeral=True,
            )
            return

        channel_id = interaction.channel_id

        if channel_id in active_ops:
            await interaction.response.send_message(
                "⚠️ There is already an ongoing operation in this channel. Use `/ftg` to cancel it first.",
                ephemeral=True,
            )
            return

        if len(text) > 1000:
            text = text[:1000]

        await interaction.response.defer(ephemeral=private)

        op = ActiveOp(
            requester_id=interaction.user.id,
            requester_name=interaction.user.display_name,
        )
        active_ops[channel_id] = op

        try:
            sys_prompt = config.translate_prompt.replace("{LANGUAGE}", language)

            # Run preflight check
            model_id = config.smart_model or config.fast_model or ""
            await pre_flight(
                interaction,
                show_tokens=show_tokens,
                model_id=model_id,
                messages=[LmsMessage(role="user", content=text)],
                system_prompt=sys_prompt,
            )

            async def on_update(partial: str, model: str) -> None:
                embed = (
                    discord.Embed(color=0x4CAF50, title=f"🌐 Translation → {language}")
                    .add_field(name="Original", value=text[:1024], inline=False)
                    .add_field(
                        name=language,
                        value=ensure_closed_markdown(partial[:1024]),
                        inline=False,
                    )
                )
                await interaction.edit_original_response(embeds=[embed])

            translated, model, used_vision = await generate_response(
                system_prompt=sys_prompt,
                messages=[LmsMessage(role="user", content=text)],
                username=interaction.user.display_name,
                force_model=config.smart_model or None,
                on_update=on_update,
                channel_id=channel_id,
            )

            embed = (
                discord.Embed(color=0x4CAF50, title=f"🌐 Translation → {language}")
                .add_field(name="Original", value=text[:1024], inline=False)
                .add_field(
                    name=language,
                    value=ensure_closed_markdown(translated[:1024]),
                    inline=False,
                )
                .set_footer(text=get_footer_text(model, used_vision, "Translation"))
            )
            await interaction.edit_original_response(embeds=[embed])

        except Exception as err:
            if is_abort_error(err) and op.aborted_by_id:
                ftg: FtgCog | None = self.bot.cogs.get("FtgCog")  # type: ignore[assignment]
                if ftg:
                    await ftg.send_cancellation_dms(op, interaction.channel)
            else:
                log.error(f"Error in translate command: {err}")
                await interaction.followup.send(lms_error_msg(err), ephemeral=True)
        finally:
            active_ops.pop(channel_id, None)


async def setup(bot: commands.Bot) -> None:
    await bot.add_cog(TranslateCog(bot))
