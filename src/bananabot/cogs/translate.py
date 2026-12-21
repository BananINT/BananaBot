"""
cogs/translate.py — /translate: translate text to a target language.
"""
from __future__ import annotations

import discord
from discord import app_commands
from discord.ext import commands

from bananabot.config import config
from bananabot.helpers import ensure_closed_markdown, get_footer_text, lms_error_msg
from bananabot.context import ChatMessage
from bananabot.generation import run_managed_request
from bananabot.command_params import SHARED_DESCRIBES
from bananabot.rate_limiter import check_rate_limit, rate_limit_message
from bananabot.log import get_logger
from bananabot.platform.discord.reply import DiscordReplySink

log = get_logger(__name__)

# {LANGUAGE} is filled in with the target language. The output rules are the
# whole prompt: a translation with a preamble ("Sure, here is the French:") is
# unusable, because the caller pastes what comes back.
TRANSLATE_PROMPT = (
    "Translate the text into {LANGUAGE}. Output the raw translation directly. "
    "Preserve the original tone and formatting."
)


class TranslateCog(commands.Cog):
    def __init__(self, bot: commands.Bot) -> None:
        self.bot = bot

    @app_commands.command(name="translate", description="Translate text to another language")
    @app_commands.describe(
        text="The text to translate",
        to_lang="Target language (e.g., 'French', 'es', 'Japanese')",
        private=SHARED_DESCRIBES["private"],
    )
    @app_commands.allowed_installs(guilds=True, users=True)
    @app_commands.allowed_contexts(guilds=True, dms=True, private_channels=True)
    async def translate(
        self,
        interaction: discord.Interaction,
        text: str,
        to_lang: str,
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

        await interaction.response.defer(thinking=True, ephemeral=private)

        try:
            sys_prompt = TRANSLATE_PROMPT.replace("{LANGUAGE}", to_lang)

            from bananabot.helpers import thinking_status, pick_thinking_act
            thinking_act = pick_thinking_act()

            async def on_update(partial: str, model: str, state: str, sent: discord.Message | None) -> discord.Message | None:
                if state == "animation":
                    desc = thinking_status(thinking_act)
                else:
                    desc = ensure_closed_markdown(partial[:config.max_discord_embed_length])

                embed = (
                    discord.Embed(color=0x4CAF50, title=f"🌐 Translation → {to_lang}")
                    .add_field(name="Original", value=text[:config.max_discord_embed_length], inline=False)
                    .add_field(
                        name=to_lang,
                        value=desc,
                        inline=False,
                    )
                )
                await interaction.edit_original_response(embeds=[embed])
                return None

            async def on_finalize(reply: str, model: str, used_vision: bool, tokens: int, tps: float, reasoning: str, sent: discord.Message | None, used_tools: list[dict] | None) -> None:
                from bananabot.helpers import format_tool_events
                prefix = format_tool_events(used_tools)
                embed = (
                    discord.Embed(color=0x4CAF50, title=f"🌐 Translation → {to_lang}")
                    .add_field(name="Original", value=text[:config.max_discord_embed_length], inline=False)
                    .add_field(
                        name=to_lang,
                        value=prefix + ensure_closed_markdown(reply[:config.max_discord_embed_length]),
                        inline=False,
                    )
                    .set_footer(text=get_footer_text(model, used_vision, "", tokens, tps, reasoning, used_tools) or None)
                )

                await interaction.edit_original_response(embeds=[embed])

            await run_managed_request(
                sink=DiscordReplySink.from_target(self.bot, interaction),
                system_prompt=sys_prompt,
                messages=[ChatMessage(role="user", content=text)],
                on_update_callback=on_update,
                on_finalize_callback=on_finalize,
            )

        except Exception as err:
            log.error(f"Error in translate command: {err}")
            await interaction.followup.send(lms_error_msg(err), ephemeral=True)


async def setup(bot: commands.Bot) -> None:
    await bot.add_cog(TranslateCog(bot))
