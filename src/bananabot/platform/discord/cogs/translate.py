from __future__ import annotations

import discord
from discord import app_commands
from discord.ext import commands

from bananabot.settings.config import config
from bananabot.rendering.error_messages import lms_error_msg
from bananabot.rendering.markdown_text import ensure_closed_markdown
from bananabot.rendering.reply_footer import get_footer_text
from bananabot.rendering.trace_format import format_tool_events
from bananabot.interfaces.reply import SentMessage
from bananabot.platform.discord.embed_stream import embed_updates
from bananabot.platform.discord.sent_messages import note_sent_message
from bananabot.pipeline import reply_details
from bananabot.pipeline.context import ChatMessage
from bananabot.pipeline.generation import run_managed_request
from bananabot.platform.discord.command_params import SHARED_DESCRIBES
from bananabot.platform.discord.rate_limit_notice import deny_rate_limited
from bananabot.log import get_logger
from bananabot.pipeline.prompts import TRANSLATE_PROMPT
from bananabot.platform.discord.reply import DiscordReplySink

log = get_logger(__name__)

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

        if await deny_rate_limited(interaction):
            return

        await interaction.response.defer(thinking=True, ephemeral=private)

        try:
            sys_prompt = TRANSLATE_PROMPT.replace("{LANGUAGE}", to_lang)

            async def publish(desc: str, sent: SentMessage | None) -> None:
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

            async def on_finalize(reply: str, model: str, used_vision: bool, tokens: int, tps: float, reasoning: str, sent: SentMessage | None, used_tools: list[dict] | None) -> None:
                prefix = format_tool_events(used_tools)
                embed = (
                    discord.Embed(color=0x4CAF50, title=f"🌐 Translation → {to_lang}")
                    .add_field(name="Original", value=text[:config.max_discord_embed_length], inline=False)
                    .add_field(
                        name=to_lang,
                        value=prefix + ensure_closed_markdown(reply[:config.max_discord_embed_length]),
                        inline=False,
                    )
                    .set_footer(text=get_footer_text(model, used_vision, "", tokens, reasoning, used_tools, details=reply_details.current()) or None)
                )

                note_sent_message(await interaction.edit_original_response(embeds=[embed]))

            await run_managed_request(
                sink=DiscordReplySink.from_target(self.bot, interaction),
                system_prompt=sys_prompt,
                messages=[ChatMessage(role="user", content=text)],
                on_update_callback=embed_updates(publish),
                on_finalize_callback=on_finalize,
            )

        except Exception as err:
            log.error(f"Error in translate command: {err}")
            await interaction.followup.send(lms_error_msg(err), ephemeral=True)


async def setup(bot: commands.Bot) -> None:
    await bot.add_cog(TranslateCog(bot))
