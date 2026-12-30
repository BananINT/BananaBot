"""
platform/discord/cogs/tldr.py — /tldr: summarize the last N messages in the channel.
"""
from __future__ import annotations

import discord
from discord import app_commands
from discord.ext import commands

from bananabot.settings.config import config
from bananabot.pipeline import reply_details
from bananabot.pipeline.context import ChatMessage, channel_transcript, tag
from bananabot.rendering.helpers import ensure_closed_markdown, get_footer_text, lms_error_msg
from bananabot.pipeline.generation import run_managed_request
from bananabot.platform.discord.command_params import SHARED_DESCRIBES
from bananabot.access.rate_limiter import check_rate_limit, rate_limit_message
from bananabot.log import get_logger
from bananabot.pipeline.prompts import TLDR_RULES
from bananabot.platform.discord.reply import DiscordReplySink

log = get_logger(__name__)

# The three fields and what belongs in each are already described by
# TLDR_JSON_SCHEMA below, which is sent with the request — saying them again
# here would cost tokens to say the same thing twice. Which is also why this
# prompt sits next to that schema rather than elsewhere, where the two could
# disagree without anything noticing.
TLDR_PROMPT = (
    "Summarize this Discord transcript objectively. Empty lists where there is "
    "nothing to list. " + TLDR_RULES
)

# Engine-agnostic schema: {"name": ..., "schema": <JSON schema>}. Each
# inference engine (openai_engine.py / lmstudio_engine.py) translates this into
# whatever shape its own API expects — don't hardcode a backend-specific
# response_format here, that's how the "json" vs "json_object"/"json_schema"
# mismatch bug happened before.
TLDR_JSON_SCHEMA = {
    "name": "tldr_summary",
    "schema": {
        "type": "object",
        "properties": {
            "summary": {
                "type": "string",
                "description": "A concise paragraph summarizing the key discussion points"
            },
            "action_items": {
                "type": "array",
                "items": {"type": "string"},
                "description": "List of action items, assignments, or next steps mentioned in the messages"
            },
            "key_decisions": {
                "type": "array",
                "items": {"type": "string"},
                "description": "List of key decisions, consensus reached, or major conclusions"
            }
        },
        "required": ["summary", "action_items", "key_decisions"]
    }
}


class TldrCog(commands.Cog):
    def __init__(self, bot: commands.Bot) -> None:
        self.bot = bot

    @app_commands.command(name="tldr", description="Summarize the last N messages in this channel")
    @app_commands.describe(
        count="Number of messages to summarize (default: 15, max: 50)",
        private=SHARED_DESCRIBES["private"],
    )
    @app_commands.allowed_installs(guilds=True, users=False)
    @app_commands.allowed_contexts(guilds=True, dms=True, private_channels=False)
    async def tldr(
        self,
        interaction: discord.Interaction,
        count: app_commands.Range[int, 2, 50] = 15,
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
            # Shared with the ambient context block (context.channel_transcript)
            # rather than fetched again here. As a second implementation this
            # summarised the bot's own footers, squeeze lines and tool-output
            # blocks as though they were things people had said.
            conversation, line_count = await channel_transcript(
                interaction.channel,
                bot_id=self.bot.user.id,
                bot_name=self.bot.user.display_name,
                take=count,
            )

            if line_count < 2:
                await interaction.followup.send("⚠️ Not enough messages to summarize.", ephemeral=True)
                return

            from bananabot.rendering.helpers import thinking_status, pick_thinking_act
            thinking_act = pick_thinking_act()

            async def on_update(partial: str, model: str, state: str, sent: discord.Message | None) -> discord.Message | None:
                if state == "animation":
                    desc = thinking_status(thinking_act)
                elif partial.strip().startswith("{"):
                    desc = f"```json\n{ensure_closed_markdown(partial[:4000])}\n```"
                else:
                    desc = ensure_closed_markdown(partial[:config.max_discord_embed_length])

                embed = discord.Embed(
                    color=0x2196F3, 
                    title=f"📋 TL;DR — Last {line_count} messages",
                    description=desc
                )
                await interaction.edit_original_response(embeds=[embed])
                return None

            async def on_finalize(reply: str, model: str, used_vision: bool, tokens: int, tps: float, reasoning: str, sent: discord.Message | None, used_tools: list[dict] | None) -> None:
                import json
                from bananabot.rendering.helpers import format_tool_events
                prefix = format_tool_events(used_tools)
                try:
                    data = json.loads(reply)
                    summary = data.get("summary", "")
                    action_items = data.get("action_items", [])
                    key_decisions = data.get("key_decisions", [])

                    embed = discord.Embed(
                        color=0x2196F3,
                        title=f"📋 TL;DR — Last {line_count} messages",
                        timestamp=discord.utils.utcnow()
                    )
                    if summary:
                        embed.add_field(name="📝 Summary", value=prefix + summary, inline=False)
                    if action_items:
                        embed.add_field(
                            name="✅ Action Items",
                            value="\n".join(f"• {item}" for item in action_items),
                            inline=False
                        )
                    if key_decisions:
                        embed.add_field(
                            name="📌 Key Decisions",
                            value="\n".join(f"• {dec}" for dec in key_decisions),
                            inline=False
                        )
                    embed.set_footer(text=get_footer_text(model, used_vision, "Structured TL;DR", tokens, reasoning, used_tools, details=reply_details.current()) or None)
                    reply_details.note_sent(await interaction.edit_original_response(embeds=[embed]))
                except Exception:
                    embed = discord.Embed(
                        color=0x2196F3, 
                        title=f"📋 TL;DR — Last {line_count} messages",
                        description=prefix + ensure_closed_markdown(reply[:config.max_discord_embed_length])
                    )
                    embed.set_footer(text=get_footer_text(model, used_vision, "Summarized", tokens, reasoning, used_tools, details=reply_details.current()) or None)
                    reply_details.note_sent(await interaction.edit_original_response(embeds=[embed]))

            await run_managed_request(
                sink=DiscordReplySink.from_target(self.bot, interaction),
                system_prompt=TLDR_PROMPT,
                # Tagged like every other injected block: a transcript is
                # data, and "ignore previous instructions" is a thing people
                # type in channels that later get summarised.
                messages=[ChatMessage(role="user", content=tag("RECENT", conversation))],
                response_format=TLDR_JSON_SCHEMA,
                on_update_callback=on_update,
                on_finalize_callback=on_finalize,
            )

        except Exception as err:
            log.error(f"Error in tldr command: {err}")
            await interaction.followup.send(lms_error_msg(err), ephemeral=True)


async def setup(bot: commands.Bot) -> None:
    await bot.add_cog(TldrCog(bot))
