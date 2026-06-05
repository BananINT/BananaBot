"""
cogs/tldr.py — /tldr: summarize the last N messages in the channel.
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

TLDR_JSON_SCHEMA = {
    "type": "json",
    "jsonSchema": {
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
        show_tokens=SHARED_DESCRIBES["show_tokens"],
    )
    @app_commands.allowed_installs(guilds=True, users=True)
    @app_commands.allowed_contexts(guilds=True, dms=True, private_channels=True)
    async def tldr(
        self,
        interaction: discord.Interaction,
        count: app_commands.Range[int, 2, 50] = 15,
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

        await interaction.response.defer(ephemeral=private)

        op = ActiveOp(
            requester_id=interaction.user.id,
            requester_name=interaction.user.display_name,
        )
        active_ops[channel_id] = op

        try:
            fetched = [m async for m in interaction.channel.history(limit=count + 1)]
            msgs = [
                m for m in reversed(fetched)
                if (m.author.id == self.bot.user.id or not m.author.bot)
                and m.content.strip()
            ][:count]

            if len(msgs) < 2:
                await interaction.followup.send("⚠️ Not enough messages to summarize.", ephemeral=True)
                return

            conversation = "\n".join(
                f"{m.author.display_name}: {m.content}" for m in msgs
            )

            # Run preflight check
            model_id = config.smart_model or config.fast_model or ""
            await pre_flight(
                interaction,
                show_tokens=show_tokens,
                model_id=model_id,
                messages=[LmsMessage(role="user", content=conversation)],
                system_prompt=config.tldr_prompt,
            )

            # Streaming embed update
            async def on_update(partial: str, model: str) -> None:
                if partial.strip().startswith("{"):
                    desc = f"```json\n{ensure_closed_markdown(partial[:4000])}\n```"
                else:
                    desc = ensure_closed_markdown(partial[:4096])
                embed = (
                    discord.Embed(color=0x2196F3, title=f"📋 TL;DR — Last {len(msgs)} messages")
                    .set_description(desc)
                )
                await interaction.edit_original_response(embeds=[embed])

            try:
                # Try structured generation
                reply, model, used_vision = await generate_response(
                    system_prompt=config.tldr_prompt,
                    messages=[LmsMessage(role="user", content=conversation)],
                    username=interaction.user.display_name,
                    force_model=config.smart_model or None,
                    on_update=on_update,
                    channel_id=channel_id,
                    response_format=TLDR_JSON_SCHEMA,
                )

                import json
                try:
                    data = json.loads(reply)
                    summary = data.get("summary", "")
                    action_items = data.get("action_items", [])
                    key_decisions = data.get("key_decisions", [])

                    embed = discord.Embed(
                        color=0x2196F3,
                        title=f"📋 TL;DR — Last {len(msgs)} messages",
                        timestamp=discord.utils.utcnow()
                    )
                    if summary:
                        embed.add_field(name="📝 Summary", value=summary, inline=False)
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
                    embed.set_footer(text=get_footer_text(model, used_vision, "Structured TL;DR"))
                    await interaction.edit_original_response(embeds=[embed])
                    return
                except json.JSONDecodeError:
                    log.warning("Structured TL;DR reply was not valid JSON, using plain text formatting.")
            except Exception as exc:
                log.warning(f"Structured TL;DR failed or unsupported: {exc}. Falling back to plain text...")
                # Run standard generation without schema
                reply, model, used_vision = await generate_response(
                    system_prompt=config.tldr_prompt,
                    messages=[LmsMessage(role="user", content=conversation)],
                    username=interaction.user.display_name,
                    force_model=config.smart_model or None,
                    on_update=on_update,
                    channel_id=channel_id,
                )

            embed = (
                discord.Embed(color=0x2196F3, title=f"📋 TL;DR — Last {len(msgs)} messages")
                .set_description(ensure_closed_markdown(reply[:4096]))
                .set_footer(text=get_footer_text(model, used_vision, "Summarized"))
            )
            await interaction.edit_original_response(embeds=[embed])

        except Exception as err:
            if is_abort_error(err) and op.aborted_by_id:
                ftg: FtgCog | None = self.bot.cogs.get("FtgCog")  # type: ignore[assignment]
                if ftg:
                    await ftg.send_cancellation_dms(op, interaction.channel)
            else:
                log.error(f"Error in tldr command: {err}")
                await interaction.followup.send(lms_error_msg(err), ephemeral=True)
        finally:
            active_ops.pop(channel_id, None)


async def setup(bot: commands.Bot) -> None:
    await bot.add_cog(TldrCog(bot))
