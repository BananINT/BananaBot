"""
cogs/meme.py — /meme slash command to fetch and share memes directly.
"""
from __future__ import annotations

import io
from typing import Optional

import discord
from discord import app_commands
from discord.ext import commands
import httpx

from bananabot.log import get_logger
from bananabot.tools.meme_tools import (
    FETCH_TIMEOUT_SECONDS,
    USER_AGENT,
    download_image_bytes,
    fetch_meme_data,
    sanitize_subreddit,
)

log = get_logger(__name__)


class MemeCog(commands.Cog):
    def __init__(self, bot: commands.Bot) -> None:
        self.bot = bot

    @app_commands.command(name="meme", description="Fetch a random meme from Reddit (via Meme-Api).")
    @app_commands.describe(
        subreddit="Optional subreddit name or topic (e.g. ProgrammerHumor, wholesomememes, me_irl).",
        private="Only you can see the meme.",
    )
    async def meme(
        self,
        interaction: discord.Interaction,
        subreddit: Optional[str] = None,
        private: bool = False,
    ) -> None:
        await interaction.response.defer(thinking=True, ephemeral=private)

        clean_sub = sanitize_subreddit(subreddit or "")
        channel = interaction.channel
        channel_nsfw = False
        if channel:
            if hasattr(channel, "is_nsfw") and callable(channel.is_nsfw):
                channel_nsfw = bool(channel.is_nsfw())
            else:
                channel_nsfw = bool(getattr(channel, "nsfw", False))

        headers = {"User-Agent": USER_AGENT}
        try:
            async with httpx.AsyncClient(headers=headers, timeout=FETCH_TIMEOUT_SECONDS, follow_redirects=True) as client:
                candidates = await fetch_meme_data(client, clean_sub, count=3)
                if not candidates:
                    sub_label = f"r/{clean_sub}" if clean_sub else "default subreddits"
                    await interaction.followup.send(f"⚠️ No memes found for {sub_label}.", ephemeral=True)
                    return

                for candidate in candidates:
                    is_nsfw = bool(candidate.get("nsfw", False))
                    if is_nsfw and not channel_nsfw:
                        continue

                    media_url = candidate.get("url", "")
                    if not media_url:
                        continue

                    res = await download_image_bytes(client, media_url)
                    if res is None:
                        continue

                    data, ext = res
                    post_id = candidate.get("postLink", "").rsplit("/", 1)[-1] or "img"
                    sub_name = candidate.get("subreddit", "memes")
                    is_spoiler = bool(candidate.get("spoiler", False))
                    spoiler_prefix = "SPOILER_" if is_spoiler else ""
                    filename = f"{spoiler_prefix}meme_{sub_name}_{post_id}.{ext}"

                    title = candidate.get("title", "Meme").strip()
                    author = candidate.get("author", "unknown").strip()
                    ups = candidate.get("ups", 0)
                    post_link = candidate.get("postLink", media_url)

                    discord_file = discord.File(io.BytesIO(data), filename=filename)
                    embed = discord.Embed(
                        title=title[:256],
                        url=post_link,
                        color=discord.Color.orange(),
                    )
                    embed.set_image(url=f"attachment://{filename}")
                    embed.set_footer(text=f"r/{sub_name} • Posted by u/{author} • 🔺 {ups:,} upvotes")

                    await interaction.followup.send(
                        file=discord_file,
                        embed=embed,
                        ephemeral=private,
                    )
                    return

                if all(c.get("nsfw", False) for c in candidates) and not channel_nsfw:
                    await interaction.followup.send(
                        "⚠️ The requested subreddit/meme contains NSFW content, which cannot be displayed in a non-NSFW channel.",
                        ephemeral=True,
                    )
                    return

                await interaction.followup.send("⚠️ Could not download a suitable meme image at this time.", ephemeral=True)

        except Exception as exc:
            log.warning(f"Error in /meme command: {exc}")
            await interaction.followup.send(f"⚠️ Failed to fetch meme: {exc}", ephemeral=True)

    @app_commands.command(
        name="automeme",
        description="Turn recent chat moments into a hilarious captioned meme.",
    )
    @app_commands.describe(
        ambient="How many recent chat messages to examine (default: 15)",
        private="Only you can see the response (default: false)",
    )
    async def automeme(
        self,
        interaction: discord.Interaction,
        ambient: app_commands.Range[int, 3, 30] = 15,
        private: bool = False,
    ) -> None:
        if not interaction.channel:
            await interaction.response.send_message("⚠️ This command can only be run in a channel.", ephemeral=True)
            return

        await interaction.response.defer(thinking=True, ephemeral=private)

        from bananabot.context import build_conversation
        from bananabot.generation import run_managed_request
        from bananabot.persona_manager import resolve_persona
        from bananabot.tools.meme_tools import create_meme

        user_messages = await build_conversation(
            interaction.channel,
            bot_id=self.bot.user.id,
            bot_name=self.bot.user.display_name,
            text="(Please generate an auto-meme summarizing the funny moments in the chat history above)",
            speaker=interaction.user.display_name,
            ambient=ambient,
        )

        resolved_persona = resolve_persona(channel_id=interaction.channel_id)
        sys_prompt = (
            f"{resolved_persona.system_prompt}\n\n"
            "You are the server's Meme Lord. Carefully examine the recent conversation history in this channel. "
            "Identify the funniest quote, contradiction, obsession, or absurd exchange between members.\n"
            "You MUST call the `create_meme` tool with one of the classic templates: "
            "'drake', 'distracted_boyfriend', 'two_buttons', 'buff_doge', 'expanding_brain', or 'clown_makeup'.\n"
            "Craft punchy, hilarious uppercase captions reflecting the real chat context and members' usernames. "
            "Accompany the meme with a short, witty one-sentence commentary."
        )

        await run_managed_request(
            bot=self.bot,
            target=interaction,
            system_prompt=sys_prompt,
            messages=user_messages,
            extra_info="",
            tools=[create_meme],
            show_tools=False,
            enable_thinking=False,
            show_thinking=False,
            show_artifacts=False,
        )


async def setup(bot: commands.Bot) -> None:
    await bot.add_cog(MemeCog(bot))
