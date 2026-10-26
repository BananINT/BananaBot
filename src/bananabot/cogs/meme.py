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


async def setup(bot: commands.Bot) -> None:
    await bot.add_cog(MemeCog(bot))
