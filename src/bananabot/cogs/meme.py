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
    MEME_SPECS,
    SUPPORTED_TEMPLATES,
    USER_AGENT,
    download_image_bytes,
    fetch_meme_data,
    recent_templates,
    sanitize_subreddit,
    suggest_templates,
    template_guide,
)

log = get_logger(__name__)

MEME_CHOICES = [
    app_commands.Choice(name="Woman Yelling at Cat (Accusation vs Confused Cat)", value="woman_yelling_at_cat"),
    app_commands.Choice(name="Change My Mind (Bold hot-take on desk sign)", value="change_my_mind"),
    app_commands.Choice(name="Two Buttons (Sweating dilemma)", value="two_buttons"),
    app_commands.Choice(name="Distracted Boyfriend (Shiny distraction)", value="distracted_boyfriend"),
    app_commands.Choice(name="Panik Kalm Panik (Emotional rollercoaster)", value="panik_kalm_panik"),
    app_commands.Choice(name="Always Has Been (Astronaut conspiracy)", value="always_has_been"),
    app_commands.Choice(name="Spider-Man Pointing (Mutual accusation/twins)", value="spiderman_pointing"),
    app_commands.Choice(name="This Is Fine (Dog in burning room)", value="this_is_fine"),
    app_commands.Choice(name="Disaster Girl (Smirking at chaos)", value="disaster_girl"),
    app_commands.Choice(name="Tuxedo Pooh (Casual vs Sophisticated)", value="tuxedo_pooh"),
    app_commands.Choice(name="Buff Doge vs Cheems (Past glory vs Present weak)", value="buff_doge"),
    app_commands.Choice(name="Drake (Disapproval vs Approval)", value="drake"),
    app_commands.Choice(name="Expanding Brain (4-stage galaxy brain)", value="expanding_brain"),
    app_commands.Choice(name="Clown Makeup (4-stage delusion)", value="clown_makeup"),
]

async def meme_template_autocomplete(
    interaction: discord.Interaction,
    current: str,
) -> list[app_commands.Choice[str]]:
    cur = current.strip().lower()
    if not cur:
        return MEME_CHOICES[:25]
    return [
        c for c in MEME_CHOICES
        if cur in c.name.lower() or cur in c.value.lower()
    ][:25]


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
        template="Optional meme template to use. Leave empty for automatic selection.",
        ambient="How many recent chat messages to examine (default: 15)",
        private="Only you can see the response (default: false)",
    )
    @app_commands.autocomplete(template=meme_template_autocomplete)
    async def automeme(
        self,
        interaction: discord.Interaction,
        template: Optional[str] = None,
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

        clean_template = None
        if template:
            key = template.strip().lower().replace(" ", "_").replace("-", "_")
            if key in SUPPORTED_TEMPLATES:
                clean_template = key

        if clean_template:
            template_section = (
                f"The user explicitly selected the '{clean_template}' template. "
                f"Call the `create_meme` tool with template='{clean_template}'.\n"
                f"{template_guide(clean_template)}"
            )
        else:
            channel_id = interaction.channel_id
            shortlist = suggest_templates(channel_id)
            recent = recent_templates(channel_id)
            others = [k for k in MEME_SPECS if k not in shortlist]
            avoid = (
                f"Used recently in this channel, so avoid unless perfect: {', '.join(recent)}.\n"
                if recent else ""
            )
            template_section = (
                "Pick the template whose joke SHAPE fits what happened. Start from this "
                "shortlist, and only go to the others if none of these fits:\n"
                + "\n".join(template_guide(k) for k in shortlist)
                + "\n\nOther templates:\n"
                + "\n".join(template_guide(k) for k in others)
                + f"\n\n{avoid}"
            )

        sys_prompt = (
            f"{resolved_persona.system_prompt}\n\n"
            "You are the server's Meme Lord. Carefully examine the recent conversation history in this channel. "
            "Identify the funniest quote, contradiction, obsession, or absurd exchange between members.\n\n"
            f"{template_section}\n\n"
            "Make exactly one real `create_meme` tool call: `template` is the id, and `texts` is an array "
            "of strings, one caption per slot in the order listed. Never write the call out as text.\n"
            "Captions are short and punchy, use the members' names and the real chat moments. "
            "After the tool call, add one short, witty sentence of commentary."
        )

        await run_managed_request(
            bot=self.bot,
            target=interaction,
            system_prompt=sys_prompt,
            messages=user_messages,
            extra_info="",
            tools=[create_meme],
            show_tools=False,
            enable_thinking=True,
            show_thinking=False,
            show_artifacts=False,
        )


async def setup(bot: commands.Bot) -> None:
    await bot.add_cog(MemeCog(bot))
