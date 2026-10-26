"""
cogs/meme.py — /meme slash command to fetch and share memes directly.
"""
from __future__ import annotations

import io
import random
from typing import Optional

import discord
from discord import app_commands
from discord.ext import commands
import httpx

from bananabot.log import get_logger
from bananabot.tools.meme_tools import (
    FETCH_TIMEOUT_SECONDS,
    SUPPORTED_TEMPLATES,
    USER_AGENT,
    download_image_bytes,
    fetch_meme_data,
    sanitize_subreddit,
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

TEMPLATE_GUIDES = [
    ("woman_yelling_at_cat", "someone complaining, accusing, or yelling vs a confused or smug reaction"),
    ("change_my_mind", "a bold controversial opinion, stubborn hot-take, or hill to die on"),
    ("two_buttons", "a difficult dilemma, two tough choices, or sweating over an indecision"),
    ("distracted_boyfriend", "abandoning work/plans or getting distracted by something new and shiny"),
    ("panik_kalm_panik", "a sudden crisis, a false sense of relief, followed by an even worse realization"),
    ("always_has_been", "a shocking revelation, conspiracy theory, or discovering the hidden truth"),
    ("spiderman_pointing", "two members doing or saying the exact same thing, hypocrisy, or twin accusations"),
    ("this_is_fine", "everything crashing down or in flames while someone stays completely nonchalant"),
    ("disaster_girl", "someone happily causing chaos, trolling, or enjoying a catastrophe"),
    ("tuxedo_pooh", "comparing an ordinary/crude way of saying something vs an overly fancy/sophisticated way"),
    ("buff_doge", "comparing legendary/competent past vs weak/clueless present"),
    ("drake", "rejecting one option and passionately approving another"),
    ("expanding_brain", "escalating 4-stage galaxy brain logic, from basic to transcendent"),
    ("clown_makeup", "gradual 4-stage self-delusion, bad decisions, or clown behavior"),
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
                f"You MUST call the `create_meme` tool using template='{clean_template}'."
            )
        else:
            shuffled_guide = random.sample(TEMPLATE_GUIDES, len(TEMPLATE_GUIDES))
            guide_lines = "\n".join(f"- '{k}': Best for {desc}" for k, desc in shuffled_guide)
            template_section = (
                "Choose the template whose comedic tone best matches what happened in the chat. "
                "Vary your selections based on the context:\n"
                f"{guide_lines}\n"
                "You MUST call the `create_meme` tool with your chosen template."
            )

        sys_prompt = (
            f"{resolved_persona.system_prompt}\n\n"
            "You are the server's Meme Lord. Carefully examine the recent conversation history in this channel. "
            "Identify the funniest quote, contradiction, obsession, or absurd exchange between members.\n\n"
            f"{template_section}\n\n"
            "When calling `create_meme`, ALWAYS supply captions as an ordered list of strings via `texts=[...]` "
            "following the exact visual reading order of the template:\n"
            "- 'panik_kalm_panik': texts=['Initial Panik (crisis)', 'Kalm (false relief/fix)', 'Realization Panik (even worse crisis)']\n"
            "- 'distracted_boyfriend': texts=['New Distraction (red dress)', 'Distracted Guy (center)', 'Ignored Girlfriend (blue dress)']\n"
            "- 'drake': texts=['Dislike/Rejection (top)', 'Approval/Preference (bottom)']\n"
            "- 'two_buttons': texts=['Left Button', 'Right Button', 'Sweating Character caption']\n"
            "- 'buff_doge': texts=['Buff Doge (past/strong)', 'Crying Cheems (present/weak)']\n"
            "- 'woman_yelling_at_cat': texts=['Screaming Woman (accusation)', 'Confused Cat (smug reaction)']\n"
            "- 'change_my_mind': texts=['Controversial Take on desk sign', 'Optional top header']\n"
            "- 'always_has_been': texts=['Astronaut 1 (\"Wait, it\'s all X?\")', 'Astronaut 2 (\"Always has been.\")', 'Optional Earth label']\n"
            "- 'spiderman_pointing': texts=['Left Spider-Man', 'Right Spider-Man', 'Optional bottom caption']\n"
            "- 'this_is_fine': texts=['Chaotic Disaster Situation', 'Nonchalant Reaction (\"THIS IS FINE\")']\n"
            "- 'disaster_girl': texts=['Burning Catastrophe', 'Girl Culprit Smirk']\n"
            "- 'tuxedo_pooh': texts=['Ordinary / Casual wording', 'Fancy / Sophisticated wording']\n"
            "- 'expanding_brain': texts=['Small Brain', 'Glowing Brain', 'Cosmic Brain', 'Omniverse']\n"
            "- 'clown_makeup': texts=['Normal thought', 'Rationalization', 'Silly step', 'Full clown']\n\n"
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
            enable_thinking=True,
            show_thinking=False,
            show_artifacts=False,
        )


async def setup(bot: commands.Bot) -> None:
    await bot.add_cog(MemeCog(bot))
