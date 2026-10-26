"""
cogs/dossier.py — /dossier @user command to compile playful classified intelligence reports.
"""
from __future__ import annotations

import datetime
from typing import Literal, Optional

import discord
from discord import app_commands
from discord.ext import commands

from bananabot.context import solo_window
from bananabot.generation import run_managed_request
from bananabot.log import get_logger
from bananabot.persona_manager import resolve_persona
from bananabot.tools import get_all_tools

log = get_logger(__name__)

BIA_HEADER = "📁 **TOP SECRET // BANANA INTELLIGENCE AGENCY (BIA) // DOSSIER**"


class DossierCog(commands.Cog):
    def __init__(self, bot: commands.Bot) -> None:
        self.bot = bot

    @app_commands.command(
        name="dossier",
        description="Compile a playful classified FBI/BIA intelligence dossier on a server member.",
    )
    @app_commands.describe(
        user="The server member to investigate",
        tone="Tone of the dossier report (default: classified)",
        private="Only you can see the dossier (default: false)",
    )
    async def dossier(
        self,
        interaction: discord.Interaction,
        user: discord.Member,
        tone: Optional[Literal["classified", "cyberpunk", "parody"]] = "classified",
        private: bool = False,
    ) -> None:
        await interaction.response.defer(thinking=True, ephemeral=private)

        channel = interaction.channel
        member_quotes: list[str] = []

        # Harvest recent messages authored by user in the current channel
        if channel and hasattr(channel, "history"):
            try:
                async for msg in channel.history(limit=100):
                    if msg.author.id == user.id and msg.content.strip():
                        # Clean quotes to keep them concise
                        cleaned = msg.clean_content.replace("\n", " ").strip()
                        if cleaned and len(cleaned) <= 150:
                            member_quotes.append(f'"{cleaned}"')
                        if len(member_quotes) >= 12:
                            break
            except Exception as exc:
                log.debug(f"Failed to scan channel history for dossier on {user}: {exc}")

        roles = [r.name for r in user.roles if r.name != "@everyone"]
        joined_days = (
            (discord.utils.utcnow() - user.joined_at).days
            if user.joined_at
            else "Unknown"
        )
        created_days = (discord.utils.utcnow() - user.created_at).days

        dossier_data = {
            "target_name": user.display_name,
            "target_username": user.name,
            "target_id": user.id,
            "roles": roles or ["Unassigned Operative"],
            "days_on_server": joined_days,
            "account_age_days": created_days,
            "quotes_found": member_quotes[:10],
            "tone": tone or "classified",
        }

        tone_instructions = {
            "classified": "Formal, paranoid Cold War FBI/BIA intelligence report with redacted snippets and serious bureaucratic jargon.",
            "cyberpunk": "High-tech noir netrunner dossier with cyberware ratings, ICE intrusion logs, and corporate espionage slang.",
            "parody": "Completely absurd, satirical, meme-heavy surveillance report taking tiny chat quirks to hyperbolic extremes.",
        }.get(tone or "classified", "Classified FBI/BIA intelligence report.")

        system_prompt = (
            f"{BIA_HEADER}\n\n"
            "You are the Chief Intelligence Analyst for the Banana Intelligence Agency (BIA). "
            "Your mission is to compile an in-depth, hilarious, and playful 'Target Intelligence Dossier' "
            "on the specified Discord member based on their public activity and server metadata.\n\n"
            f"TONE DIRECTIVE: {tone_instructions}\n\n"
            "REPORT FORMAT STRUCTURE:\n"
            "1. 👤 **SUBJECT PROFILE & CODENAME**: Assign a creative classified codename.\n"
            "2. 🏷️ **CLEARANCE & THREAT LEVEL**: Rating from 1.0 to 10.0 with an alarming or funny descriptor.\n"
            "3. 🕵️ **KNOWN AFFILIATIONS & ROLES**: Comment humorously on their assigned server roles.\n"
            "4. 💬 **OBSERVED CATCHPHRASES & SPEECH PATTERNS**: Reference their observed quotes or chatter style.\n"
            "5. 🧠 **PSYCHOLOGICAL & TACTICAL EVALUATION**: Playfully analyze their motives, habits, and chat quirks.\n"
            "6. 📋 **FIELD AGENT DIRECTIVE**: Actionable orders for other members encountering the subject in chat.\n\n"
            "Keep the response punchy, entertaining, and formatted with clean Discord markdown."
        )

        quotes_str = (
            "\n".join(f"- {q}" for q in member_quotes)
            if member_quotes
            else "- (Subject maintains strict radio silence / zero digital footprint in recent logs)"
        )

        user_content = (
            f"FILE REQUEST: Compile Dossier for Subject {user.display_name} (@{user.name})\n\n"
            f"TARGET METADATA:\n"
            f"- Server Nickname / Display: {user.display_name}\n"
            f"- Discord Handle: @{user.name} (ID: {user.id})\n"
            f"- Server Tenure: {joined_days} days\n"
            f"- Account Age: {created_days} days\n"
            f"- Server Roles: {', '.join(roles) if roles else 'None'}\n\n"
            f"INTERCEPTED TRANSMISSIONS (Recent quotes):\n"
            f"{quotes_str}\n\n"
            f"Compile the classified intelligence dossier now."
        )

        messages = solo_window(text=user_content, speaker=interaction.user.display_name)
        tools = get_all_tools()

        await run_managed_request(
            bot=self.bot,
            target=interaction,
            system_prompt=system_prompt,
            messages=messages,
            extra_info="",
            tools=tools,
            show_tools=None,
            enable_thinking=None,
            show_thinking=None,
            show_artifacts=None,
        )


async def setup(bot: commands.Bot) -> None:
    await bot.add_cog(DossierCog(bot))
