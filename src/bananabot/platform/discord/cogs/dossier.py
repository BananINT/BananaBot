"""
platform/discord/cogs/dossier.py — /dossier @user command to compile playful classified intelligence reports.
"""
from __future__ import annotations


import discord
from discord import app_commands
from discord.ext import commands

from bananabot.pipeline.context import solo_window
from bananabot.pipeline.generation import run_managed_request
from bananabot.log import get_logger
from bananabot.platform.discord.reply import DiscordReplySink
from bananabot.tools import get_all_tools
from bananabot.platform.discord.adapter import discord_adapter_for

log = get_logger(__name__)

BIA_HEADER = "📁 **TOP SECRET // BANANA INTELLIGENCE AGENCY (BIA) // DOSSIER**"


def _score_message_for_framing(content: str) -> float:
    """
    Score a message for comedic framing potential.
    Higher scores indicate messages that sound incriminating, suspicious, or degenerate
    when quoted out of context.
    """
    if not content:
        return -100.0

    text = content.strip()
    # Filter links and bot command prefixes
    if any(p in text.lower() for p in ("http://", "https://", "www.")):
        return -100.0
    if text.startswith(("!", "/", "$", "?", ".", ";", "-")):
        return -100.0

    char_len = len(text)
    if char_len < 6 or char_len > 180:
        return -50.0

    score = 10.0
    if 15 <= char_len <= 110:
        score += 15.0

    lowered = text.lower()
    boring = {
        "ok", "k", "yes", "no", "ouais", "non", "yep", "nope", "gg",
        "lol", "mdr", "xd", "lmao", "thanks", "merci", "cool", "nice", "ah", "oh",
    }
    if lowered in boring:
        return -100.0

    spicy_keywords = (
        "stole", "steal", "secret", "deleted", "accidentally", "banned", "ban", "broke",
        "caught", "confess", "guilty", "illegal", "police", "jail", "prison", "drugs",
        "fraud", "scam", "cult", "lawsuit", "kill", "murder", "dead", "blood", "poison",
        "hacked", "fire", "screaming", "crying", "oops", "trust me", "no one knows", "evidence",
        "banana", "feet", "mom", "dad", "simp", "kiss", "horny", "addicted", "obsessed",
        "naked", "toilet", "smell", "lick", "fart", "hate", "despise", "help", "destroy",
        "volé", "vole", "supprimé", "supprime", "accident", "banni", "drogue", "arnaque",
        "illégal", "oups", "aide", "banane", "honte", "avoue", "coupable", "mort", "tuer",
        "pleure", "feu", "détruire",
    )
    for kw in spicy_keywords:
        if kw in lowered:
            score += 25.0

    words = text.split()
    caps_words = [w for w in words if len(w) > 1 and w.isupper()]
    if caps_words:
        score += min(len(caps_words) * 5.0, 15.0)

    if "!" in text:
        score += 5.0
    if "?" in text:
        score += 4.0
    if "..." in text or "…" in text:
        score += 5.0

    return score


class DossierCog(commands.Cog):
    def __init__(self, bot: commands.Bot) -> None:
        self.bot = bot

    @app_commands.command(
        name="dossier",
        description="Compile a classified BIA intelligence dossier that playfully frames a server member.",
    )
    @app_commands.guild_only()
    @app_commands.allowed_installs(guilds=True, users=False)
    @app_commands.describe(
        user="The server member to investigate",
        private="Only you can see the dossier (default: false)",
    )
    async def dossier(
        self,
        interaction: discord.Interaction,
        user: discord.Member,
        private: bool = False,
    ) -> None:
        await interaction.response.defer(thinking=True, ephemeral=private)

        channel = interaction.channel

        # Collect member roles and tenure
        roles = [r.name for r in getattr(user, "roles", []) if r.name != "@everyone"]
        joined_days = (
            (discord.utils.utcnow() - user.joined_at).days
            if getattr(user, "joined_at", None)
            else "Unknown"
        )
        created_days = (
            (discord.utils.utcnow() - user.created_at).days
            if getattr(user, "created_at", None)
            else "Unknown"
        )

        # Tactical Clearance Level
        perms = getattr(user, "guild_permissions", None)
        if perms and getattr(perms, "administrator", False):
            clearance = "LEVEL 5 (Supreme Administrator - Extreme Surveillance Required)"
        elif perms and any(
            getattr(perms, attr, False)
            for attr in ("manage_guild", "manage_messages", "moderate_members")
        ):
            clearance = "LEVEL 3 (Server Enforcer / Elevated Clearance)"
        else:
            clearance = "LEVEL 1 (Civilian Subject / Standard Clearance)"

        # Live Surveillance: Status, Devices, Activities, Voice
        status_val = str(getattr(user, "status", "unknown")).upper()
        desktop = str(getattr(user, "desktop_status", "offline"))
        mobile = str(getattr(user, "mobile_status", "offline"))
        web = str(getattr(user, "web_status", "offline"))
        active_devices = [
            dev for dev, s in [("Desktop", desktop), ("Mobile", mobile), ("Web", web)]
            if s != "offline"
        ]
        device_str = ", ".join(active_devices) if active_devices else "None / Shadow Mode"

        activities_desc: list[str] = []
        for act in getattr(user, "activities", []):
            if isinstance(act, discord.Spotify):
                activities_desc.append(f"Listening to Spotify: '{act.title}' by {act.artist}")
            elif isinstance(act, discord.Game):
                activities_desc.append(f"Playing Game: {act.name}")
            elif isinstance(act, discord.Streaming):
                activities_desc.append(f"Streaming: {act.name} ({act.game or 'Live'})")
            elif isinstance(act, discord.CustomActivity) and act.name:
                activities_desc.append(f'Custom Status: "{act.name}"')
            elif getattr(act, "name", None):
                activities_desc.append(f"Activity: {act.name}")
        activities_str = "; ".join(activities_desc) if activities_desc else "No public activity broadcast"

        voice_desc = "Not connected to voice"
        voice_state = getattr(user, "voice", None)
        if voice_state and getattr(voice_state, "channel", None):
            v_chan = voice_state.channel.name
            flags = []
            if getattr(voice_state, "self_mute", False) or getattr(voice_state, "mute", False):
                flags.append("Muted")
            if getattr(voice_state, "self_deaf", False) or getattr(voice_state, "deaf", False):
                flags.append("Deafened")
            if getattr(voice_state, "self_stream", False):
                flags.append("Screen-sharing")
            if getattr(voice_state, "self_video", False):
                flags.append("Camera ON")
            flag_str = f" [{', '.join(flags)}]" if flags else ""
            voice_desc = f"Connected to #{v_chan}{flag_str}"

        # Multi-channel scanning: current channel + up to 6 other accessible text channels
        channels_to_scan = []
        if channel and hasattr(channel, "history"):
            channels_to_scan.append(channel)

        guild = getattr(interaction, "guild", None)
        if guild and hasattr(guild, "text_channels"):
            me = getattr(guild, "me", None)
            for ch in guild.text_channels:
                if ch == channel:
                    continue
                if me and hasattr(ch, "permissions_for"):
                    perms_ch = ch.permissions_for(me)
                    if not (perms_ch.read_messages and perms_ch.read_message_history):
                        continue
                if hasattr(ch, "history"):
                    channels_to_scan.append(ch)
                if len(channels_to_scan) >= 7:
                    break

        scored_quotes: list[tuple[float, str, str]] = []  # (score, text, channel_name)
        channel_activity: dict[str, int] = {}
        co_conspirators: dict[str, int] = {}

        for ch in channels_to_scan:
            ch_name = getattr(ch, "name", "unknown")
            try:
                async for msg in ch.history(limit=60):
                    if msg.author.id == user.id and msg.content.strip():
                        channel_activity[ch_name] = channel_activity.get(ch_name, 0) + 1
                        for m in getattr(msg, "mentions", []):
                            if getattr(m, "id", None) != user.id and not getattr(m, "bot", False):
                                name_label = getattr(m, "display_name", str(m))
                                co_conspirators[name_label] = co_conspirators.get(name_label, 0) + 1

                        cleaned = msg.clean_content.replace("\n", " ").strip()
                        if cleaned:
                            s = _score_message_for_framing(cleaned)
                            scored_quotes.append((s, cleaned, ch_name))
            except Exception as exc:
                log.debug(f"Failed to scan #{ch_name} for dossier on {user}: {exc}")

        # Sort quotes by framing score descending
        scored_quotes.sort(key=lambda x: x[0], reverse=True)
        selected_quotes: list[str] = []
        seen = set()
        for _, text, ch_name in scored_quotes:
            if text not in seen:
                seen.add(text)
                selected_quotes.append(f'"{text}" (intercepted in #{ch_name})')
                if len(selected_quotes) >= 6:
                    break

        # Top frequented channels and suspected co-conspirators
        top_channels = sorted(channel_activity.items(), key=lambda x: x[1], reverse=True)[:3]
        frequented_str = (
            ", ".join(f"#{name} ({cnt} msgs)" for name, cnt in top_channels)
            if top_channels
            else "Undisclosed locations"
        )
        top_accomplices = sorted(co_conspirators.items(), key=lambda x: x[1], reverse=True)[:3]
        accomplices_str = (
            ", ".join(f"@{name} ({cnt} interactions)" for name, cnt in top_accomplices)
            if top_accomplices
            else "Operates solo or scrubs contacts"
        )

        # Optional RAG Knowledge Base search
        rag_intel: list[str] = []
        try:
            from bananabot.knowledge.rag import search_knowledge
            query_str = f"{user.display_name} {user.name}"
            matches = await search_knowledge(query=query_str, k=3)
            for match in matches:
                if match.content.strip():
                    rag_intel.append(match.content.strip().replace("\n", " ")[:150])
        except Exception as exc:
            log.debug(f"Knowledge search for dossier skipped/failed: {exc}")

        rag_intel_str = "\n".join(f"- {note}" for note in rag_intel) if rag_intel else "No prior agency records found."

        system_prompt = (
            f"{BIA_HEADER}\n\n"
            "You are the Chief Intelligence Analyst for the Banana Intelligence Agency (BIA). "
            "Your objective is to produce a thorough, hilarious, and devastatingly paranoid intelligence dossier "
            "of approximately 200 to 280 words that systematically frames the target server member for an absurd, "
            "fabricated server crime or conspiracy using their real intercepted chat quotes taken completely out of context.\n\n"
            "REPORT FORMAT STRUCTURE:\n"
            "1. 📁 **BIA CLASSIFIED DOSSIER // OPERATION: [ABSURD CODENAME]**\n"
            "2. 👤 **Target Profile & Live Surveillance**: Include handle, clearance rating, tenure, active device/status, and current voice/activity.\n"
            "3. 🕵️ **The Accusation (The Frame-Job)**: A serious-sounding, paranoid breakdown alleging what illicit operation or questionable scheme the target is secretly running on the server.\n"
            "4. 🚨 **Incriminating Exhibits (Intercepted Transmissions)**: Present 2 to 4 of the intercepted quotes, attaching a paranoid BIA forensic analyst note to each quote explaining how it supposedly proves their guilt or complicity.\n"
            "5. 🧠 **Psychological Quirks & Accomplices**: Highlight their bizarre chat habits, known haunts, and suspected co-conspirators.\n"
            "6. ⚠️ **Field Agent Directive**: One punchy, tactical rule of engagement for server members encountering the subject in chat.\n\n"
            "Keep the entire output around 200-280 words. Format with clean Discord markdown and emojis."
        )

        quotes_block = (
            "\n".join(f"- {q}" for q in selected_quotes)
            if selected_quotes
            else "- (Subject maintains strict radio silence / zero digital footprint in recent logs)"
        )

        user_content = (
            f"BIA DOSSIER REQUEST: Target Subject {user.display_name} (@{user.name})\n\n"
            f"TARGET INTELLIGENCE DOSSIER INPUTS:\n"
            f"- Discord Handle: @{user.name} (Display: {user.display_name}, ID: {user.id})\n"
            f"- Tactical Clearance: {clearance}\n"
            f"- Server Tenure: {joined_days} days (Account Age: {created_days} days)\n"
            f"- Roles Assigned: {', '.join(roles) if roles else 'Unassigned Operative'}\n"
            f"- Live Surveillance Status: {status_val} on {device_str}\n"
            f"- Current Activity: {activities_str}\n"
            f"- Voice Intercept: {voice_desc}\n"
            f"- Known Server Haunts: {frequented_str}\n"
            f"- Suspected Accomplices / Co-Conspirators: {accomplices_str}\n\n"
            f"PRIOR AGENCY INTEL (RAG ARCHIVES):\n"
            f"{rag_intel_str}\n\n"
            f"INTERCEPTED TRANSMISSIONS (Real quotes to be framed out of context):\n"
            f"{quotes_block}\n\n"
            "Synthesize this intelligence into the classified framing dossier now (~200-280 words)."
        )

        messages = solo_window(text=user_content, speaker=interaction.user.display_name)
        tools = get_all_tools(adapter=discord_adapter_for(self.bot))

        await run_managed_request(
            sink=DiscordReplySink.from_target(self.bot, interaction),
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
