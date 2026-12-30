"""
The Discord bot: its cogs, slash-command syncing and the adapter around it.
"""
from __future__ import annotations

from typing import Any

import discord
from discord.ext import commands

from bananabot.settings import runtime_settings  # noqa: F401 — overlays persisted overrides onto `config`
from bananabot.models import model_targets  # noqa: F401 — applies persisted provider/model bindings onto `config`
from bananabot.log import get_logger
from bananabot.engines import engine

log = get_logger(__name__)

COGS = [
    "bananabot.platform.discord.cogs.ftg",
    "bananabot.platform.discord.cogs.help",
    "bananabot.platform.discord.cogs.ask",
    "bananabot.platform.discord.cogs.tldr",
    "bananabot.platform.discord.cogs.translate",
    "bananabot.platform.discord.cogs.reactions",
    "bananabot.platform.discord.cogs.knowledge",
    "bananabot.platform.discord.cogs.reminders",
    "bananabot.platform.discord.cogs.banter",
    "bananabot.platform.discord.cogs.admin",
    "bananabot.platform.discord.cogs.workspace",
    "bananabot.platform.discord.cogs.meme",
    "bananabot.platform.discord.cogs.speech",
    "bananabot.platform.discord.cogs.voice",
    "bananabot.platform.discord.cogs.dossier",
    "bananabot.platform.discord.cogs.record",
    "bananabot.platform.discord.cogs.details",
]


class BananaBot(commands.Bot):
    def __init__(self) -> None:
        intents = discord.Intents.default()
        intents.members = True
        intents.message_content = True
        intents.guild_messages = True
        intents.dm_messages = True
        intents.guild_reactions = True
        intents.dm_reactions = True

        super().__init__(
            command_prefix="!",  # Required even for slash-only bots
            intents=intents,
            # Never @everyone, whatever the model or someone it relays writes.
            allowed_mentions=discord.AllowedMentions(everyone=False, users=True, replied_user=True),
        )
        self._synced = False
        import time
        self.start_time = time.time()

    @property
    def client(self) -> Any:
        """The process-wide inference client (`llm_client()`), started and
        replaced by bootstrap / the engine switch; never set on the bot."""
        from bananabot.engines.llm_client import llm_client

        return llm_client()

    async def process_commands(self, message: discord.Message) -> None:
        """There are no prefix commands: `!name` is read by core.py. Without
        this, discord.py logs "command not found" for every one and answers
        `!help` with its own help page."""

    async def setup_hook(self) -> None:
        for cog in COGS:
            await self.load_extension(cog)
            log.info(f"Loaded cog: {cog.split('.')[-1]}")

    async def on_ready(self) -> None:
        log.info(f"BananaBot online as {self.user}")
        log.info(f"  🤖 Model : {model_targets.targets['chat'].active or 'automatic'}")
        log.info(f"  Engine  : {engine.describe()}")

        if not self._synced:
            # Register global commands (includes User Install / DM contexts)
            log.info("Syncing global app commands…")
            synced = await self.tree.sync()
            log.info(f"Synced {len(synced)} global command(s).")
            self._synced = True

        await self.change_presence(
            activity=discord.Activity(type=discord.ActivityType.listening, name="/help")
        )

    async def on_guild_join(self, guild: discord.Guild) -> None:
        log.info(f"Joined guild: {guild.name}")
        # Sync commands immediately to this guild so they're available right away
        try:
            await self.tree.sync(guild=guild)
        except Exception as exc:
            log.warning(f"Could not sync to {guild.name}: {exc}")


def create_discord_adapter():
    """The Discord platform adapter around a fresh `BananaBot` (bootstrap's
    factory for "discord"). Starting it runs the bot on bootstrap's loop."""
    from bananabot.platform.discord.adapter import discord_adapter_for

    return discord_adapter_for(BananaBot())
