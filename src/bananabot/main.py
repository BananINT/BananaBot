"""
main.py — BananaBot entry point.

Boots the Discord bot, loads all cogs, registers global slash commands,
and clears stale guild-level commands on startup.
"""
from __future__ import annotations

from typing import Any

import discord
from discord.ext import commands

from bananabot import runtime_settings  # noqa: F401 — overlays persisted overrides onto `config`
from bananabot import model_targets  # noqa: F401 — applies persisted provider/model bindings onto `config`
from bananabot.log import get_logger
from bananabot.engines import engine

log = get_logger(__name__)

COGS = [
    "bananabot.cogs.ftg",
    "bananabot.cogs.help",
    "bananabot.cogs.ask",
    "bananabot.cogs.tldr",
    "bananabot.cogs.translate",
    "bananabot.cogs.reactions",
    "bananabot.cogs.knowledge",
    "bananabot.cogs.reminders",
    "bananabot.cogs.banter",
    "bananabot.cogs.admin",
    "bananabot.cogs.workspace",
    "bananabot.cogs.meme",
    "bananabot.cogs.speech",
    "bananabot.cogs.voice",
    "bananabot.cogs.dossier",
    "bananabot.cogs.record",
    "bananabot.cogs.web_admin",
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
            allowed_mentions=discord.AllowedMentions(users=True, replied_user=True),
        )
        self._synced = False
        import time
        self.start_time = time.time()
        self.client: Any = None

    async def setup_hook(self) -> None:
        # The inference client and MCP are the process's, started by
        # `bootstrap.run` before any platform; the bot only keeps a handle.
        from bananabot.llm_client import llm_client
        self.client = llm_client()

        for cog in COGS:
            await self.load_extension(cog)
            log.info(f"Loaded cog: {cog.split('.')[-1]}")

    async def on_ready(self) -> None:
        from bananabot.engines import engine
        log.info(f"BananaBot online as {self.user}")
        log.info(f"  🤖 Model : {model_targets.targets['chat'].active or '(none loaded — admin: /admin load)'}")
        log.info(f"  Engine  : {engine.describe()}")

        # Start capabilities refresh loop in background
        self.loop.create_task(engine.refresh_model_capabilities(self.client))
        from bananabot.model_cache import model_cache
        self.loop.create_task(model_cache.prewarm(self.client))

        if not self._synced:
            # Clear stale guild-level commands
            log.info("Clearing legacy guild commands…")
            for guild in self.guilds:
                try:
                    await self.http.bulk_upsert_guild_commands(self.application_id, guild.id, [])
                except Exception:
                    pass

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


def run_discord() -> None:
    """Run the Discord platform alone until it stops (blocks)."""
    from bananabot.bootstrap import run_adapters

    run_adapters(("discord",))


def main() -> None:
    from bananabot.bootstrap import main as bootstrap_main

    bootstrap_main()


if __name__ == "__main__":
    main()
