"""
main.py — BananaBot entry point.

Boots the Discord bot, loads all cogs, registers global slash commands,
and clears stale guild-level commands on startup.
"""
from __future__ import annotations

import sys
from typing import Any

import discord
from discord.ext import commands

from bananabot.config import config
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
        # Create the single long-lived client for the active inference engine
        # (connection pooling). Which engine this is stays entirely inside
        # `engine` — this file never branches on it.
        self.client = await engine.create_client()
        from bananabot.platform import registry
        from bananabot.platform.discord.adapter import discord_adapter_for
        registry.register(discord_adapter_for(self))
        from bananabot.llm_client import set_llm_client
        set_llm_client(self.client)
        log.info(f"Initialized inference client: {engine.describe()}")

        # Initialize MCP Client
        from bananabot.mcp_client import init_mcp
        await init_mcp()

        for cog in COGS:
            await self.load_extension(cog)
            log.info(f"Loaded cog: {cog.split('.')[-1]}")

        # The reminder clock: platform-neutral, it delivers to whichever
        # registered platforms are connected (Discord only once it is ready).
        from bananabot.reminder_scheduler import scheduler
        scheduler.start()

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

    async def close(self) -> None:
        from bananabot.generation import active_ops
        log.info("Shutting down... Cancelling active streams.")
        from bananabot.platform import registry
        registry.unregister("discord")
        from bananabot.reminder_scheduler import scheduler
        await scheduler.stop()
        for channel_id, op in list(active_ops.items()):
            if op.stream:
                try:
                    await op.stream.cancel()
                except Exception:
                    pass
        
        if self.client is not None:
            await engine.close_client(self.client)
            log.info("Closed inference client.")
            from bananabot.llm_client import set_llm_client
            set_llm_client(None)

        # The attachment downloader's shared session, closed here rather than
        # left to garbage collection so aiohttp doesn't warn about an
        # unclosed connector on every shutdown.
        from bananabot.attachments import close_session
        await close_session()

        # Shutdown MCP Client
        from bananabot.mcp_client import mcp_manager
        await mcp_manager.shutdown()

        await super().close()


def run_discord() -> None:
    """Run the Discord client until it stops (blocks)."""
    bot = BananaBot()
    try:
        bot.run(config.discord_token, log_handler=None)
    except discord.LoginFailure:
        log.error("Invalid DISCORD_TOKEN. Check your .env file.")
        sys.exit(1)
    except KeyboardInterrupt:
        pass


def main() -> None:
    from bananabot.bootstrap import main as bootstrap_main

    bootstrap_main()


if __name__ == "__main__":
    main()
