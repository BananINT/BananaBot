"""
main.py — BananaBot entry point.

Boots the Discord bot, loads all cogs, registers global slash commands,
and clears stale guild-level commands on startup.
"""
from __future__ import annotations

import asyncio
import sys

import discord
from discord.ext import commands

from bananabot.config import config
from bananabot.log import get_logger
from bananabot.lms_launcher import start_lms_if_needed, health_loop
import lmstudio as lms
from lmstudio import configure_default_client

log = get_logger(__name__)

COGS = [
    "bananabot.cogs.ftg",
    "bananabot.cogs.help",
    "bananabot.cogs.ask",
    "bananabot.cogs.tldr",
    "bananabot.cogs.translate",
    "bananabot.cogs.reactions",
    "bananabot.cogs.status",
    "bananabot.cogs.knowledge",
    "bananabot.cogs.admin",
]


class BananaBot(commands.Bot):
    def __init__(self) -> None:
        intents = discord.Intents.default()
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
        self.lms_client: lms.AsyncClient | None = None

    async def setup_hook(self) -> None:
        # Create global client for connection pooling
        if config.inference_engine == "openai":
            from openai import AsyncOpenAI
            self.openai_client = AsyncOpenAI(
                api_key=config.inference_api_key,
                base_url=config.inference_base_url,
            )
            self.lms_client = None
            log.info(f"Initialized global OpenAI client: {config.inference_base_url}")
        else:
            self.lms_client = lms.AsyncClient(api_host=config.inference_host)
            await self.lms_client.__aenter__()
            self.openai_client = None
            log.info(f"Initialized global LMS client: {config.inference_host}")

        # Initialize MCP Client
        from bananabot.mcp_client import init_mcp
        await init_mcp()

        for cog in COGS:
            await self.load_extension(cog)
            log.info(f"Loaded cog: {cog.split('.')[-1]}")

    async def on_ready(self) -> None:
        from bananabot.model_state import get_active_model
        log.info(f"BananaBot online as {self.user}")
        log.info(f"  🤖 Model : {get_active_model() or '(none loaded — admin: /admin load)'}")
        if config.inference_engine == "openai":
            log.info(f"  Provider : OpenAI API ({config.inference_base_url})")
        else:
            log.info(f"  LM Studio: {config.inference_host}")

        # Start health check and capabilities refresh loops in background
        self.loop.create_task(health_loop(self))
        from bananabot.lms import refresh_model_capabilities
        self.loop.create_task(refresh_model_capabilities())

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
        from bananabot.lms import active_ops
        log.info("Shutting down... Cancelling active streams.")
        for channel_id, op in list(active_ops.items()):
            if op.stream:
                try:
                    await op.stream.cancel()
                except Exception:
                    pass
        
        if getattr(self, "openai_client", None):
            await self.openai_client.close()
            log.info("Closed global OpenAI client.")
        if self.lms_client:
            await self.lms_client.__aexit__(None, None, None)
            log.info("Closed global LMS client.")

        # Shutdown MCP Client
        from bananabot.mcp_client import mcp_manager
        await mcp_manager.shutdown()

        await super().close()


def main() -> None:
    if config.inference_engine == "lms":
        # Auto-start LM Studio if not running
        configure_default_client(config.inference_host)
        try:
            asyncio.run(start_lms_if_needed())
        except Exception as exc:
            log.error(f"Failed to verify/start LM Studio: {exc}")
            sys.exit(1)

    bot = BananaBot()
    try:
        bot.run(config.discord_token, log_handler=None)
    except discord.LoginFailure:
        log.error("Invalid DISCORD_TOKEN. Check your .env file.")
        sys.exit(1)
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
