"""
cogs/web_admin.py — runs the web admin page alongside the bot.

The page itself is admin/web.py. This cog only owns its lifetime: it starts
the server when the bot loads (if enabled) and follows the enable switch and
port as the admin changes them, so no restart is needed.
"""
from __future__ import annotations

import asyncio

from discord.ext import commands, tasks

from bananabot.admin import web_settings
from bananabot.admin.web import WebAdminServer
from bananabot.log import get_logger

log = get_logger(__name__)

# How often to notice that another process (the admin CLI) rewrote config.json.
CONFIG_POLL_SECONDS = 5


class WebAdminCog(commands.Cog):
    def __init__(self, bot: commands.Bot) -> None:
        self.bot = bot
        self.server = WebAdminServer(bot)
        self._tasks: set[asyncio.Task] = set()
        self._signature: tuple = ()

    def _on_change(self) -> None:
        # Listeners are sync; the restart is async, so hand it to the loop.
        task = asyncio.get_running_loop().create_task(self.server.reconcile())
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)

    @tasks.loop(seconds=CONFIG_POLL_SECONDS)
    async def _watch_config(self) -> None:
        signature = web_settings.config_signature()
        if signature == self._signature:
            return
        self._signature = signature
        try:
            await self.server.reconcile()
        except Exception as exc:  # a failed reconcile must not stop the poll
            log.warning(f"Web admin reconcile failed: {exc}")

    async def cog_load(self) -> None:
        web_settings.add_listener(self._on_change)
        self._signature = web_settings.config_signature()
        self._watch_config.start()
        await self.server.reconcile()

    async def cog_unload(self) -> None:
        self._watch_config.cancel()
        web_settings.remove_listener(self._on_change)
        await self.server.stop()


async def setup(bot: commands.Bot) -> None:
    await bot.add_cog(WebAdminCog(bot))
