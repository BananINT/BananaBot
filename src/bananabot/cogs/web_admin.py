"""
cogs/web_admin.py — runs the web admin page alongside the bot.

The page itself is admin/web.py. This cog only owns its lifetime: it starts
the server when the bot loads (if enabled) and follows the enable switch and
port as the admin changes them, so no restart is needed.
"""
from __future__ import annotations

import asyncio

from discord.ext import commands

from bananabot.admin import web_settings
from bananabot.admin.web import WebAdminServer
from bananabot.log import get_logger

log = get_logger(__name__)


class WebAdminCog(commands.Cog):
    def __init__(self, bot: commands.Bot) -> None:
        self.bot = bot
        self.server = WebAdminServer(bot)
        self._tasks: set[asyncio.Task] = set()

    def _on_change(self) -> None:
        # Listeners are sync; the restart is async, so hand it to the loop.
        task = asyncio.get_running_loop().create_task(self.server.reconcile())
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)

    async def cog_load(self) -> None:
        web_settings.add_listener(self._on_change)
        await self.server.reconcile()

    async def cog_unload(self) -> None:
        web_settings.remove_listener(self._on_change)
        await self.server.stop()


async def setup(bot: commands.Bot) -> None:
    await bot.add_cog(WebAdminCog(bot))
