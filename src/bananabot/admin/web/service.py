"""Runs the web admin page for the life of the process.

The page itself is the other modules here. This owns its lifetime, for
`bootstrap.run` (no chat platform involved): start the server if enabled, and
follow the enable switch, which the admin CLI (another process) changes in
config.json, by a short poll.
"""
from __future__ import annotations

import asyncio

from bananabot.access import account
from bananabot.admin import web_settings
from bananabot.admin.web.server import WebAdminServer
from bananabot.interfaces.admin import AdminProcess
from bananabot.log import get_logger

log = get_logger(__name__)

# How often to notice that another process (the admin CLI) rewrote config.json.
CONFIG_POLL_SECONDS = 5


class WebAdminService:
    def __init__(self, host: AdminProcess | None = None) -> None:
        self.server = WebAdminServer(host)
        self._watcher: asyncio.Task | None = None
        self._signature: tuple = ()

    async def poll(self) -> None:
        """Reconcile when config.json changed since the last look."""
        signature = web_settings.config_signature()
        if signature == self._signature:
            return
        self._signature = signature
        try:
            await self.server.reconcile()
        except Exception as exc:  # a failed reconcile must not stop the poll
            log.warning(f"Web admin reconcile failed: {exc}")

    async def _watch(self) -> None:
        while True:
            await asyncio.sleep(CONFIG_POLL_SECONDS)
            await self.poll()

    async def start(self) -> None:
        self._signature = web_settings.config_signature()
        self._watcher = asyncio.get_running_loop().create_task(self._watch())
        await self.server.reconcile()
        if self.server.running and not account.exists():
            log.info("No admin account yet: `python -m bananabot.admin` prints the setup code for creating it on the web admin page.")

    async def stop(self) -> None:
        if self._watcher is not None:
            self._watcher.cancel()
            await asyncio.gather(self._watcher, return_exceptions=True)
            self._watcher = None
        await self.server.stop()
