"""service.py — runs the web admin page for the life of the process.

The page itself is the other modules here. This owns its lifetime, for
`bootstrap.run` (no chat platform involved): start the server if enabled, and
follow the enable switch and port as they are changed — in the page, or by
another process (the admin CLI) rewriting config.json, noticed by a short
poll — so no restart is needed.
"""
from __future__ import annotations

import asyncio
from typing import Any

from bananabot.admin import web_settings
from bananabot.admin.web.server import WebAdminServer
from bananabot.log import get_logger

log = get_logger(__name__)

# How often to notice that another process (the admin CLI) rewrote config.json.
CONFIG_POLL_SECONDS = 5


class WebAdminService:
    def __init__(self, host: Any = None) -> None:
        self.server = WebAdminServer(host)
        self._tasks: set[asyncio.Task] = set()
        self._watcher: asyncio.Task | None = None
        self._signature: tuple = ()

    def _on_change(self) -> None:
        # Listeners are sync; the restart is async, so hand it to the loop.
        task = asyncio.get_running_loop().create_task(self.server.reconcile())
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)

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
        web_settings.add_listener(self._on_change)
        self._signature = web_settings.config_signature()
        self._watcher = asyncio.get_running_loop().create_task(self._watch())
        await self.server.reconcile()

    async def stop(self) -> None:
        web_settings.remove_listener(self._on_change)
        pending = [t for t in (self._watcher, *self._tasks) if t is not None]
        for task in pending:
            task.cancel()
        await asyncio.gather(*pending, return_exceptions=True)
        self._watcher = None
        await self.server.stop()
