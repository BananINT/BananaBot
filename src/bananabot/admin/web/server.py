"""server.py — the listening socket, kept in line with the persisted settings."""
from __future__ import annotations

import asyncio
from typing import Any

from aiohttp import web

from bananabot.admin import web_settings
from bananabot.admin.web.app import create_app
from bananabot.admin.web.auth import SessionStore
from bananabot.log import get_logger

log = get_logger(__name__)


class WebAdminServer:
    """Owns the listening socket and keeps it matching the persisted settings."""

    def __init__(self, host: Any = None) -> None:
        self.host = host
        self._runner: web.AppRunner | None = None
        self._bound: tuple[str, int] | None = None
        self._sessions = SessionStore()
        self._lock = asyncio.Lock()

    @property
    def running(self) -> bool:
        return self._runner is not None

    async def reconcile(self) -> None:
        """Start, stop or move the server to match enable flag and port.

        Sessions are cleared whenever the token changes (the fingerprint check
        in SessionStore) and on every stop, so a disabled page keeps nothing.
        """
        async with self._lock:
            wanted = (web_settings.bind_host(), web_settings.port()) if web_settings.is_enabled() else None
            if self._bound == wanted and (wanted is None) == (self._runner is None):
                return
            await self._stop_locked()
            if wanted is None:
                return
            host, port = wanted
            runner = web.AppRunner(create_app(self.host, sessions=self._sessions), access_log=None)
            try:
                await runner.setup()
                await web.TCPSite(runner, host, port).start()
            except OSError as exc:
                log.error(f"Web admin could not listen on {host}:{port}: {exc}")
                await runner.cleanup()
                return
            self._runner, self._bound = runner, wanted
            log.info(f"Web admin listening on {host}:{port}.")
            if warning := web_settings.port_warning():
                log.warning(warning)

    async def stop(self) -> None:
        async with self._lock:
            await self._stop_locked()

    async def _stop_locked(self) -> None:
        if self._runner is not None:
            await self._runner.cleanup()
            log.info("Web admin stopped.")
        self._runner, self._bound = None, None
        self._sessions.clear()
