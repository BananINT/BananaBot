"""host.py — what the web admin needs from the running process, platform-neutral.

The pages read the process through this object instead of reaching into a chat
platform's client: the inference client, the platforms in the registry, the
uptime, and the optional per-platform extras (gateway latency, voice calls).
A platform exposes those extras as optional attributes of its adapter
(`latency`, `voice_sessions()`, `leave_all_voice()`); one that has none simply
shows nothing for them.
"""
from __future__ import annotations

import asyncio
import os
import signal
import time
from typing import Any

RESTART_DELAY_SECONDS = 0.5


class AdminHost:
    def __init__(self, start_time: float | None = None) -> None:
        self.start_time = time.time() if start_time is None else start_time

    def llm_client(self) -> Any:
        from bananabot.engines.llm_client import llm_client

        return llm_client()

    def platforms(self) -> list:
        """Every platform this process runs, connected or not."""
        from bananabot.platform.running import running_platforms

        return running_platforms()

    def latency(self) -> float | None:
        """Gateway latency in seconds of the first platform that reports one."""
        from bananabot.platform import registry

        for adapter in registry.adapters():
            value = getattr(adapter, "latency", None)
            if isinstance(value, (int, float)):
                return value
        return None

    def voice_sessions(self) -> list:
        """Voice calls of every platform with `VoiceChannels` that lists them."""
        from bananabot.platform import registry
        from bananabot.interfaces.capabilities import VoiceChannels

        out: list = []
        for adapter in registry.adapters():
            lister = getattr(adapter, "voice_sessions", None)
            if isinstance(adapter, VoiceChannels) and callable(lister):
                out.extend(lister())
        return out

    def can_restart(self) -> bool:
        """Whether something starts the bot again when it stops: Docker does
        (`restart: unless-stopped`), a developer's shell does not."""
        from bananabot.settings.config import _is_container

        return _is_container()

    def restart(self) -> None:
        """Stop the way `docker stop` asks for (bootstrap.run shuts down
        cleanly), a moment from now so that the answer still goes out."""
        asyncio.get_running_loop().call_later(RESTART_DELAY_SECONDS, os.kill, os.getpid(), signal.SIGTERM)

    async def leave_all_voice(self) -> int:
        """Leave every voice call; returns how many were left."""
        from bananabot.platform import registry
        from bananabot.interfaces.capabilities import VoiceChannels

        left = 0
        for adapter in registry.adapters():
            leave = getattr(adapter, "leave_all_voice", None)
            if isinstance(adapter, VoiceChannels) and callable(leave):
                left += await leave()
        return left
