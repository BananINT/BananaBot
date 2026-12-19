"""
running.py — which platforms this bot process is running, for display.

The web admin's Social page draws one section per platform from this list.
Today there is one platform, Discord; a second one adds an entry to
`running_platforms` and nothing else. Only attributes are read: no network
calls, so the page renders the same whether or not a platform is reachable.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from bananabot.platform.adapter import Limits


@dataclass(frozen=True)
class PlatformStatus:
    name: str  # stable key, e.g. "discord"
    label: str  # display name
    connected: bool
    status: str  # one line: "Connected as X" / "Not connected"
    limits: Limits
    capabilities: frozenset[str]


def discord_ready(client: Any) -> bool:
    """A logged-in, ready client. Only reads attributes: no network calls."""
    if client is None or getattr(client, "user", None) is None:
        return False
    is_ready = getattr(client, "is_ready", None)
    try:
        return bool(is_ready()) if callable(is_ready) else True
    except Exception:
        return False


def _discord_status(client: Any) -> PlatformStatus:
    from bananabot.platform.capabilities import capabilities_of
    from bananabot.platform.discord.adapter import DiscordAdapter, discord_adapter_for

    adapter: Any = None
    status = "Not connected"
    if discord_ready(client):
        try:
            adapter = discord_adapter_for(client)
            status = f"Connected as {adapter.self_user.name}"
        except Exception:
            adapter, status = None, "Not connected"
    capabilities: frozenset[str] = frozenset()
    try:
        # A client-less adapter only answers isinstance checks on its methods.
        capabilities = capabilities_of(adapter or DiscordAdapter(None))  # type: ignore[arg-type]
    except Exception:
        pass
    return PlatformStatus(
        name="discord", label="Discord", connected=adapter is not None, status=status,
        limits=(adapter or DiscordAdapter).limits,  # class attribute: no client needed
        capabilities=capabilities,
    )


def running_platforms(bot: Any) -> list[PlatformStatus]:
    """Every platform this process runs, connected or not."""
    return [_discord_status(getattr(bot, "client", None))]
