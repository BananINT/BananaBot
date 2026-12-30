"""
running.py — which platforms this bot process is running, for display.

The web admin draws a card per platform from this. Nothing here knows any one
platform: a new one describes itself in its spec (catalog.PlatformSpec). Only
attributes are read, no network calls, so the page renders the same whether or
not a platform is reachable.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any

from bananabot.interfaces.adapter import Limits


@dataclass(frozen=True)
class PlatformStatus:
    name: str  # stable key, e.g. "discord"
    label: str  # display name
    connected: bool
    status: str  # one line: "Connected as X" / "Not connected"
    limits: Limits
    capabilities: frozenset[str]


def _adapter_status(adapter: Any) -> PlatformStatus:
    from bananabot.platform import catalog, registry
    from bananabot.platform.capabilities import capabilities_of

    connected = registry.is_connected(adapter)
    status = "Not connected"
    if connected:
        try:
            status = f"Connected as {adapter.self_user.name}"
        except Exception:
            status = "Connected"
    try:
        capabilities = capabilities_of(adapter)
    except Exception:
        capabilities = frozenset()
    name = adapter.name
    spec = catalog.spec_for(name)
    return PlatformStatus(
        name=name, label=spec.label if spec is not None else name.capitalize(), connected=connected, status=status,
        limits=adapter.limits, capabilities=capabilities,
    )


def running_platforms() -> list[PlatformStatus]:
    """Every platform this process runs, connected or not. While none is
    registered (the bot is starting, or set up first), the enabled ones, as
    not connected."""
    from bananabot.platform import catalog, registry

    if registered := registry.adapters():
        return [_adapter_status(a) for a in registered]
    return [status for name in catalog.enabled_platforms() if (status := describe_platform(name)) is not None]


def describe_platform(name: str) -> PlatformStatus | None:
    """What a known platform can do, from its spec: it need not be running."""
    from bananabot.platform import catalog

    spec = catalog.spec_for(name)
    if spec is None or spec.describe is None:
        return None
    try:
        return replace(_adapter_status(spec.describe()), connected=False, status="Not connected")
    except Exception:
        return None
