"""How the platform catalogue (platform/catalog.py) sees Discord."""
from __future__ import annotations

from bananabot.platform.adapter import PlatformAdapter
from bananabot.platform.catalog import CredentialSpec, PlatformSpec
from bananabot.platform.discord import PLATFORM

# The token is set on the admin page's Social page (catalog._LEGACY_ENV still
# lets a deployment from before it existed keep its DISCORD_TOKEN).
TOKEN = CredentialSpec("token", "Bot token")

MISSING_TOKEN = "No Discord bot token is configured; set it on the admin page's Social page."


def _build() -> PlatformAdapter:
    from bananabot.main import create_discord_adapter

    return create_discord_adapter()


def _describe() -> PlatformAdapter:
    from bananabot.platform.discord.adapter import DiscordAdapter

    return DiscordAdapter(None)  # type: ignore[arg-type]


SPEC = PlatformSpec(name=PLATFORM, label="Discord", factory=_build, describe=_describe, credentials=(TOKEN,))
