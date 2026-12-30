"""How the platform catalogue (platform/catalog.py) sees Discord."""
from __future__ import annotations

from bananabot.interfaces.adapter import PlatformAdapter
from bananabot.interfaces.platform_spec import CredentialSpec, PlatformSpec
from bananabot.platform.discord import PLATFORM

# Set on the admin page's Social page.
TOKEN = CredentialSpec("token", "Bot token")

MISSING_TOKEN = "No Discord bot token is configured; set it on the admin page's Social page."


def _build() -> PlatformAdapter:
    from bananabot.platform.discord.bot import create_discord_adapter

    return create_discord_adapter()


def _describe() -> PlatformAdapter:
    from bananabot.platform.discord.adapter import DiscordAdapter

    return DiscordAdapter(None)  # type: ignore[arg-type]


SPEC = PlatformSpec(name=PLATFORM, label="Discord", factory=_build, describe=_describe, credentials=(TOKEN,))
