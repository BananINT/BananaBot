"""
Tests for Intelligence Dossier (/dossier).
"""
from __future__ import annotations

import datetime
import os
from unittest.mock import AsyncMock, MagicMock, patch

import discord
import pytest

os.environ.setdefault("DISCORD_TOKEN", "x")
os.environ.setdefault("ADMIN_USER_ID", "1")

from bananabot.cogs.dossier import BIA_HEADER, DossierCog


@pytest.mark.asyncio
async def test_dossier_cog_command_execution():
    bot = MagicMock()
    cog = DossierCog(bot)

    interaction = MagicMock(spec=discord.Interaction)
    interaction.response.defer = AsyncMock()
    interaction.user.display_name = "AgentAlice"
    interaction.channel_id = 12345

    # Mock target member
    target_member = MagicMock(spec=discord.Member)
    target_member.id = 42
    target_member.display_name = "BobTheBuilder"
    target_member.name = "bob_b"
    role_mock = MagicMock()
    role_mock.name = "Architect"
    target_member.roles = [role_mock]
    target_member.joined_at = discord.utils.utcnow() - datetime.timedelta(days=120)
    target_member.created_at = discord.utils.utcnow() - datetime.timedelta(days=500)

    # Mock channel history
    msg1 = MagicMock(spec=discord.Message)
    msg1.author.id = 42
    msg1.content = "Can we fix it? Yes we can!"
    msg1.clean_content = "Can we fix it? Yes we can!"

    msg2 = MagicMock(spec=discord.Message)
    msg2.author.id = 999  # other user
    msg2.content = "Irrelevant message"
    msg2.clean_content = "Irrelevant message"

    async def fake_history(limit=100):
        yield msg1
        yield msg2

    channel_mock = MagicMock()
    channel_mock.history = fake_history
    interaction.channel = channel_mock

    with patch("bananabot.cogs.dossier.run_managed_request", new_callable=AsyncMock) as mock_run:
        await cog.dossier.callback(
            cog,
            interaction=interaction,
            user=target_member,
            tone="classified",
            private=False,
        )

        interaction.response.defer.assert_called_once_with(thinking=True, ephemeral=False)
        assert mock_run.called

        kwargs = mock_run.call_args[1]
        assert BIA_HEADER in kwargs["system_prompt"]
        assert "BobTheBuilder" in kwargs["messages"][0].content
        assert "Can we fix it? Yes we can!" in kwargs["messages"][0].content
        assert "Architect" in kwargs["messages"][0].content
