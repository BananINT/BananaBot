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

from bananabot.cogs.dossier import BIA_HEADER, DossierCog, _score_message_for_framing


def test_score_message_for_framing():
    # Empty or url messages should be heavily penalized / filtered
    assert _score_message_for_framing("") < 0
    assert _score_message_for_framing("https://example.com/suspicious") < 0
    assert _score_message_for_framing("!botcommand do something") < 0
    assert _score_message_for_framing("ok") < 0
    assert _score_message_for_framing("lol") < 0

    # Normal plain sentence
    normal_score = _score_message_for_framing("I am having some tea right now.")
    assert normal_score > 0

    # Spicy framing keywords should get much higher score
    spicy_score = _score_message_for_framing("I secretly stole all the banana evidence and deleted the files!")
    assert spicy_score > normal_score + 30

    # French trigger words
    french_score = _score_message_for_framing("J'ai accidentellement supprimé les preuves de la police...")
    assert french_score > normal_score + 20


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
    target_member.status = discord.Status.online
    target_member.desktop_status = "online"
    target_member.mobile_status = "offline"
    target_member.web_status = "offline"
    target_member.activities = []
    target_member.voice = None

    perms = MagicMock()
    perms.administrator = True
    target_member.guild_permissions = perms

    # Mock channel history
    msg1 = MagicMock(spec=discord.Message)
    msg1.author.id = 42
    msg1.content = "I accidentally broke the main server database!"
    msg1.clean_content = "I accidentally broke the main server database!"
    msg1.mentions = []

    msg2 = MagicMock(spec=discord.Message)
    msg2.author.id = 999  # other user
    msg2.content = "Irrelevant message"
    msg2.clean_content = "Irrelevant message"
    msg2.mentions = []

    async def fake_history(limit=60):
        yield msg1
        yield msg2

    channel_mock = MagicMock()
    channel_mock.name = "general"
    channel_mock.history = fake_history
    interaction.channel = channel_mock
    interaction.guild = None

    with patch("bananabot.cogs.dossier.run_managed_request", new_callable=AsyncMock) as mock_run:
        await cog.dossier.callback(
            cog,
            interaction=interaction,
            user=target_member,
            private=False,
        )

        interaction.response.defer.assert_called_once_with(thinking=True, ephemeral=False)
        assert mock_run.called

        kwargs = mock_run.call_args[1]
        assert BIA_HEADER in kwargs["system_prompt"]
        assert "BobTheBuilder" in kwargs["messages"][0].content
        assert "I accidentally broke the main server database!" in kwargs["messages"][0].content
        assert "Architect" in kwargs["messages"][0].content
        assert "LEVEL 5" in kwargs["messages"][0].content
        assert "Desktop" in kwargs["messages"][0].content
