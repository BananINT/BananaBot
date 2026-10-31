"""
tests/test_workspace_cog.py — Tests for WorkspaceCog admin-only restrictions and commands.
"""
from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock, patch
import pytest

from bananabot.config import config
from bananabot.cogs.admin import AdminCog
from bananabot.cogs.knowledge import KnowledgeCog
from bananabot.cogs.workspace import WorkspaceCog
import discord


def _make_mock_interaction(user_id: int) -> MagicMock:
    interaction = MagicMock()
    interaction.user.id = user_id
    interaction.response.defer = AsyncMock()
    interaction.response.send_message = AsyncMock()
    interaction.followup.send = AsyncMock()
    return interaction


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "method_name,kwargs",
    [
        ("list_workspaces", {}),
        ("create_workspace", {"name": "test-ws", "description": "desc"}),
        ("execute_command", {"command": "echo hi", "workspace": "default"}),
        ("list_files", {"workspace": "default", "path": "."}),
        ("export_workspace", {"workspace": "default"}),
        ("upload_file_cmd", {"file": MagicMock(filename="file.txt", read=AsyncMock(return_value=b"data")), "destination": ""}),
    ],
)
async def test_workspace_commands_reject_non_admin(method_name: str, kwargs: dict) -> None:
    bot = MagicMock()
    cog = WorkspaceCog(bot)
    non_admin_id = config.admin_user_id + 999
    interaction = _make_mock_interaction(non_admin_id)

    cmd = getattr(cog, method_name)
    await cmd.callback(cog, interaction, **kwargs)

    # Must reject non-admin with ephemeral notice
    interaction.response.send_message.assert_awaited_once_with("🚫 Admin only.", ephemeral=True)
    # Must NOT have deferred or executed
    interaction.response.defer.assert_not_called()


@pytest.mark.asyncio
async def test_workspace_commands_allow_admin() -> None:
    bot = MagicMock()
    cog = WorkspaceCog(bot)
    admin_id = config.admin_user_id
    interaction = _make_mock_interaction(admin_id)

    with patch("bananabot.sandbox_client.sandbox_client.list_workspaces", new_callable=AsyncMock) as mock_list:
        mock_list.return_value = [{"name": "proj", "file_count": 2, "description": "my project"}]
        await cog.list_workspaces.callback(cog, interaction)

        interaction.response.defer.assert_awaited_once_with(ephemeral=False)
        interaction.followup.send.assert_awaited_once()
        embed = interaction.followup.send.call_args[1]["embed"]
        assert "Persistent Workspaces" in embed.title
        assert "proj" in embed.description


def test_admin_slash_command_groups_default_permissions() -> None:
    bot = MagicMock()

    # WorkspaceCog
    ws_cog = WorkspaceCog(bot)
    assert ws_cog.app_command.default_permissions == discord.Permissions(administrator=True)
    ws_ctx = ws_cog.app_command.allowed_contexts
    assert (ws_ctx.guild, ws_ctx.dm_channel, ws_ctx.private_channel) == (True, True, False)

    # AdminCog
    admin_cog = AdminCog(bot)
    assert admin_cog.admin.default_permissions == discord.Permissions(administrator=True)
    # /admin works in any DM (user install) so the admin can /admin load from anywhere
    admin_ctx = admin_cog.admin.allowed_contexts
    assert (admin_ctx.guild, admin_ctx.dm_channel, admin_ctx.private_channel) == (True, True, True)
    assert admin_cog.admin.allowed_installs.user is True

    # KnowledgeCog
    knowledge_cog = KnowledgeCog(bot)
    assert knowledge_cog.knowledge.default_permissions == discord.Permissions(administrator=True)
    kb_ctx = knowledge_cog.knowledge.allowed_contexts
    assert (kb_ctx.guild, kb_ctx.dm_channel, kb_ctx.private_channel) == (True, True, False)
