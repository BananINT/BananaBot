"""The Discord admin panel: emergency controls and the way into the web page."""
from __future__ import annotations

import os
from unittest.mock import AsyncMock, MagicMock, patch

import discord
import pytest

os.environ.setdefault("DISCORD_TOKEN", "x")
os.environ.setdefault("ADMIN_USER_ID", "1")

from bananabot import admin_panel
from bananabot.admin import registry
from bananabot.admin_panel import AdminPanelView
from bananabot.config import config


def _interaction(user_id: int = 1) -> MagicMock:
    interaction = MagicMock()
    interaction.user.id = user_id
    interaction.user.display_name = "Admin"
    interaction.response.defer = AsyncMock()
    interaction.response.send_message = AsyncMock()
    interaction.response.edit_message = AsyncMock()
    interaction.edit_original_response = AsyncMock()
    return interaction


def _button(view: AdminPanelView, cls: type) -> discord.ui.Button:
    return next(i for i in view.walk_children() if isinstance(i, cls))


def test_panel_fits_discord_and_points_at_the_web_page() -> None:
    view = AdminPanelView(1)
    items = list(view.walk_children())
    assert len(items) <= 40
    assert any(isinstance(i, admin_panel._WebAdminButton) for i in items)
    assert "web admin page" in " ".join(i.content for i in items if isinstance(i, discord.ui.TextDisplay))
    assert view.to_components()


@pytest.mark.asyncio
async def test_only_the_admin_who_opened_it_can_use_it() -> None:
    view = AdminPanelView(1)
    assert await view.interaction_check(_interaction(1)) is True
    assert await view.interaction_check(_interaction(2)) is False


@pytest.mark.asyncio
async def test_lockdown_button_engages_then_lifts() -> None:
    view = AdminPanelView(1)
    with patch("bananabot.persisted_state.save_flag"), patch("bananabot.generation.active_ops", {}):
        try:
            await _button(view, admin_panel._LockdownButton).callback(_interaction())
            assert registry.is_locked()
            assert _button(view, admin_panel._LockdownButton).label == "Lift lockdown"
            await _button(view, admin_panel._LockdownButton).callback(_interaction())
            assert not registry.is_locked()
        finally:
            registry.lift_lockdown()


@pytest.mark.asyncio
async def test_abort_cancels_everything_in_flight() -> None:
    op = MagicMock(task=None)
    op.stream.cancel = AsyncMock()
    view = AdminPanelView(1)
    with patch("bananabot.generation.active_ops", {"discord:123": op}):
        await _button(view, admin_panel._AbortButton).callback(_interaction())
    op.stream.cancel.assert_awaited_once()
    assert op.aborted_by_id == 1


@pytest.mark.asyncio
async def test_quick_switch_uses_the_registry() -> None:
    switch = registry.find_switch("banter")
    before = switch.getter()
    with patch("bananabot.persisted_state.save_flag"):
        try:
            await _button(AdminPanelView(1), admin_panel._SwitchButton).callback(_interaction())
            assert switch.getter() is (not before)
        finally:
            switch.setter(before)


@pytest.mark.asyncio
async def test_admin_panel_command() -> None:
    from bananabot.cogs.admin import AdminCog
    from bananabot.main import BananaBot

    cog = AdminCog(MagicMock(spec=BananaBot))
    interaction = _interaction()
    with patch("bananabot.admin_panel.send_panel", new_callable=AsyncMock) as send:
        await cog.panel.callback(cog, interaction)
    send.assert_called_once_with(interaction)


def test_default_context_messages_setting_validation() -> None:
    """Test validation and persistence of default_context_messages in runtime_settings."""
    from bananabot import runtime_settings
    orig = runtime_settings.current("default_context_messages")
    try:
        with patch("bananabot.runtime_settings.save_dict"):
            # Valid values: 0 to 50
            assert runtime_settings.set_setting("default_context_messages", "0") == ""
            assert config.default_context_messages == 0

            assert runtime_settings.set_setting("default_context_messages", "25") == ""
            assert config.default_context_messages == 25

            # Out of bounds
            err_low = runtime_settings.set_setting("default_context_messages", "-1")
            assert "must be between 0 and 50" in err_low

            err_high = runtime_settings.set_setting("default_context_messages", "51")
            assert "must be between 0 and 50" in err_high

            # Unset reverts to default (12)
            assert runtime_settings.set_setting("default_context_messages", "unset") == ""
            assert config.default_context_messages == 12
    finally:
        config.default_context_messages = orig
