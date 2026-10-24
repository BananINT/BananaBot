"""
tests/test_admin_panel_personas.py — Unit tests for the Persona Manager tab in the Admin Panel.
"""
from __future__ import annotations

import os
from unittest.mock import AsyncMock, MagicMock, patch
import pytest
import discord

os.environ.setdefault("DISCORD_TOKEN", "x")
os.environ.setdefault("ADMIN_USER_ID", "1")

from bananabot.admin_panel import (
    AdminPanelView,
    _PersonaBindChannelButton,
    _PersonaClearChannelButton,
    _PersonaCreateButton,
    _PersonaDeleteButton,
    _PersonaEditButton,
    _PersonaModal,
    _PersonaSelect,
    _PersonaSetGlobalButton,
    _build_container,
)
from bananabot.persona_manager import (
    BUILTIN_PERSONAS,
    DEFAULT_PERSONA,
    Persona,
    get_channel_persona_id,
    get_global_default_persona_id,
    get_persona,
    list_personas,
    save_custom_persona,
    set_channel_persona,
    set_global_default_persona,
)


def test_personas_tab_container_build(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("PERSONAS_DIR", str(tmp_path))
    container = _build_container(
        active_tab="personas",
        channel_id=123456789,
    )
    assert isinstance(container, discord.ui.Container)
    # Check that children exist
    items = container.children
    assert len(items) > 0


@pytest.mark.asyncio
async def test_persona_select_callback() -> None:
    view = AdminPanelView(admin_id=1, initial_tab="personas")
    view.refresh = AsyncMock()
    interaction = MagicMock()

    all_p = list_personas()
    select = _PersonaSelect(all_p, selected_id="default")
    select._view = view
    select._values = ["serious"]

    await select.callback(interaction)
    assert view.selected_persona == "serious"
    view.refresh.assert_called_once_with(interaction)


@pytest.mark.asyncio
async def test_persona_set_global_button(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("PERSONAS_DIR", str(tmp_path))
    view = AdminPanelView(admin_id=1, initial_tab="personas")
    view.refresh = AsyncMock()
    interaction = MagicMock()

    btn = _PersonaSetGlobalButton(persona_id="serious", is_active=False)
    btn._view = view

    await btn.callback(interaction)
    assert get_global_default_persona_id() == "serious"
    view.refresh.assert_called_once_with(interaction)

    # Reset back to default
    set_global_default_persona("default")


@pytest.mark.asyncio
async def test_persona_bind_and_unbind_channel_button(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("PERSONAS_DIR", str(tmp_path))
    view = AdminPanelView(admin_id=1, initial_tab="personas", channel_id=98765)
    view.refresh = AsyncMock()
    interaction = MagicMock()

    # 1. Bind to channel
    bind_btn = _PersonaBindChannelButton(persona_id="serious", channel_id=98765, is_bound=False)
    bind_btn._view = view

    await bind_btn.callback(interaction)
    assert get_channel_persona_id(98765) == "serious"
    view.refresh.assert_called_once_with(interaction)

    # 2. Unbind from channel
    view.refresh.reset_mock()
    unbind_btn = _PersonaBindChannelButton(persona_id="serious", channel_id=98765, is_bound=True)
    unbind_btn._view = view

    await unbind_btn.callback(interaction)
    assert get_channel_persona_id(98765) is None
    view.refresh.assert_called_once_with(interaction)


@pytest.mark.asyncio
async def test_persona_clear_channel_button(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("PERSONAS_DIR", str(tmp_path))
    set_channel_persona(55555, "dumbass")
    assert get_channel_persona_id(55555) == "dumbass"

    view = AdminPanelView(admin_id=1, initial_tab="personas", channel_id=55555)
    view.refresh = AsyncMock()
    interaction = MagicMock()

    btn = _PersonaClearChannelButton(channel_id=55555)
    btn._view = view

    await btn.callback(interaction)
    assert get_channel_persona_id(55555) is None
    view.refresh.assert_called_once_with(interaction)


@pytest.mark.asyncio
async def test_persona_delete_button(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("PERSONAS_DIR", str(tmp_path))
    custom = save_custom_persona("temp_p", "Temp", "desc", "prompt", "🎭")
    assert get_persona("temp_p") is not None

    view = AdminPanelView(admin_id=1, initial_tab="personas")
    view.selected_persona = "temp_p"
    view.refresh = AsyncMock()
    interaction = MagicMock()

    btn = _PersonaDeleteButton(persona_id="temp_p", disabled=False)
    btn._view = view

    await btn.callback(interaction)
    assert get_persona("temp_p") is None
    assert view.selected_persona is None
    view.refresh.assert_called_once_with(interaction)


@pytest.mark.asyncio
async def test_persona_modal_create_and_edit(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("PERSONAS_DIR", str(tmp_path))
    view = AdminPanelView(admin_id=1, initial_tab="personas")
    view.refresh = AsyncMock()

    # 1. Create via modal
    modal = _PersonaModal(panel_view=view, persona=None)
    modal.slug_input._value = "pirate"
    modal.name_input._value = "Banana Pirate"
    modal.icon_input._value = "🏴‍☠️"
    modal.desc_input._value = "Ahoy matey!"
    modal.prompt_input._value = "You are a pirate ape sailing the seven seas."

    interaction = MagicMock()
    await modal.on_submit(interaction)

    created = get_persona("pirate")
    assert created is not None
    assert created.name == "Banana Pirate"
    assert created.icon == "🏴‍☠️"
    assert view.selected_persona == "pirate"
    view.refresh.assert_called_once_with(interaction)

    # 2. Reject reserved built-in slug
    view.refresh.reset_mock()
    modal_reserved = _PersonaModal(panel_view=view, persona=None)
    modal_reserved.slug_input._value = "default"
    modal_reserved.name_input._value = "Fake Default"
    modal_reserved.desc_input._value = "bad"
    modal_reserved.prompt_input._value = "bad"

    bad_interaction = MagicMock()
    bad_interaction.response.send_message = AsyncMock()
    await modal_reserved.on_submit(bad_interaction)

    bad_interaction.response.send_message.assert_called_once()
    assert "reserved" in bad_interaction.response.send_message.call_args[0][0].lower()
    view.refresh.assert_not_called()


@pytest.mark.asyncio
async def test_admin_personas_command() -> None:
    from bananabot.cogs.admin import AdminCog
    from bananabot.main import BananaBot

    bot = MagicMock(spec=BananaBot)
    cog = AdminCog(bot)

    interaction = MagicMock()
    interaction.user.id = 1
    interaction.channel_id = 42

    with patch("bananabot.admin_panel.send_panel", new_callable=AsyncMock) as mock_send:
        await cog.personas.callback(cog, interaction)
        mock_send.assert_called_once_with(interaction, initial_tab="personas")
