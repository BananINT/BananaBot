"""
Tests for Admin Panel components V2, tab navigation, and provider configuration controls.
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
    _SettingsModal,
    _TabButton,
    _TargetSelectButton,
    _TargetTestButton,
    _ModelGroupSelect,
    _ModelSelect,
    _ProviderSelect,
    _ProviderDeleteButton,
    _ProviderModal,
    _McpAddModal,
    _McpDeleteModal,
    _AbortAllOpsButton,
    _DiagnosticsRefreshButton,
    _build_container,
)
from bananabot.config import config


@pytest.fixture(autouse=True)
def clean_targets(fresh_targets):
    """Every target at its default, no network."""
    yield fresh_targets


def _options(container, cls):
    return [
        child for row in container.children if isinstance(row, discord.ui.ActionRow)
        for child in row.children if isinstance(child, cls)
    ]


def test_admin_panel_view_init_and_tabs() -> None:
    """AdminPanelView initializes with default or specified tab."""
    view_providers = AdminPanelView(admin_id=1, initial_tab="providers")
    assert view_providers.active_tab == "providers"
    assert view_providers.selected_target == "chat"
    assert len(view_providers.children) >= 1

    view_tools = AdminPanelView(admin_id=1, initial_tab="tools")
    assert view_tools.active_tab == "tools"


def test_build_container_providers_and_tools() -> None:
    """_build_container constructs valid Components V2 containers for both tabs."""
    container_prov = _build_container(active_tab="providers", selected_target="chat")
    assert isinstance(container_prov, discord.ui.Container)

    container_img = _build_container(active_tab="providers", selected_target="image")
    assert isinstance(container_img, discord.ui.Container)

    container_emb = _build_container(active_tab="providers", selected_target="embedding")
    assert isinstance(container_emb, discord.ui.Container)

    container_tools = _build_container(active_tab="tools")
    assert isinstance(container_tools, discord.ui.Container)


def test_attachment_limit_is_exposed_in_context_settings():
    container = _build_container(active_tab="features")
    context = next(
        button for row in container.children if isinstance(row, discord.ui.ActionRow)
        for button in row.children if getattr(button, "label", "") == "Context & limits"
    )
    assert "max_attachment_bytes" in context.keys
    view = AdminPanelView(admin_id=1, initial_tab="features")
    modal = _SettingsModal(context.keys, view)
    assert "0=unlimited" in modal.inputs["max_attachment_bytes"].label


def test_build_container_providers_tab_streamlined_layout() -> None:
    """Remodeled Providers tab has no duplicate texts, no H4, no redundant route buttons or all-services footer."""
    container = _build_container(active_tab="providers", selected_target="chat")
    texts = [item.content for item in container.children if isinstance(item, discord.ui.TextDisplay)]
    combined_text = "\n".join(texts)

    # Clean header present, no redundant endpoint or model lines
    assert "### 💬 Chat & Reasoning" in combined_text
    assert "• Endpoint URL:" not in combined_text
    assert "• Active Model / Route:" not in combined_text
    assert "#### " not in combined_text
    assert "**Active Route**" in combined_text or "**Active Model**" in combined_text
    assert "All Services:" not in combined_text

    # No redundant route buttons row
    all_buttons = [
        btn
        for row in container.children
        if isinstance(row, discord.ui.ActionRow)
        for btn in row.children
        if isinstance(btn, discord.ui.Button)
    ]
    button_types = {type(btn) for btn in all_buttons}
    assert button_types <= {
        _TargetSelectButton, _TargetTestButton, _TabButton,
        *{type(b) for b in all_buttons if type(b).__name__.startswith("_Provider")},
    }


@pytest.mark.asyncio
async def test_tab_button_callback() -> None:
    """Clicking a tab button updates view.active_tab and refreshes."""
    view = AdminPanelView(admin_id=1, initial_tab="providers")
    view.refresh = AsyncMock()
    interaction = MagicMock()

    btn = _TabButton("tools", "🎛️ Features & Tools")
    btn._view = view

    await btn.callback(interaction)
    assert view.active_tab == "tools"
    view.refresh.assert_called_once_with(interaction)


@pytest.mark.asyncio
async def test_target_select_button_callback() -> None:
    """Clicking a target button updates view.selected_target and refreshes."""
    view = AdminPanelView(admin_id=1, initial_tab="providers")
    view.refresh = AsyncMock()
    interaction = MagicMock()

    btn = _TargetSelectButton("image", "🎨 Images")
    btn._view = view

    with patch("bananabot.admin_panel._ensure_catalog", new_callable=AsyncMock) as ensure:
        await btn.callback(interaction)
    assert view.selected_target == "image"
    ensure.assert_awaited_once_with(interaction, "image")
    view.refresh.assert_called_once_with(interaction)


@pytest.mark.asyncio
async def test_a_cached_catalog_renders_in_one_round_trip() -> None:
    """No defer when nothing has to be waited for: the render answers the
    click itself. Only a cold catalog defers, then fetches."""
    from bananabot.admin_panel import _ensure_catalog
    from bananabot.model_cache import model_cache

    interaction = MagicMock()
    interaction.response.defer = AsyncMock()
    with patch.object(model_cache, "has_cached", return_value=True), \
         patch.object(model_cache, "refresh", new_callable=AsyncMock) as refresh:
        await _ensure_catalog(interaction, "image")
    interaction.response.defer.assert_not_called()
    refresh.assert_not_called()

    with patch.object(model_cache, "has_cached", return_value=False), \
         patch.object(model_cache, "refresh", new_callable=AsyncMock) as refresh:
        await _ensure_catalog(interaction, "image")
    interaction.response.defer.assert_awaited_once()
    refresh.assert_awaited_once()


@pytest.mark.asyncio
async def test_target_test_button_callback() -> None:
    """Clicking test button triggers diagnostic probe and sends followup."""
    interaction = MagicMock()
    interaction.response.defer = AsyncMock()
    interaction.followup.send = AsyncMock()
    interaction.client = MagicMock()

    btn = _TargetTestButton("chat")
    with patch("bananabot.model_targets.test_target", new_callable=AsyncMock) as mock_test:
        mock_test.return_value = (True, "Connection OK")
        await btn.callback(interaction)

        mock_test.assert_called_once_with("chat", interaction.client)
        interaction.followup.send.assert_called_once_with("Connection OK", ephemeral=True)


@pytest.mark.asyncio
async def test_settings_modal_blank_keeps_unchanged_and_unset_clears() -> None:
    """Submitting empty fields keeps them unchanged; submitting unset clears."""
    from bananabot import runtime_settings
    view = AdminPanelView(admin_id=1, initial_tab="tools")
    view.refresh = AsyncMock()

    orig_timeout = runtime_settings.current("tool_timeout_seconds")
    modal = _SettingsModal(["stream_idle_timeout_seconds", "tool_timeout_seconds", "context_length"], view)

    # 1. All blank: nothing changed
    modal.inputs["stream_idle_timeout_seconds"]._value = ""
    modal.inputs["tool_timeout_seconds"]._value = ""
    modal.inputs["context_length"]._value = ""

    interaction = MagicMock()
    with patch("bananabot.runtime_settings.set_setting") as mock_set:
        await modal.on_submit(interaction)
        assert not mock_set.called
        view.refresh.assert_called_once_with(interaction)

    # 2. Update one field, leave others blank
    view.refresh.reset_mock()
    modal.inputs["stream_idle_timeout_seconds"]._value = "240"
    modal.inputs["tool_timeout_seconds"]._value = ""
    modal.inputs["context_length"]._value = ""

    with patch("bananabot.runtime_settings.save_dict"):
        await modal.on_submit(interaction)
        assert config.stream_idle_timeout_seconds == 240
        assert runtime_settings.current("tool_timeout_seconds") == orig_timeout
        view.refresh.assert_called_once_with(interaction)

    # 3. Unset context_length
    view.refresh.reset_mock()
    modal.inputs["stream_idle_timeout_seconds"]._value = ""
    modal.inputs["tool_timeout_seconds"]._value = ""
    modal.inputs["context_length"]._value = "unset"

    with patch("bananabot.runtime_settings.save_dict"):
        await modal.on_submit(interaction)
        assert config.context_length is None
        assert runtime_settings.current("context_length") is None
        view.refresh.assert_called_once_with(interaction)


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


@pytest.mark.asyncio
async def test_model_group_select_callback() -> None:
    """Selecting a model group updates view.selected_model_group and refreshes."""
    view = AdminPanelView(admin_id=1, initial_tab="providers")
    view.refresh = AsyncMock()

    groups = {"anthropic": ["anthropic/claude-3-7-sonnet"], "openai": ["openai/gpt-4o"]}
    select = _ModelGroupSelect("chat", groups, "anthropic")
    select._view = view
    select._values = ["openai"]

    interaction = MagicMock()
    await select.callback(interaction)

    assert view.selected_model_group == "openai"
    view.refresh.assert_called_once_with(interaction)


@pytest.mark.asyncio
async def test_model_select_callback() -> None:
    """Selecting a model loads it into the target."""
    view = AdminPanelView(admin_id=1, initial_tab="providers")
    view.refresh = AsyncMock()

    interaction = MagicMock()
    interaction.response.defer = AsyncMock()
    interaction.client = MagicMock()

    select = _ModelSelect("chat", ["openai/gpt-4o", "openai/gpt-4o-mini"], current_model=None)
    select._view = view
    select._values = ["openai/gpt-4o"]

    with patch("bananabot.model_targets.targets.select_model", new_callable=AsyncMock) as mock_select:
        mock_select.return_value = (True, "Loaded")
        await select.callback(interaction)

        mock_select.assert_called_once_with("chat", "openai/gpt-4o", client=interaction.client.client)
        view.refresh.assert_called_once_with(interaction)


def test_build_container_all_five_tabs() -> None:
    """_build_container successfully builds valid containers for all 5 tabs."""
    for tab in ("providers", "features", "tools", "personas", "diagnostics"):
        c = _build_container(active_tab=tab)
        assert isinstance(c, discord.ui.Container)


@pytest.mark.asyncio
async def test_provider_select_callback() -> None:
    """Selecting a provider assigns it to the target on show."""
    from bananabot.provider_manager import list_providers

    view = AdminPanelView(admin_id=1, initial_tab="providers")
    view.refresh = AsyncMock()

    select = _ProviderSelect("image", list_providers(), selected_id="inherit")
    select._view = view
    select._values = ["openai"]

    interaction = MagicMock()
    with patch("bananabot.model_targets.targets.assign_provider", new_callable=AsyncMock) as assign:
        assign.return_value = (True, "ok")
        await select.callback(interaction)

    assign.assert_awaited_once_with("image", "openai", bot=interaction.client)
    view.refresh.assert_called_once_with(interaction)


@pytest.mark.asyncio
async def test_image_provider_selection_registers(clean_targets) -> None:
    """The reported bug: picking a provider for images must show as picked,
    including when it is the same provider chat uses."""
    from bananabot.provider_manager import list_providers

    await clean_targets.assign_provider("chat", "openai")
    view = AdminPanelView(admin_id=1, initial_tab="providers")
    view.refresh = AsyncMock()
    select = _ProviderSelect("image", list_providers(), selected_id="inherit")
    select._view = view
    select._values = ["openai"]
    await select.callback(MagicMock())

    info = clean_targets.info("image")
    assert info.selection == "openai" and info.inherited is False
    container = _build_container(active_tab="providers", selected_target="image")
    (rendered,) = _options(container, _ProviderSelect)
    assert [o.value for o in rendered.options if o.default] == ["openai"]


@pytest.mark.asyncio
async def test_provider_modal_submission() -> None:
    """Submitting _ProviderModal saves the provider and points the target at it."""
    view = AdminPanelView(admin_id=1, initial_tab="providers")
    view.refresh = AsyncMock()

    modal = _ProviderModal(view, provider=None)
    modal.slug_input._value = "my_gpu_box"
    modal.name_input._value = "⚡ Super GPU"
    modal.engine_input._value = "openai"
    modal.host_input._value = "http://192.168.1.100:8000"
    modal.key_input._value = "secret123"

    interaction = MagicMock()
    interaction.response.defer = AsyncMock()

    with patch("bananabot.provider_manager.save_custom_provider") as mock_save, \
         patch("bananabot.model_targets.targets.on_provider_saved", new_callable=AsyncMock) as saved, \
         patch("bananabot.model_targets.targets.assign_provider", new_callable=AsyncMock) as assign:
        mock_prov = MagicMock()
        mock_prov.id = "my_gpu_box"
        mock_save.return_value = mock_prov
        assign.return_value = (True, "ok")

        await modal.on_submit(interaction)

        mock_save.assert_called_once_with(
            id="my_gpu_box",
            name="Super GPU",
            engine="openai",
            host="http://192.168.1.100:8000",
            api_key="secret123",
            icon="⚡",
        )
        saved.assert_awaited_once_with("my_gpu_box", previous_id=None, bot=interaction.client)
        assign.assert_awaited_once_with("chat", "my_gpu_box", bot=interaction.client)
        view.refresh.assert_called_once_with(interaction)


@pytest.mark.asyncio
async def test_provider_delete_button_callback() -> None:
    """Clicking delete removes the provider, rebinds its targets and refreshes."""
    view = AdminPanelView(admin_id=1, initial_tab="providers")
    view.refresh = AsyncMock()

    btn = _ProviderDeleteButton("custom_pod", disabled=False)
    btn._view = view

    interaction = MagicMock()
    with patch("bananabot.provider_manager.delete_custom_provider") as mock_del, \
         patch("bananabot.model_targets.targets.on_provider_deleted", new_callable=AsyncMock) as rebind:
        await btn.callback(interaction)

        mock_del.assert_called_once_with("custom_pod")
        rebind.assert_awaited_once_with("custom_pod", bot=interaction.client)
        view.refresh.assert_called_once_with(interaction)


@pytest.mark.asyncio
async def test_mcp_add_modal_submission() -> None:
    """Submitting _McpAddModal parses arguments/env and calls add_or_update_mcp_server."""
    view = AdminPanelView(admin_id=1, initial_tab="tools")
    view.refresh = AsyncMock()

    modal = _McpAddModal(view)
    modal.name_input._value = "test_sqlite"
    modal.cmd_or_url_input._value = "npx"
    modal.args_input._value = "-y @modelcontextprotocol/server-sqlite --db /data.db"
    modal.env_input._value = "DEBUG=1, KEY=abc"
    modal.admin_only_input._value = "yes"

    interaction = MagicMock()
    interaction.response.defer = AsyncMock()

    with patch("bananabot.mcp_client.add_or_update_mcp_server", new_callable=AsyncMock, return_value=None) as mock_add:
        await modal.on_submit(interaction)

        mock_add.assert_called_once()
        name, cfg = mock_add.call_args[0]
        assert name == "test_sqlite"
        assert cfg.command == "npx"
        assert cfg.args == ["-y", "@modelcontextprotocol/server-sqlite", "--db", "/data.db"]
        assert cfg.env == {"DEBUG": "1", "KEY": "abc"}
        assert cfg.headers == {}
        assert cfg.admin_only is True
        view.refresh.assert_called_once_with(interaction)


@pytest.mark.asyncio
async def test_mcp_add_modal_reports_a_failed_connection() -> None:
    """Saved but not connected: the admin is told why instead of a silent refresh."""
    view = AdminPanelView(admin_id=1, initial_tab="tools")
    view.refresh = AsyncMock()

    modal = _McpAddModal(view)
    modal.name_input._value = "broken"
    modal.cmd_or_url_input._value = "npx"
    modal.args_input._value = "-y nothing"
    modal.env_input._value = ""
    modal.admin_only_input._value = "no"

    interaction = MagicMock()
    interaction.response.defer = AsyncMock()
    interaction.followup.send = AsyncMock()

    with patch("bananabot.mcp_client.add_or_update_mcp_server", new_callable=AsyncMock,
               return_value="Connection refused"):
        await modal.on_submit(interaction)

    sent = interaction.followup.send.call_args[0][0]
    assert "Saved MCP server `broken`, but could not connect: Connection refused" in sent
    view.refresh.assert_called_once_with(interaction)


@pytest.mark.asyncio
async def test_mcp_add_modal_submission_with_sse_headers() -> None:
    """Submitting _McpAddModal with a URL parses headers (both ':' and '=') into McpServerConfig.headers."""
    view = AdminPanelView(admin_id=1, initial_tab="tools")
    view.refresh = AsyncMock()

    modal = _McpAddModal(view)
    modal.name_input._value = "remote_sse"
    modal.cmd_or_url_input._value = "https://example.com/mcp/sse"
    modal.args_input._value = "ignored for url"
    modal.env_input._value = "Authorization: Bearer secret-token-123, X-Api-Key=custom-key"
    modal.admin_only_input._value = "no"

    interaction = MagicMock()
    interaction.response.defer = AsyncMock()

    with patch("bananabot.mcp_client.add_or_update_mcp_server", new_callable=AsyncMock, return_value=None) as mock_add:
        await modal.on_submit(interaction)

        mock_add.assert_called_once()
        name, cfg = mock_add.call_args[0]
        assert name == "remote_sse"
        assert cfg.url == "https://example.com/mcp/sse"
        assert cfg.command is None
        assert cfg.args == []
        assert cfg.env == {}
        assert cfg.headers == {
            "Authorization": "Bearer secret-token-123",
            "X-Api-Key": "custom-key",
        }
        assert cfg.admin_only is False
        view.refresh.assert_called_once_with(interaction)


@pytest.mark.asyncio
async def test_mcp_delete_modal_submission() -> None:
    """Submitting _McpDeleteModal deletes the specified MCP server."""
    view = AdminPanelView(admin_id=1, initial_tab="tools")
    view.refresh = AsyncMock()

    modal = _McpDeleteModal(view)
    modal.name_input._value = "old_server"

    interaction = MagicMock()
    interaction.response.defer = AsyncMock()

    with patch("bananabot.mcp_client.delete_mcp_server", new_callable=AsyncMock) as mock_del:
        await modal.on_submit(interaction)

        mock_del.assert_called_once_with("old_server")
        view.refresh.assert_called_once_with(interaction)


@pytest.mark.asyncio
async def test_abort_all_ops_button_callback() -> None:
    """Clicking abort button cancels in-flight operations and refreshes."""
    view = AdminPanelView(admin_id=1, initial_tab="diagnostics")
    view.refresh = AsyncMock()

    btn = _AbortAllOpsButton()
    btn._view = view

    interaction = MagicMock()
    interaction.response.defer = AsyncMock()
    interaction.user.id = 1
    interaction.user.display_name = "Admin"

    fake_stream = MagicMock()
    fake_stream.cancel = AsyncMock()
    fake_op = MagicMock()
    fake_op.stream = fake_stream
    fake_op.task = None

    with patch("bananabot.generation.active_ops", {123: fake_op}):
        await btn.callback(interaction)

        fake_stream.cancel.assert_called_once()
        assert fake_op.aborted_by_id == 1
        view.refresh.assert_called_once_with(interaction)


@pytest.mark.asyncio
async def test_diagnostics_refresh_button_callback() -> None:
    """Clicking diagnostics refresh button refreshes view."""
    view = AdminPanelView(admin_id=1, initial_tab="diagnostics")
    view.refresh = AsyncMock()

    btn = _DiagnosticsRefreshButton()
    btn._view = view

    interaction = MagicMock()
    interaction.response.defer = AsyncMock()

    await btn.callback(interaction)
    view.refresh.assert_called_once_with(interaction)


def test_all_text_inputs_and_modals_under_discord_limit() -> None:
    """Discord enforces a strict limit of 45 characters for TextInput labels and Modal titles."""
    view = AdminPanelView(admin_id=1, initial_tab="providers")

    # 1. Check _ProviderModal
    prov_modal = _ProviderModal(view, provider=None)
    assert len(prov_modal.title) <= 45
    for item in prov_modal.children:
        if isinstance(item, discord.ui.TextInput):
            assert len(str(item.label)) <= 45, f"TextInput label too long: {item.label!r} ({len(item.label)} chars)"

    # 2. Check _McpAddModal & _McpDeleteModal
    mcp_add_modal = _McpAddModal(view)
    assert len(mcp_add_modal.title) <= 45
    for item in mcp_add_modal.children:
        if isinstance(item, discord.ui.TextInput):
            assert len(str(item.label)) <= 45, f"TextInput label too long: {item.label!r} ({len(item.label)} chars)"

    mcp_del_modal = _McpDeleteModal(view)
    assert len(mcp_del_modal.title) <= 45
    for item in mcp_del_modal.children:
        if isinstance(item, discord.ui.TextInput):
            assert len(str(item.label)) <= 45, f"TextInput label too long: {item.label!r} ({len(item.label)} chars)"


def test_gateway_dashboard_header_gating(clean_targets) -> None:
    """The header never carries a 'Gateway Dashboard' link, gateway or not."""
    import asyncio

    for provider in ("openai", "omniroute"):
        asyncio.run(clean_targets.assign_provider("chat", provider))
        container = _build_container("providers", "chat")
        texts = [item.content for item in container.children if isinstance(item, discord.ui.TextDisplay)]
        assert all("Gateway Dashboard" not in t for t in texts)


def test_music_target_and_every_settings_modal_fit_discord() -> None:
    """Music has a target button, and no settings button opens a modal with
    more than Discord's five inputs."""
    from bananabot.admin_panel import _build_container, _SettingsButton, _TargetSelectButton

    providers = _build_container(active_tab="providers", selected_target="music")
    targets_shown = [b.target for b in providers.walk_children() if isinstance(b, _TargetSelectButton)]
    assert "music" in targets_shown

    features = _build_container(active_tab="features")
    buttons = [b for b in features.walk_children() if isinstance(b, _SettingsButton)]
    assert any("music_timeout_seconds" in b.keys for b in buttons)
    assert all(len(b.keys) <= 5 for b in buttons)


@pytest.mark.asyncio
async def test_provider_rename_keeps_the_old_provider_when_the_save_fails() -> None:
    """The old id is deleted only after the new one is saved."""
    view = AdminPanelView(admin_id=1, initial_tab="providers")
    view.refresh = AsyncMock()
    modal = _ProviderModal(view, provider=None)
    modal.original_id = "old-one"
    modal.slug_input._value = "new-one"
    modal.name_input._value = "Renamed"
    modal.engine_input._value = "openai"
    modal.host_input._value = "http://localhost:1"
    modal.key_input._value = ""

    interaction = MagicMock()
    interaction.response.defer = AsyncMock()
    interaction.followup.send = AsyncMock()

    with patch("bananabot.provider_manager.save_custom_provider", side_effect=ValueError("disk full")), \
         patch("bananabot.provider_manager.delete_custom_provider") as mock_delete:
        await modal.on_submit(interaction)

    mock_delete.assert_not_called()
    assert "disk full" in interaction.followup.send.call_args[0][0]


@pytest.mark.asyncio
async def test_provider_modal_refuses_an_unknown_engine() -> None:
    view = AdminPanelView(admin_id=1, initial_tab="providers")
    modal = _ProviderModal(view, provider=None)
    modal.slug_input._value = "custom"
    modal.name_input._value = "Custom"
    modal.engine_input._value = "not-an-engine"
    modal.host_input._value = "http://localhost:1"
    modal.key_input._value = ""

    interaction = MagicMock()
    interaction.response.defer = AsyncMock()
    interaction.followup.send = AsyncMock()

    with patch("bananabot.provider_manager.save_custom_provider") as mock_save:
        await modal.on_submit(interaction)

    mock_save.assert_not_called()
    assert "Unknown engine 'not-an-engine'" in interaction.followup.send.call_args[0][0]
