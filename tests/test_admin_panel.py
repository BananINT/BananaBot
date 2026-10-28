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
    _TargetEngineSelect,
    _TargetEditModal,
    _TargetEditButton,
    _TargetTestButton,
    _TargetResetButton,
    _ModelGroupSelect,
    _ModelSelect,
    _ModelSearchModal,
    _TargetRefreshButton,
    _RouterEngineSelect,
    _RouterEndpointButton,
    _RouterTestButton,
    _RouterResetButton,
    _ProviderSelect,
    _ProviderActivateButton,
    _ProviderDeleteButton,
    _ProviderModal,
    _McpAddModal,
    _McpDeleteModal,
    _AbortAllOpsButton,
    _DiagnosticsRefreshButton,
    _build_container,
)
from bananabot.config import Endpoint, config


@pytest.fixture(autouse=True)
def clean_config(monkeypatch):
    original_chat = config.chat
    original_images = config.images
    original_embeddings = config.embeddings
    config.chat = Endpoint(engine="openai", host="localhost:1234", scheme="http", api_key="k")
    config.images = config.chat
    config.embeddings = config.chat
    yield
    config.chat = original_chat
    config.images = original_images
    config.embeddings = original_embeddings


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
    assert _TargetEditButton not in button_types
    assert _TargetResetButton not in button_types
    assert _TargetRefreshButton not in button_types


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

    await btn.callback(interaction)
    assert view.selected_target == "image"
    view.refresh.assert_called_once_with(interaction)


@pytest.mark.asyncio
async def test_target_engine_select_callback() -> None:
    """Selecting an engine from dropdown triggers switch_provider."""
    view = AdminPanelView(admin_id=1, initial_tab="providers")
    view.refresh = AsyncMock()

    interaction = MagicMock()
    interaction.response.defer = AsyncMock()
    interaction.followup.send = AsyncMock()
    interaction.client = MagicMock()

    select = _TargetEngineSelect("image")
    select._view = view
    select._values = ["inherit"]

    with patch("bananabot.router_state.switch_provider", new_callable=AsyncMock) as mock_switch:
        mock_switch.return_value = (True, "Switched successfully")
        await select.callback(interaction)

        mock_switch.assert_called_once_with(interaction.client, target="image", inherit=True)
        view.refresh.assert_called_once_with(interaction)
        assert not interaction.followup.send.called


@pytest.mark.asyncio
async def test_target_edit_modal_submission() -> None:
    """Submitting edit modal calls switch_provider with updated values."""
    view = AdminPanelView(admin_id=1, initial_tab="providers")
    view.refresh = AsyncMock()

    modal = _TargetEditModal(view, "image")
    modal.host_input._value = "http://new-image-host:8080"
    modal.key_input._value = "secret-key"
    modal.model_input._value = "flux-dev"

    interaction = MagicMock()
    interaction.response.defer = AsyncMock()
    interaction.followup.send = AsyncMock()
    interaction.client = MagicMock()

    with patch("bananabot.router_state.switch_provider", new_callable=AsyncMock) as mock_switch:
        mock_switch.return_value = (True, "Updated")
        await modal.on_submit(interaction)

        mock_switch.assert_called_once_with(
            interaction.client,
            target="image",
            host="http://new-image-host:8080",
            api_key="secret-key",
            model="flux-dev",
        )
        view.refresh.assert_called_once_with(interaction)


@pytest.mark.asyncio
async def test_target_test_button_callback() -> None:
    """Clicking test button triggers diagnostic probe and sends followup."""
    interaction = MagicMock()
    interaction.response.defer = AsyncMock()
    interaction.followup.send = AsyncMock()
    interaction.client = MagicMock()

    btn = _TargetTestButton("chat")
    with patch("bananabot.router_state.test_provider", new_callable=AsyncMock) as mock_test:
        mock_test.return_value = (True, "Connection OK")
        await btn.callback(interaction)

        mock_test.assert_called_once_with(interaction.client, target="chat")
        interaction.followup.send.assert_called_once_with("Connection OK", ephemeral=True)


@pytest.mark.asyncio
async def test_target_reset_button_callback() -> None:
    """Clicking reset button triggers reset_provider and refreshes view."""
    view = AdminPanelView(admin_id=1, initial_tab="providers")
    view.refresh = AsyncMock()
    interaction = MagicMock()
    interaction.response.defer = AsyncMock()
    interaction.followup.send = AsyncMock()
    interaction.client = MagicMock()

    btn = _TargetResetButton("image")
    btn._view = view

    with patch("bananabot.router_state.reset_provider", new_callable=AsyncMock) as mock_reset:
        mock_reset.return_value = (True, "Reverted")
        await btn.callback(interaction)

        mock_reset.assert_called_once_with(interaction.client, target="image")
        view.refresh.assert_called_once_with(interaction)


def test_backward_compatibility_aliases() -> None:
    """Legacy _Router* button aliases instantiate without error."""
    assert isinstance(_RouterEngineSelect(), _TargetEngineSelect)
    assert isinstance(_RouterEndpointButton(), _TargetEditButton)
    assert isinstance(_RouterTestButton(), _TargetTestButton)
    assert isinstance(_RouterResetButton(), _TargetResetButton)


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


@pytest.mark.asyncio
async def test_target_edit_modal_blank_and_unset() -> None:
    """TargetEditModal: blank key/model preserves existing values; 'unset' clears model."""
    view = AdminPanelView(admin_id=1, initial_tab="providers")
    view.refresh = AsyncMock()

    modal = _TargetEditModal(view, "chat")
    modal.host_input._value = "http://my-host:1234"
    modal.key_input._value = ""   # blank -> keep unchanged
    modal.model_input._value = "" # blank -> keep unchanged

    interaction = MagicMock()
    interaction.response.defer = AsyncMock()
    interaction.client = MagicMock()

    with patch("bananabot.router_state.switch_provider", new_callable=AsyncMock) as mock_switch:
        mock_switch.return_value = (True, "OK")
        await modal.on_submit(interaction)
        mock_switch.assert_called_once_with(
            interaction.client,
            target="chat",
            host="http://my-host:1234",
            api_key=None,
            model=None,
        )

    # Now with 'unset'
    modal.key_input._value = "unset"
    modal.model_input._value = "unset"
    with patch("bananabot.router_state.switch_provider", new_callable=AsyncMock) as mock_switch:
        mock_switch.return_value = (True, "OK")
        await modal.on_submit(interaction)
        mock_switch.assert_called_once_with(
            interaction.client,
            target="chat",
            host="http://my-host:1234",
            api_key="",
            model="",
        )


def test_target_engine_select_embedding_options() -> None:
    """Embedding target offers Inherit, Llama.cpp, and OpenAI options."""
    select = _TargetEngineSelect("embedding")
    values = [opt.value for opt in select.options]
    assert "inherit" in values
    assert "llamacpp" in values
    assert "openai" in values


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
    """Selecting a model triggers switch_provider with target and model."""
    view = AdminPanelView(admin_id=1, initial_tab="providers")
    view.refresh = AsyncMock()

    interaction = MagicMock()
    interaction.response.defer = AsyncMock()
    interaction.client = MagicMock()

    select = _ModelSelect("chat", ["openai/gpt-4o", "openai/gpt-4o-mini"], current_model=None)
    select._view = view
    select._values = ["openai/gpt-4o"]

    with patch("bananabot.router_state.switch_provider", new_callable=AsyncMock) as mock_switch:
        mock_switch.return_value = (True, "Switched model")
        await select.callback(interaction)

        mock_switch.assert_called_once_with(interaction.client, target="chat", model="openai/gpt-4o")
        view.refresh.assert_called_once_with(interaction)


@pytest.mark.asyncio
async def test_model_search_modal_submission() -> None:
    """Submitting custom model modal triggers switch_provider with input value."""
    view = AdminPanelView(admin_id=1, initial_tab="providers")
    view.refresh = AsyncMock()

    modal = _ModelSearchModal(view, "chat")
    modal.model_input._value = "my-custom-combo"

    interaction = MagicMock()
    interaction.response.defer = AsyncMock()
    interaction.client = MagicMock()

    with patch("bananabot.router_state.switch_provider", new_callable=AsyncMock) as mock_switch:
        mock_switch.return_value = (True, "Updated")
        await modal.on_submit(interaction)

        mock_switch.assert_called_once_with(interaction.client, target="chat", model="my-custom-combo")
        view.refresh.assert_called_once_with(interaction)


@pytest.mark.asyncio
async def test_target_refresh_button_callback() -> None:
    """Clicking refresh button invalidates cache and triggers background fetch."""
    view = AdminPanelView(admin_id=1, initial_tab="providers")
    view.refresh = AsyncMock()

    interaction = MagicMock()
    interaction.response.defer = AsyncMock()
    interaction.client = MagicMock()

    btn = _TargetRefreshButton("chat")
    btn._view = view

    with patch("bananabot.model_cache.model_cache.invalidate") as mock_inval, \
         patch("bananabot.model_cache.model_cache.get_available_models", new_callable=AsyncMock) as mock_fetch:
        await btn.callback(interaction)

        mock_inval.assert_called_once_with("chat")
        mock_fetch.assert_called_once_with("chat", client=getattr(interaction.client, "client", None), force_refresh=True)
        view.refresh.assert_called_once_with(interaction)


def test_build_container_all_five_tabs() -> None:
    """_build_container successfully builds valid containers for all 5 tabs."""
    for tab in ("providers", "features", "tools", "personas", "diagnostics"):
        c = _build_container(active_tab=tab)
        assert isinstance(c, discord.ui.Container)


@pytest.mark.asyncio
async def test_provider_select_callback() -> None:
    """Selecting a provider in _ProviderSelect updates view.selected_provider_id."""
    from bananabot.provider_manager import list_providers

    view = AdminPanelView(admin_id=1, initial_tab="providers")
    view.refresh = AsyncMock()

    providers = list_providers()
    select = _ProviderSelect("chat", providers, selected_id="omniroute_local")
    select._view = view
    select._values = ["lms_local"]

    interaction = MagicMock()
    await select.callback(interaction)

    assert view.selected_provider_id == "lms_local"
    view.refresh.assert_called_once_with(interaction)


@pytest.mark.asyncio
async def test_provider_activate_button_callback() -> None:
    """Clicking activate button assigns provider to target and switches provider."""
    view = AdminPanelView(admin_id=1, initial_tab="providers")
    view.refresh = AsyncMock()

    btn = _ProviderActivateButton("chat", "lms_local", is_active=False)
    btn._view = view

    interaction = MagicMock()
    interaction.response.defer = AsyncMock()
    interaction.client = MagicMock()

    with patch("bananabot.router_state.switch_provider", new_callable=AsyncMock) as mock_switch, \
         patch("bananabot.provider_manager.set_active_provider_for_target") as mock_set:
        await btn.callback(interaction)

        mock_set.assert_called_once_with("chat", "lms_local")
        assert mock_switch.called
        view.refresh.assert_called_once_with(interaction)


@pytest.mark.asyncio
async def test_provider_modal_submission() -> None:
    """Submitting _ProviderModal saves custom provider and updates selected_provider_id."""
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

    with patch("bananabot.provider_manager.save_custom_provider") as mock_save:
        mock_prov = MagicMock()
        mock_prov.id = "my_gpu_box"
        mock_save.return_value = mock_prov

        await modal.on_submit(interaction)

        mock_save.assert_called_once_with(
            id="my_gpu_box",
            name="Super GPU",
            engine="openai",
            host="http://192.168.1.100:8000",
            api_key="secret123",
            icon="⚡",
        )
        assert view.selected_provider_id == "my_gpu_box"
        view.refresh.assert_called_once_with(interaction)


@pytest.mark.asyncio
async def test_provider_delete_button_callback() -> None:
    """Clicking delete button removes custom provider and refreshes."""
    view = AdminPanelView(admin_id=1, initial_tab="providers")
    view.refresh = AsyncMock()
    view.selected_provider_id = "custom_pod"

    btn = _ProviderDeleteButton("custom_pod", disabled=False)
    btn._view = view

    interaction = MagicMock()
    with patch("bananabot.provider_manager.delete_custom_provider") as mock_del:
        await btn.callback(interaction)

        mock_del.assert_called_once_with("custom_pod")
        assert view.selected_provider_id is None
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

    with patch("bananabot.mcp_client.add_or_update_mcp_server", new_callable=AsyncMock) as mock_add:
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

    with patch("bananabot.mcp_client.add_or_update_mcp_server", new_callable=AsyncMock) as mock_add:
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


def test_gateway_dashboard_header_gating() -> None:
    """'Gateway Dashboard' only displays when active target is a gateway router."""
    from bananabot.admin_panel import _build_container

    # 1. Non-router provider (e.g. openai): dashboard link must be absent
    with patch("bananabot.router_state.get_provider_info") as mock_info, \
         patch("bananabot.provider_manager.list_providers", return_value=[]), \
         patch("bananabot.provider_manager.get_active_provider_for_target") as mock_active:
        mock_active.return_value = MagicMock(id="openai", is_builtin=True, engine="openai")
        mock_info.return_value = {
            "is_inherited": False,
            "engine": "openai",
            "dashboard_url": "http://localhost:20129",  # even if stale URL is present
        }
        container = _build_container("providers", "chat")
        text_displays = [item.content for item in container.children if isinstance(item, discord.ui.TextDisplay)]
        header_text = text_displays[1] if len(text_displays) > 1 else ""
        assert "Gateway Dashboard" not in header_text

        # 2. Gateway router provider (omniroute): dashboard link must be present
        mock_active.return_value = MagicMock(id="omniroute", is_builtin=True, engine="omniroute")
        mock_info.return_value = {
            "is_inherited": False,
            "engine": "omniroute",
            "dashboard_url": "http://localhost:20129",
        }
        container_router = _build_container("providers", "chat")
        text_displays_router = [item.content for item in container_router.children if isinstance(item, discord.ui.TextDisplay)]
        header_text_router = text_displays_router[1] if len(text_displays_router) > 1 else ""
        assert "Gateway Dashboard" in header_text_router




