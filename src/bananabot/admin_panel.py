"""
admin_panel.py — the interactive replacement for /admin set, /admin mcp set,
and /admin tools set.

Built on Components V2 (discord.ui.LayoutView/Container) rather than an
embed + a View: a classic embed is pure text and a View's buttons/selects
always render as a separate block below the whole embed, so making each half
self-explanatory on its own meant writing every piece of state twice — once
in an embed field, once on the control that changes it. Everything here
carries its own state instead: the three toggles are one row of buttons
whose own label and color say what they're set to, the tool-family/MCP
selects show their state as pre-checked options, and the settings modals
prefill each field with its current value — nothing is printed twice.

One view, rebuilt fresh after every interaction — the container is just a
render of whatever footer_state / banter_state / lockdown_state /
tools.families / mcp_client / runtime_settings currently hold, never state
carried on the view itself. That way the panel can't drift from what a
second open panel, or a concurrent request, changed underneath it.

Ephemeral and admin-gated: interaction_check refuses anyone but the admin
who opened it, the same rule every /admin command already enforces.
"""
from __future__ import annotations

import discord

from bananabot import runtime_settings
from bananabot.helpers import BOT_IDENTITY_COLOR
from bananabot.log import get_logger

log = get_logger(__name__)

PANEL_TIMEOUT = 600.0  # 10 idle minutes — long enough for one admin session
# Same value as every other bot-identity embed (see helpers.py's "Embed
# conventions" section) — Components V2's accent_colour instead of a classic
# Embed's color=, but the same idea.
ACCENT_COLOUR = discord.Colour(BOT_IDENTITY_COLOR)


class _TabButton(discord.ui.Button):
    def __init__(self, tab_name: str, label: str, active: bool = False) -> None:
        self.tab_name = tab_name
        style = discord.ButtonStyle.primary if active else discord.ButtonStyle.secondary
        super().__init__(label=label, style=style)

    async def callback(self, interaction: discord.Interaction) -> None:
        view: AdminPanelView = self.view  # type: ignore[assignment]
        view.active_tab = self.tab_name
        await view.refresh(interaction)


class _TargetSelectButton(discord.ui.Button):
    def __init__(self, target: str, label: str, active: bool = False) -> None:
        self.target = target
        style = discord.ButtonStyle.success if active else discord.ButtonStyle.secondary
        super().__init__(label=label, style=style)

    async def callback(self, interaction: discord.Interaction) -> None:
        view: AdminPanelView = self.view  # type: ignore[assignment]
        view.selected_target = self.target
        await view.refresh(interaction)


def _build_container(
    active_tab: str = "providers",
    selected_target: str = "chat",
    selected_persona: str | None = None,
    channel_id: int | None = None,
) -> discord.ui.Container:
    from bananabot.tools import TOOL_FAMILIES
    from bananabot.mcp_client import list_mcp_servers

    container = discord.ui.Container(accent_colour=ACCENT_COLOUR)
    container.add_item(discord.ui.TextDisplay("## 🍌 BananaBot — Admin Panel"))
    container.add_item(discord.ui.Separator())

    # Top navigation tabs
    container.add_item(
        discord.ui.ActionRow(
            _TabButton("providers", "⚡ Providers & Generation", active=(active_tab == "providers")),
            _TabButton("tools", "🎛️ Features & Tools", active=(active_tab == "tools")),
            _TabButton("personas", "🎭 Personas", active=(active_tab == "personas")),
        )
    )
    container.add_item(discord.ui.Separator())

    if active_tab == "providers":
        # Target selector buttons
        container.add_item(
            discord.ui.ActionRow(
                _TargetSelectButton("chat", "💬 Chat", active=(selected_target == "chat")),
                _TargetSelectButton("image", "🎨 Images", active=(selected_target == "image")),
                _TargetSelectButton("embedding", "🧠 Embeddings", active=(selected_target == "embedding")),
            )
        )

        from bananabot.router_state import get_provider_info
        info = get_provider_info(selected_target)

        target_title = {
            "chat": "💬 Chat & Reasoning",
            "image": "🎨 Image Generation",
            "embedding": "🧠 Embeddings & RAG",
        }.get(selected_target, selected_target.title())

        mode_badge = "🟢 Dedicated Endpoint" if not info["is_inherited"] else "🔗 Inheriting from Chat (Zero-Config)"
        dashboard_str = f" · [Dashboard]({info['dashboard_url']})" if info.get("dashboard_url") else ""

        container.add_item(
            discord.ui.TextDisplay(
                f"**{target_title}** ({mode_badge})\n"
                f"• **Engine / Provider:** `{info['engine'].upper()}` — {info['describe']}{dashboard_str}\n"
                f"• **Endpoint URL:** `{info['base_url']}`\n"
                f"• **Active Model:** `{info['model']}`"
            )
        )

        container.add_item(discord.ui.ActionRow(_TargetEngineSelect(selected_target)))
        container.add_item(
            discord.ui.ActionRow(
                _TargetEditButton(selected_target),
                _TargetTestButton(selected_target),
                _TargetResetButton(selected_target),
            )
        )

        container.add_item(discord.ui.Separator())

        chat_info = get_provider_info("chat")
        img_info = get_provider_info("image")
        emb_info = get_provider_info("embedding")
        img_label = "Inherited" if img_info["is_inherited"] else img_info["engine"].upper()
        emb_label = "Inherited" if emb_info["is_inherited"] else emb_info["engine"].upper()

        container.add_item(
            discord.ui.TextDisplay(
                f"-# **All Services:** 💬 Chat: `{chat_info['engine'].upper()} ({chat_info['model']})` · "
                f"🎨 Images: `{img_label} ({img_info['model']})` · "
                f"🧠 Embeddings: `{emb_label} ({emb_info['model']})`"
            )
        )

    elif active_tab == "personas":
        from bananabot.persona_manager import (
            DEFAULT_PERSONA,
            get_channel_persona_id,
            get_global_default_persona_id,
            get_persona,
            list_personas,
        )

        all_personas = list_personas()
        global_default_id = get_global_default_persona_id()
        global_default = get_persona(global_default_id) or DEFAULT_PERSONA

        channel_persona = None
        if channel_id:
            ch_pid = get_channel_persona_id(channel_id)
            if ch_pid:
                channel_persona = get_persona(ch_pid)

        # Resolve selected persona
        if not selected_persona or get_persona(selected_persona) is None:
            selected_persona = channel_persona.id if channel_persona else global_default_id

        current = get_persona(selected_persona) or DEFAULT_PERSONA

        channel_str = (
            f"**Bound ({channel_persona.display_label})**"
            if channel_persona
            else "*Inheriting Global Default*"
        )
        channel_header = f"• **This Channel:** {channel_str}\n" if channel_id else ""
        container.add_item(
            discord.ui.TextDisplay(
                f"### 🎭 Persona Manager\n"
                f"• **Global Default:** {global_default.display_label} (`{global_default.id}`)\n"
                f"{channel_header}"
                f"Choose a persona below to preview, configure bindings, or edit."
            )
        )

        container.add_item(
            discord.ui.ActionRow(_PersonaSelect(all_personas, current.id))
        )

        badge = "🔒 Built-in" if current.is_builtin else "✏️ Custom"
        is_global = "⭐ Global Default" if current.id == global_default_id else ""
        is_channel = (
            "📍 Bound to Channel"
            if channel_persona and current.id == channel_persona.id
            else ""
        )
        status_tags = " · ".join(filter(None, [badge, is_global, is_channel]))

        prompt_snippet = current.system_prompt.strip()
        if len(prompt_snippet) > 600:
            prompt_snippet = prompt_snippet[:597] + "..."

        container.add_item(
            discord.ui.TextDisplay(
                f"**{current.icon} {current.name}** (`{current.id}`) — *{status_tags}*\n"
                f"{current.description}\n\n"
                f"```yaml\n# System Prompt\n{prompt_snippet}\n```"
            )
        )

        binding_buttons: list[discord.ui.Item] = [
            _PersonaSetGlobalButton(current.id, is_active=(current.id == global_default_id)),
            _PersonaBindChannelButton(
                current.id,
                channel_id=channel_id,
                is_bound=(channel_persona is not None and channel_persona.id == current.id),
            ),
        ]
        if (
            channel_persona is not None
            and current.id != channel_persona.id
            and channel_id is not None
        ):
            binding_buttons.append(_PersonaClearChannelButton(channel_id=channel_id))

        container.add_item(discord.ui.ActionRow(*binding_buttons))

        container.add_item(
            discord.ui.ActionRow(
                _PersonaCreateButton(),
                _PersonaEditButton(current.id, disabled=current.is_builtin),
                _PersonaDeleteButton(current.id, disabled=current.is_builtin),
            )
        )

        container.add_item(discord.ui.Separator())

    else:
        # Features & Tools tab
        container.add_item(discord.ui.TextDisplay("**Toggles**"))
        container.add_item(
            discord.ui.ActionRow(
                _ToggleButton("footer"),
                _ToggleButton("banter"),
                _ToggleButton("lockdown"),
                _ToggleButton("thinking"),
            )
        )
        container.add_item(
            discord.ui.ActionRow(
                _ToggleButton("mermaid"), _ToggleButton("math"), _ToggleButton("table")
            )
        )
        container.add_item(discord.ui.Separator())
        container.add_item(discord.ui.TextDisplay("**Discussion traces**"))
        container.add_item(
            discord.ui.ActionRow(
                _ToggleButton("show_artifacts"),
                _ToggleButton("show_tools"),
                _ToggleButton("show_thinking"),
            )
        )

        container.add_item(discord.ui.Separator())
        container.add_item(discord.ui.TextDisplay("**Tool families**"))
        container.add_item(discord.ui.ActionRow(_FamilySelect(TOOL_FAMILIES)))

        servers = list_mcp_servers()
        if servers:
            container.add_item(discord.ui.Separator())
            container.add_item(discord.ui.TextDisplay("**MCP servers**"))
            container.add_item(discord.ui.ActionRow(_McpSelect(servers)))

        container.add_item(discord.ui.Separator())
        container.add_item(discord.ui.TextDisplay("**Settings**"))
        container.add_item(
            discord.ui.ActionRow(
                _SettingsButton(
                    "Timeouts & limits",
                    [
                        "stream_idle_timeout_seconds",
                        "tool_timeout_seconds",
                        "rate_limit_requests",
                        "rate_limit_window_seconds",
                        "context_length",
                    ],
                ),
                _SettingsButton(
                    "Behaviour",
                    [
                        "squeeze_code_chars",
                        "scrollback_blob_messages",
                        "banter_chance",
                        "banter_min_messages",
                        "banter_cooldown_seconds",
                    ],
                ),
            )
        )

    container.add_item(
        discord.ui.TextDisplay(
            "-# Only you can see or use this panel · times out after 10 idle minutes"
        )
    )
    return container


class AdminPanelView(discord.ui.LayoutView):
    def __init__(
        self,
        admin_id: int,
        initial_tab: str = "providers",
        channel_id: int | None = None,
    ):
        super().__init__(timeout=PANEL_TIMEOUT)
        self.admin_id = admin_id
        self.active_tab = initial_tab
        self.selected_target = "chat"
        self.selected_persona: str | None = None
        self.channel_id = channel_id
        self.message: discord.Message | discord.InteractionMessage | None = None
        self.add_item(
            _build_container(
                self.active_tab,
                self.selected_target,
                self.selected_persona,
                self.channel_id,
            )
        )

    async def interaction_check(self, interaction: discord.Interaction) -> bool:
        if interaction.user.id != self.admin_id:
            await interaction.response.send_message("🚫 This panel isn't yours.", ephemeral=True)
            return False
        return True

    async def on_timeout(self) -> None:
        for item in self.walk_children():
            if hasattr(item, "disabled"):
                item.disabled = True
        if self.message is not None:
            try:
                await self.message.edit(view=self)
            except discord.HTTPException:
                pass

    async def refresh(self, interaction: discord.Interaction) -> None:
        self.clear_items()
        self.add_item(
            _build_container(
                self.active_tab,
                self.selected_target,
                self.selected_persona,
                self.channel_id,
            )
        )
        if interaction.response.is_done():
            await interaction.edit_original_response(view=self)
        else:
            await interaction.response.edit_message(view=self)


class _ToggleButton(discord.ui.Button):
    """Label spells out the state (color alone isn't reliably readable — not
    every client renders button colors distinctly), the same way for all
    three: lit (success) when on, secondary when off. Lockdown is the one
    exception, danger rather than success when engaged, since that state is
    the one worth a second glance rather than a reassuring green."""

    def __init__(self, setting: str):
        self.setting = setting
        label, style = self._state()
        super().__init__(label=label, style=style)

    def _state(self) -> tuple[str, discord.ButtonStyle]:
        if self.setting == "footer":
            from bananabot.footer_state import is_footer_enabled

            on = is_footer_enabled()
            return (
                f"Footer: {'On' if on else 'Off'}",
                discord.ButtonStyle.success if on else discord.ButtonStyle.secondary,
            )
        if self.setting == "banter":
            from bananabot.banter_state import is_banter_enabled

            on = is_banter_enabled()
            return (
                f"Banter: {'On' if on else 'Off'}",
                discord.ButtonStyle.success if on else discord.ButtonStyle.secondary,
            )
        if self.setting == "mermaid":
            from bananabot.render_state import is_mermaid_text_enabled

            on = is_mermaid_text_enabled()
            return (
                f"Mermaid text: {'On' if on else 'Off'}",
                discord.ButtonStyle.success if on else discord.ButtonStyle.secondary,
            )
        if self.setting == "math":
            from bananabot.render_state import is_math_text_enabled

            on = is_math_text_enabled()
            return (
                f"Math text: {'On' if on else 'Off'}",
                discord.ButtonStyle.success if on else discord.ButtonStyle.secondary,
            )
        if self.setting == "table":
            from bananabot.render_state import is_table_text_enabled

            on = is_table_text_enabled()
            return (
                f"Table text: {'On' if on else 'Off'}",
                discord.ButtonStyle.success if on else discord.ButtonStyle.secondary,
            )
        if self.setting == "show_artifacts":
            from bananabot.discussion_state import is_show_artifacts_enabled

            on = is_show_artifacts_enabled()
            return (
                f"Artifacts: {'On' if on else 'Off'}",
                discord.ButtonStyle.success if on else discord.ButtonStyle.secondary,
            )
        if self.setting == "show_tools":
            from bananabot.discussion_state import is_show_tools_enabled

            on = is_show_tools_enabled()
            return (
                f"Tools: {'On' if on else 'Off'}",
                discord.ButtonStyle.success if on else discord.ButtonStyle.secondary,
            )
        if self.setting == "thinking":
            from bananabot.thinking_state import get_thinking_mode

            mode = get_thinking_mode()
            if mode == "on":
                return "Thinking: On", discord.ButtonStyle.success
            if mode == "off":
                return "Thinking: Off", discord.ButtonStyle.danger
            return "Thinking: Auto", discord.ButtonStyle.secondary
        if self.setting == "show_thinking":
            from bananabot.discussion_state import is_show_thinking_enabled

            on = is_show_thinking_enabled()
            return (
                f"Thinking trace: {'On' if on else 'Off'}",
                discord.ButtonStyle.success if on else discord.ButtonStyle.secondary,
            )
        from bananabot.lockdown_state import is_locked

        locked = is_locked()
        return (
            f"Lockdown: {'Engaged' if locked else 'Lifted'}",
            discord.ButtonStyle.danger if locked else discord.ButtonStyle.secondary,
        )

    async def callback(self, interaction: discord.Interaction) -> None:
        view: AdminPanelView = self.view  # type: ignore[assignment]

        if self.setting == "footer":
            from bananabot.footer_state import is_footer_enabled, set_footer_enabled

            set_footer_enabled(not is_footer_enabled())
            log.info(f"📝 Admin {interaction.user} toggled the attribution footer via panel.")
        elif self.setting == "banter":
            from bananabot.banter_state import is_banter_enabled, set_banter_enabled

            set_banter_enabled(not is_banter_enabled())
            log.info(f"🎭 Admin {interaction.user} toggled random pop-ins via panel.")
        elif self.setting == "mermaid":
            from bananabot.render_state import (
                is_mermaid_text_enabled,
                set_mermaid_text_enabled,
            )

            set_mermaid_text_enabled(not is_mermaid_text_enabled())
            log.info(f"📊 Admin {interaction.user} toggled mermaid text via panel.")
        elif self.setting == "math":
            from bananabot.render_state import (
                is_math_text_enabled,
                set_math_text_enabled,
            )

            set_math_text_enabled(not is_math_text_enabled())
            log.info(f"🧮 Admin {interaction.user} toggled math text via panel.")
        elif self.setting == "table":
            from bananabot.render_state import (
                is_table_text_enabled,
                set_table_text_enabled,
            )

            set_table_text_enabled(not is_table_text_enabled())
            log.info(f"📋 Admin {interaction.user} toggled table text via panel.")
        elif self.setting == "show_artifacts":
            from bananabot.discussion_state import (
                is_show_artifacts_enabled,
                set_show_artifacts_enabled,
            )

            set_show_artifacts_enabled(not is_show_artifacts_enabled())
            log.info(f"💭 Admin {interaction.user} toggled discussion artifacts via panel.")
        elif self.setting == "show_tools":
            from bananabot.discussion_state import (
                is_show_tools_enabled,
                set_show_tools_enabled,
            )

            set_show_tools_enabled(not is_show_tools_enabled())
            log.info(f"🔧 Admin {interaction.user} toggled discussion tools via panel.")
        elif self.setting == "show_thinking":
            from bananabot.discussion_state import (
                is_show_thinking_enabled,
                set_show_thinking_enabled,
            )

            set_show_thinking_enabled(not is_show_thinking_enabled())
            log.info(f"🧠 Admin {interaction.user} toggled discussion thinking trace via panel.")
        elif self.setting == "thinking":
            from bananabot.thinking_state import cycle_thinking_mode

            new_mode = cycle_thinking_mode()
            log.info(f"🧠 Admin {interaction.user} cycled thinking generation to '{new_mode}' via panel.")
        else:
            await self._toggle_lockdown(interaction)

        await view.refresh(interaction)

    async def _toggle_lockdown(self, interaction: discord.Interaction) -> None:
        from bananabot.lockdown_state import is_locked, set_locked

        if is_locked():
            set_locked(False)
            log.info(f"🔓 Admin {interaction.user} lifted lockdown via panel.")
            return

        # Engaging has to act on in-flight state too — walk active_ops the
        # same way /ftg cancels a single one — which can take a moment, so
        # defer first rather than risk the interaction expiring unanswered.
        await interaction.response.defer()

        from bananabot.generation import active_ops

        set_locked(True)

        cancelled = 0
        for op in list(active_ops.values()):
            op.aborted_by_id = interaction.user.id
            op.aborted_by_name = interaction.user.display_name
            if op.stream:
                try:
                    await op.stream.cancel()
                except Exception:
                    pass
            elif op.task:
                op.task.cancel()
            cancelled += 1

        log.info(
            f"🔒 Admin {interaction.user} engaged lockdown via panel, "
            f"cancelling {cancelled} operation(s)."
        )


class _FamilySelect(discord.ui.Select):
    def __init__(self, families: dict):
        from bananabot.tools.families import list_families

        infos = list_families(families)
        super().__init__(
            placeholder="Select the enabled families",
            min_values=0,
            max_values=len(infos),
            options=[
                discord.SelectOption(
                    label=f"{f.name} ({f.tool_count})", value=f.name, default=f.enabled
                )
                for f in infos
            ],
        )

    async def callback(self, interaction: discord.Interaction) -> None:
        from bananabot.tools import TOOL_FAMILIES
        from bananabot.tools.families import set_family_enabled

        selected = set(self.values)
        for name in TOOL_FAMILIES:
            set_family_enabled(name, name in selected)

        log.info(f"🧰 Admin {interaction.user} set tool families via panel: {sorted(selected)}")
        view: AdminPanelView = self.view  # type: ignore[assignment]
        await view.refresh(interaction)


class _McpSelect(discord.ui.Select):
    def __init__(self, servers: list):
        super().__init__(
            placeholder="Select the servers enabled by default",
            min_values=0,
            max_values=len(servers),
            options=[
                discord.SelectOption(
                    label=f"{s.name}{' (admin-only)' if s.admin_only else ''} ({s.tool_count})",
                    value=s.name,
                    default=s.enabled,
                )
                for s in servers
            ],
        )

    async def callback(self, interaction: discord.Interaction) -> None:
        from bananabot.mcp_client import list_mcp_servers, set_mcp_server_enabled

        selected = set(self.values)
        for s in list_mcp_servers():
            set_mcp_server_enabled(s.name, s.name in selected)

        log.info(f"🔌 Admin {interaction.user} set MCP servers via panel: {sorted(selected)}")
        view: AdminPanelView = self.view  # type: ignore[assignment]
        await view.refresh(interaction)


class _SettingsButton(discord.ui.Button):
    def __init__(self, label: str, keys: list[str]):
        super().__init__(label=label, style=discord.ButtonStyle.primary)
        self.keys = keys

    async def callback(self, interaction: discord.Interaction) -> None:
        await interaction.response.send_modal(_SettingsModal(self.keys, self.view))  # type: ignore[arg-type]


class _SettingsModal(discord.ui.Modal):
    def __init__(self, keys: list[str], panel_view: AdminPanelView):
        super().__init__(title="Edit settings")
        self.keys = keys
        self.panel_view = panel_view
        self.inputs: dict[str, discord.ui.TextInput] = {}
        for key in keys:
            setting = runtime_settings.SETTINGS[key]
            field = discord.ui.TextInput(
                label=setting.label,
                default=str(runtime_settings.current(key)),
                required=True,
                max_length=20,
            )
            self.inputs[key] = field
            self.add_item(field)

    async def on_submit(self, interaction: discord.Interaction) -> None:
        errors = [
            err
            for key, field in self.inputs.items()
            if (err := runtime_settings.set_setting(key, field.value.strip()))
        ]

        if errors:
            await interaction.response.send_message(
                "\n".join(f"⚠️ {e}" for e in errors), ephemeral=True
            )
            return

        await self.panel_view.refresh(interaction)


class _TargetEngineSelect(discord.ui.Select):
    def __init__(self, target: str) -> None:
        self.target = target
        from bananabot.config import config
        from bananabot.router_state import is_target_inherited

        options: list[discord.SelectOption] = []
        if target == "chat":
            current_engine = config.chat.engine.lower()
            options = [
                discord.SelectOption(
                    label="OmniRoute Gateway (:20128)",
                    value="omniroute",
                    description="AI gateway with RTK, auto-fallback, and combos",
                    default=(current_engine == "omniroute"),
                ),
                discord.SelectOption(
                    label="9Router Gateway (:20128)",
                    value="9router",
                    description="Legacy 9Router AI gateway",
                    default=(current_engine in ("9router", "ninerouter")),
                ),
                discord.SelectOption(
                    label="OpenAI-compatible REST",
                    value="openai",
                    description="LM Studio, Ollama, vLLM, llama.cpp, etc.",
                    default=(current_engine == "openai"),
                ),
                discord.SelectOption(
                    label="Anthropic Claude",
                    value="anthropic",
                    description="Anthropic Messages API",
                    default=(current_engine == "anthropic"),
                ),
                discord.SelectOption(
                    label="Ollama (Local :11434)",
                    value="ollama",
                    description="Local Ollama instance",
                    default=(current_engine == "ollama"),
                ),
                discord.SelectOption(
                    label="GPT4Free / g4f (:1337)",
                    value="g4f",
                    description="Local g4f proxy container",
                    default=(current_engine == "g4f"),
                ),
            ]
        elif target == "image":
            inherited = is_target_inherited("image")
            current_engine = config.images.engine.lower()
            options = [
                discord.SelectOption(
                    label="Inherit from Chat",
                    value="inherit",
                    description="Use same server and credentials as Chat & Reasoning",
                    default=inherited,
                ),
                discord.SelectOption(
                    label="OpenAI-compatible Images",
                    value="openai",
                    description="Dedicated DALL-E or local /v1/images endpoint",
                    default=(not inherited and current_engine == "openai"),
                ),
            ]
        elif target == "embedding":
            inherited = is_target_inherited("embedding")
            current_engine = config.embeddings.engine.lower()
            options = [
                discord.SelectOption(
                    label="Inherit from Chat",
                    value="inherit",
                    description="Use same server as Chat (/v1/embeddings)",
                    default=inherited,
                ),
                discord.SelectOption(
                    label="OpenAI-compatible Embeddings",
                    value="openai",
                    description="Dedicated embedding server (TEI, Ollama, OpenAI)",
                    default=(not inherited and current_engine == "openai"),
                ),
            ]
        super().__init__(
            placeholder=f"Select provider engine / mode for {target.title()}...",
            min_values=1,
            max_values=1,
            options=options,
        )

    async def callback(self, interaction: discord.Interaction) -> None:
        from bananabot.router_state import switch_provider

        selected = self.values[0]
        await interaction.response.defer()
        if selected == "inherit":
            success, msg = await switch_provider(interaction.client, target=self.target, inherit=True)
        else:
            success, msg = await switch_provider(interaction.client, target=self.target, engine_name=selected)

        view: AdminPanelView = self.view  # type: ignore[assignment]
        await view.refresh(interaction)
        icon = "🔀" if success else "⚠️"
        await interaction.followup.send(f"{icon} {msg}", ephemeral=True)


class _TargetEditModal(discord.ui.Modal):
    def __init__(self, panel_view: AdminPanelView, target: str) -> None:
        super().__init__(title=f"Edit {target.title()} Provider")
        self.panel_view = panel_view
        self.target = target

        from bananabot.config import config
        from bananabot.engines import engine

        if target == "chat":
            current_host = config.chat.root_url
            current_key = config.chat.api_key
            current_model = engine.slots["chat"].active or config.model or ""
        elif target == "image":
            current_host = config.images.root_url
            current_key = config.images.api_key
            current_model = (
                engine.slots["image"].active
                if "image" in engine.slots and engine.slots["image"].active
                else (config.images.model or "")
            )
        else:
            current_host = config.embeddings.root_url
            current_key = config.embeddings.api_key
            current_model = config.embedding_model or ""

        self.host_input = discord.ui.TextInput(
            label="Host or Base URL",
            default=current_host,
            placeholder="e.g. http://localhost:20128 or localhost:1234",
            required=True,
            max_length=120,
        )
        self.key_input = discord.ui.TextInput(
            label="API Key / Token",
            default=current_key,
            placeholder="Bearer token or placeholder key (optional)",
            required=False,
            max_length=150,
        )
        self.model_input = discord.ui.TextInput(
            label="Active Model / Route",
            default=current_model,
            placeholder="Model identifier (e.g. gpt-4o, flux-schnell, bge-m3)",
            required=False,
            max_length=150,
        )
        self.add_item(self.host_input)
        self.add_item(self.key_input)
        self.add_item(self.model_input)

    async def on_submit(self, interaction: discord.Interaction) -> None:
        from bananabot.router_state import switch_provider

        await interaction.response.defer()
        host_val = self.host_input.value.strip()
        key_val = self.key_input.value.strip() if self.key_input.value else None
        model_val = self.model_input.value.strip() if self.model_input.value else None

        success, msg = await switch_provider(
            interaction.client,
            target=self.target,
            host=host_val,
            api_key=key_val,
            model=model_val,
        )
        await self.panel_view.refresh(interaction)
        icon = "🔀" if success else "⚠️"
        await interaction.followup.send(f"{icon} {msg}", ephemeral=True)


class _TargetEditButton(discord.ui.Button):
    def __init__(self, target: str) -> None:
        self.target = target
        super().__init__(label="Edit Endpoint & Model", style=discord.ButtonStyle.primary)

    async def callback(self, interaction: discord.Interaction) -> None:
        await interaction.response.send_modal(_TargetEditModal(self.view, self.target))  # type: ignore[arg-type]


class _TargetTestButton(discord.ui.Button):
    def __init__(self, target: str) -> None:
        self.target = target
        super().__init__(label="Test Connection", style=discord.ButtonStyle.secondary)

    async def callback(self, interaction: discord.Interaction) -> None:
        from bananabot.router_state import test_provider

        await interaction.response.defer(ephemeral=True)
        ok, msg = await test_provider(interaction.client, target=self.target)
        await interaction.followup.send(msg, ephemeral=True)


class _TargetResetButton(discord.ui.Button):
    def __init__(self, target: str) -> None:
        self.target = target
        label = "Reset to Default" if target != "chat" else "Reset to .env"
        super().__init__(label=label, style=discord.ButtonStyle.secondary)

    async def callback(self, interaction: discord.Interaction) -> None:
        from bananabot.router_state import reset_provider

        await interaction.response.defer()
        success, msg = await reset_provider(interaction.client, target=self.target)
        view: AdminPanelView = self.view  # type: ignore[assignment]
        await view.refresh(interaction)
        icon = "🔄" if success else "⚠️"
        await interaction.followup.send(f"{icon} {msg}", ephemeral=True)


# Backward compatibility aliases
_RouterEngineSelect = lambda: _TargetEngineSelect("chat")  # noqa: E731
_RouterEndpointButton = lambda: _TargetEditButton("chat")  # noqa: E731
_RouterTestButton = lambda: _TargetTestButton("chat")  # noqa: E731
_RouterResetButton = lambda: _TargetResetButton("chat")  # noqa: E731


class _PersonaSelect(discord.ui.Select):
    def __init__(self, personas: list[Persona], selected_id: str) -> None:
        options = []
        for p in personas:
            desc = p.description[:100] if p.description else None
            options.append(
                discord.SelectOption(
                    label=f"{p.icon} {p.name}"[:100],
                    value=p.id,
                    description=desc,
                    default=(p.id == selected_id),
                )
            )
        super().__init__(
            placeholder="Select a persona to preview or configure...",
            min_values=1,
            max_values=1,
            options=options,
        )

    async def callback(self, interaction: discord.Interaction) -> None:
        view: AdminPanelView = self.view  # type: ignore[assignment]
        view.selected_persona = self.values[0]
        await view.refresh(interaction)


class _PersonaSetGlobalButton(discord.ui.Button):
    def __init__(self, persona_id: str, is_active: bool = False) -> None:
        self.persona_id = persona_id
        label = "⭐ Active Global Default" if is_active else "Set as Global Default"
        style = discord.ButtonStyle.success if is_active else discord.ButtonStyle.secondary
        super().__init__(label=label, style=style, disabled=is_active)

    async def callback(self, interaction: discord.Interaction) -> None:
        from bananabot.persona_manager import set_global_default_persona

        view: AdminPanelView = self.view  # type: ignore[assignment]
        set_global_default_persona(self.persona_id)
        await view.refresh(interaction)


class _PersonaBindChannelButton(discord.ui.Button):
    def __init__(
        self,
        persona_id: str,
        channel_id: int | None = None,
        is_bound: bool = False,
    ) -> None:
        self.persona_id = persona_id
        self.channel_id = channel_id
        self.is_bound = is_bound

        if channel_id is None:
            label = "📍 Bind to Channel"
            disabled = True
            style = discord.ButtonStyle.secondary
        elif is_bound:
            label = "📍 Unbind from Channel"
            disabled = False
            style = discord.ButtonStyle.danger
        else:
            label = "📍 Bind to Current Channel"
            disabled = False
            style = discord.ButtonStyle.secondary

        super().__init__(label=label, style=style, disabled=disabled)

    async def callback(self, interaction: discord.Interaction) -> None:
        from bananabot.persona_manager import set_channel_persona

        view: AdminPanelView = self.view  # type: ignore[assignment]
        if self.channel_id is not None:
            if self.is_bound:
                set_channel_persona(self.channel_id, None)
            else:
                set_channel_persona(self.channel_id, self.persona_id)
        await view.refresh(interaction)


class _PersonaClearChannelButton(discord.ui.Button):
    def __init__(self, channel_id: int) -> None:
        self.channel_id = channel_id
        super().__init__(
            label="❌ Clear Channel Override",
            style=discord.ButtonStyle.secondary,
        )

    async def callback(self, interaction: discord.Interaction) -> None:
        from bananabot.persona_manager import set_channel_persona

        view: AdminPanelView = self.view  # type: ignore[assignment]
        set_channel_persona(self.channel_id, None)
        await view.refresh(interaction)


class _PersonaCreateButton(discord.ui.Button):
    def __init__(self) -> None:
        super().__init__(label="➕ New Persona", style=discord.ButtonStyle.success)

    async def callback(self, interaction: discord.Interaction) -> None:
        view: AdminPanelView = self.view  # type: ignore[assignment]
        await interaction.response.send_modal(_PersonaModal(panel_view=view, persona=None))


class _PersonaEditButton(discord.ui.Button):
    def __init__(self, persona_id: str, disabled: bool = False) -> None:
        self.persona_id = persona_id
        super().__init__(
            label="✏️ Edit Persona",
            style=discord.ButtonStyle.primary,
            disabled=disabled,
        )

    async def callback(self, interaction: discord.Interaction) -> None:
        from bananabot.persona_manager import get_persona

        view: AdminPanelView = self.view  # type: ignore[assignment]
        persona = get_persona(self.persona_id)
        if not persona:
            await interaction.response.send_message("⚠️ Persona not found.", ephemeral=True)
            return
        await interaction.response.send_modal(_PersonaModal(panel_view=view, persona=persona))


class _PersonaDeleteButton(discord.ui.Button):
    def __init__(self, persona_id: str, disabled: bool = False) -> None:
        self.persona_id = persona_id
        super().__init__(
            label="🗑️ Delete",
            style=discord.ButtonStyle.danger,
            disabled=disabled,
        )

    async def callback(self, interaction: discord.Interaction) -> None:
        from bananabot.persona_manager import delete_custom_persona

        view: AdminPanelView = self.view  # type: ignore[assignment]
        try:
            delete_custom_persona(self.persona_id)
            view.selected_persona = None
            await view.refresh(interaction)
        except Exception as exc:
            await interaction.response.send_message(f"⚠️ Error deleting persona: {exc}", ephemeral=True)


class _PersonaModal(discord.ui.Modal):
    def __init__(
        self,
        panel_view: AdminPanelView,
        persona: Persona | None = None,
    ) -> None:
        title = "Edit Persona" if persona else "Create New Persona"
        super().__init__(title=title)
        self.panel_view = panel_view
        self.original_id = persona.id if persona else None

        self.slug_input = discord.ui.TextInput(
            label="ID / Slug (a-z, 0-9, _, -)",
            default=persona.id if persona else "",
            placeholder="e.g. pirate_captain",
            required=True,
            max_length=32,
        )
        self.name_input = discord.ui.TextInput(
            label="Display Name",
            default=persona.name if persona else "",
            placeholder="e.g. Captain Bananabeard",
            required=True,
            max_length=50,
        )
        self.icon_input = discord.ui.TextInput(
            label="Emoji / Icon",
            default=persona.icon if persona else "🎭",
            placeholder="e.g. 🏴‍☠️ or 🍌",
            required=False,
            max_length=8,
        )
        self.desc_input = discord.ui.TextInput(
            label="Short Description",
            default=persona.description if persona else "",
            placeholder="e.g. Speaks in pirate slang and loves grog",
            required=False,
            max_length=120,
        )
        self.prompt_input = discord.ui.TextInput(
            label="System Prompt",
            default=persona.system_prompt if persona else "",
            style=discord.TextStyle.paragraph,
            placeholder="Personality, attitude, tone of voice, style quirks...",
            required=True,
            max_length=3000,
        )

        self.add_item(self.slug_input)
        self.add_item(self.name_input)
        self.add_item(self.icon_input)
        self.add_item(self.desc_input)
        self.add_item(self.prompt_input)

    async def on_submit(self, interaction: discord.Interaction) -> None:
        import re
        from bananabot.persona_manager import (
            BUILTIN_PERSONAS,
            _KEY_CHANNEL_PERSONAS,
            delete_custom_persona,
            get_global_default_persona_id,
            load_dict,
            save_custom_persona,
            save_dict,
            set_global_default_persona,
        )

        clean_slug = re.sub(r"[^a-zA-Z0-9_\-]", "_", self.slug_input.value.lower().strip()).strip("_")
        if not clean_slug:
            await interaction.response.send_message("⚠️ Persona ID cannot be empty.", ephemeral=True)
            return

        if clean_slug in BUILTIN_PERSONAS:
            await interaction.response.send_message(
                f"⚠️ '{clean_slug}' is a reserved built-in persona ID.", ephemeral=True
            )
            return

        was_global = False
        bound_channels: list[str] = []
        if self.original_id and self.original_id != clean_slug:
            was_global = get_global_default_persona_id() == self.original_id
            channels = load_dict(_KEY_CHANNEL_PERSONAS)
            bound_channels = [ch for ch, pid in channels.items() if pid == self.original_id]
            try:
                delete_custom_persona(self.original_id)
            except ValueError:
                pass

        try:
            saved = save_custom_persona(
                id=clean_slug,
                name=self.name_input.value.strip(),
                description=self.desc_input.value.strip(),
                system_prompt=self.prompt_input.value.strip(),
                icon=self.icon_input.value.strip() or "🎭",
            )
        except Exception as exc:
            await interaction.response.send_message(f"⚠️ Error saving persona: {exc}", ephemeral=True)
            return

        if was_global:
            set_global_default_persona(saved.id)
        if bound_channels:
            channels = load_dict(_KEY_CHANNEL_PERSONAS)
            for ch in bound_channels:
                channels[ch] = saved.id
            save_dict(_KEY_CHANNEL_PERSONAS, channels)

        self.panel_view.selected_persona = saved.id
        await self.panel_view.refresh(interaction)


async def send_panel(
    interaction: discord.Interaction,
    initial_tab: str = "providers",
    channel_id: int | None = None,
) -> None:
    target_channel_id = channel_id if channel_id is not None else interaction.channel_id
    view = AdminPanelView(
        interaction.user.id,
        initial_tab=initial_tab,
        channel_id=target_channel_id,
    )
    await interaction.response.send_message(view=view, ephemeral=True)
    view.message = await interaction.original_response()
