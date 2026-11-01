"""
admin_panel.py — Complete interactive control center for BananaBot.

Built on Components V2 (discord.ui.LayoutView/Container) with a clean 6-tab layout:
  ⚡ Providers: Named endpoint management (Select, Add, Edit, Delete), Target routing (Chat, Image, Embedding, Transcription, Speech),
               live status probe, router route selection (no manual GPU model loading for routers), service matrix.
  🎛️ Features: Grouped visual cards for formatting toggles (Mermaid, Math, Table, Footer), discussion traces
               (Artifacts, Tools, Thinking trace/cycle), runtime moderation (Lockdown, Banter), guided settings modals.
  🧰 Tools & MCP: Tool Families multi-select, in-panel MCP Server management (Add, Edit, Delete, Toggle).
  🔊 Audio: Transcription and speech backends (status, test, jump to provider), spoken replies,
           default and provider voices, voice-channel and live sessions, volume and limits.
  🎭 Personas: Persona preview, global default assignment, system prompt editor.
  📊 Diagnostics: Live bot vital signs (WebSocket ping, uptime, active in-flight count), RAG index status,
                  Docker sandbox proxy status, emergency 🛑 Abort All In-Flight button.

Ephemeral and admin-gated: interaction_check refuses anyone but the admin who opened it.
"""
from __future__ import annotations

import inspect
import re
import shlex
import time
from typing import Any, NamedTuple

import discord

from bananabot import runtime_settings
from bananabot.helpers import BOT_IDENTITY_COLOR
from bananabot.log import get_logger
from bananabot.persona_manager import (
    DEFAULT_PERSONA,
    Persona,
    get_global_default_persona_id,
    get_persona,
    list_personas,
)
from bananabot.provider_manager import (
    Provider,
    get_active_provider_for_target,
    list_providers,
)

log = get_logger(__name__)

PANEL_TIMEOUT = 600.0  # 10 idle minutes — long enough for one admin session
ACCENT_COLOUR = discord.Colour(BOT_IDENTITY_COLOR)


async def _defer_interaction(interaction: discord.Interaction, ephemeral: bool = False) -> None:
    try:
        resp = getattr(interaction, "response", None)
        if resp and hasattr(resp, "defer"):
            res = resp.defer(ephemeral=ephemeral)
            if inspect.isawaitable(res):
                await res
    except Exception:
        pass


async def _safe_followup_send(interaction: discord.Interaction, content: str, ephemeral: bool = True) -> None:
    try:
        followup = getattr(interaction, "followup", None)
        if followup and hasattr(followup, "send"):
            res = followup.send(content, ephemeral=ephemeral)
            if inspect.isawaitable(res):
                await res
    except Exception:
        pass


# ── Navigation Components ───────────────────────────────────────────────────────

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
        view.selected_model_group = None
        view.selected_provider_id = None
        await view.refresh(interaction)


# ── Container Builder ─────────────────────────────────────────────────────────

def _build_container(
    active_tab: str = "providers",
    selected_target: str = "chat",
    selected_persona: str | None = None,
    channel_id: int | None = None,
    selected_model_group: str | None = None,
    selected_provider_id: str | None = None,
    bot: Any | None = None,
) -> discord.ui.Container:
    from bananabot.engines import engine
    from bananabot.mcp_client import list_mcp_servers
    from bananabot.router_state import get_provider_info
    from bananabot.tools import TOOL_FAMILIES

    container = discord.ui.Container(accent_colour=ACCENT_COLOUR)
    container.add_item(discord.ui.TextDisplay("## 🍌 BananaBot — Admin Control Center"))
    container.add_item(discord.ui.Separator())

    # Top navigation tabs (5 tabs fit in one 5-item ActionRow)
    is_prov_active = active_tab in ("providers", "models")
    container.add_item(
        discord.ui.ActionRow(
            _TabButton("providers", "⚡ Providers", active=is_prov_active),
            _TabButton("features", "🎛️ Features", active=(active_tab == "features")),
            _TabButton("tools", "🧰 Tools & MCP", active=(active_tab == "tools")),
            _TabButton("personas", "🎭 Personas", active=(active_tab == "personas")),
            _TabButton("diagnostics", "📊 Diagnostics", active=(active_tab == "diagnostics")),
        )
    )
    container.add_item(discord.ui.Separator())

    # ── TAB 1: PROVIDERS & GENERATION ─────────────────────────────────────────
    if is_prov_active:
        # Target selector buttons
        container.add_item(
            discord.ui.ActionRow(
                _TargetSelectButton("chat", "💬 Chat", active=(selected_target == "chat")),
                _TargetSelectButton("image", "🎨 Images", active=(selected_target == "image")),
                _TargetSelectButton("embedding", "🧠 Embeddings", active=(selected_target == "embedding")),
                _TargetSelectButton("transcription", "🎧 Transcription", active=(selected_target == "transcription")),
                _TargetSelectButton("speech", "🗣️ Speech", active=(selected_target == "speech")),
            )
        )

        info = get_provider_info(selected_target)
        target_title = {
            "chat": "💬 Chat & Reasoning",
            "image": "🎨 Image Generation",
            "embedding": "🧠 Embeddings & Knowledge RAG",
            "transcription": "🎧 Speech-to-Text Transcription",
            "speech": "🗣️ Text-to-Speech",
        }.get(selected_target, selected_target.title())

        from bananabot.router_state import is_local_speech

        local_speech = selected_target == "speech" and is_local_speech()
        mode_badge = (
            " · 🗣️ Local Piper" if local_speech
            else " · 🔗 Inheriting from Chat" if info["is_inherited"] else ""
        )

        container.add_item(
            discord.ui.TextDisplay(f"### {target_title}{mode_badge}")
        )

        all_providers = list_providers()
        active_prov = get_active_provider_for_target(selected_target)
        resolved_prov_id = selected_provider_id
        if not resolved_prov_id:
            resolved_prov_id = (
                "piper" if local_speech
                else "inherit" if info["is_inherited"] else active_prov.id
            )

        container.add_item(
            discord.ui.ActionRow(
                _ProviderSelect(selected_target, all_providers, resolved_prov_id, is_inherited=info["is_inherited"])
            )
        )

        current_prov: Provider | None = (
            active_prov if not info["is_inherited"] and not local_speech else None
        )
        prov_disabled = (current_prov is None or current_prov.is_builtin)
        provider_row: list[discord.ui.Item] = [
            _ProviderAddButton(),
            _ProviderEditButton(current_prov.id if current_prov else "", disabled=prov_disabled),
            _ProviderDeleteButton(current_prov.id if current_prov else "", disabled=prov_disabled),
            _TargetTestButton(selected_target),
        ]
        if selected_target == "speech" and not local_speech:
            provider_row.append(_ProviderVoiceButton())
        container.add_item(discord.ui.ActionRow(*provider_row))

        container.add_item(discord.ui.Separator())

        # Piper has voices rather than models: the default one is picked here.
        if local_speech:
            from bananabot.audio_state import get_default_voice

            container.add_item(discord.ui.TextDisplay("**Default Voice**"))
            container.add_item(discord.ui.ActionRow(_DefaultVoiceSelect(get_default_voice())))
        elif selected_target == "speech":
            from bananabot.audio_state import get_provider_voice

            container.add_item(discord.ui.TextDisplay(
                f"-# Every voice speaks as the provider voice `{get_provider_voice()}`; "
                "effect voices still bend it."
            ))

        # Model / Route Selection
        from bananabot.model_cache import model_cache
        groups = model_cache.get_model_groups(selected_target)
        all_models = model_cache.get_cached_available_sync(selected_target)

        is_router_engine = engine.is_router()
        model_sec_title = "**Active Route**" if is_router_engine else "**Active Model**"
        if not local_speech:
            container.add_item(discord.ui.TextDisplay(model_sec_title))

        if local_speech:
            pass
        elif groups:
            current_grp = selected_model_group
            if not current_grp or current_grp not in groups:
                preferred = "⭐ Active Route" if is_router_engine else "⭐ Active & Loaded"
                current_grp = preferred if preferred in groups else next(iter(groups))

            grp_models = groups.get(current_grp, [])
            if len(all_models) > 25 and len(groups) > 1:
                container.add_item(
                    discord.ui.ActionRow(_ModelGroupSelect(selected_target, groups, current_grp))
                )
                models_to_show = grp_models if grp_models else all_models[:25]
            else:
                models_to_show = all_models[:25] if all_models else grp_models

            if models_to_show:
                container.add_item(
                    discord.ui.ActionRow(_ModelSelect(selected_target, models_to_show, info.get("model")))
                )
        elif not all_models:
            container.add_item(
                discord.ui.TextDisplay("-# No cached models found.")
            )

    # ── TAB 2: FEATURES & TOGGLES ─────────────────────────────────────────────
    # On/off switches are multi-selects, one per section: one row in place
    # of a row of buttons, which is what lets audio fit beside the rest
    # under Discord's 40-component cap — and an open select shows every
    # switch with its explanation, which a button label can't.
    elif active_tab == "features":
        container.add_item(discord.ui.TextDisplay("### 🎨 Rendering & Formatting"))
        container.add_item(discord.ui.ActionRow(_SwitchSelect("formatting")))

        container.add_item(discord.ui.TextDisplay("### 🧠 Traces & Thinking"))
        container.add_item(discord.ui.ActionRow(_SwitchSelect("traces")))
        container.add_item(discord.ui.ActionRow(_ThinkingSelect()))

        container.add_item(discord.ui.TextDisplay("### 🛡️ Moderation"))
        container.add_item(discord.ui.ActionRow(_SwitchSelect("moderation")))
        container.add_item(discord.ui.ActionRow(_ToggleButton("lockdown")))

        container.add_item(discord.ui.TextDisplay("### 🔊 Audio"))
        container.add_item(discord.ui.ActionRow(_SwitchSelect("audio")))
        container.add_item(discord.ui.ActionRow(_MusicLibrarySelect()))

        container.add_item(discord.ui.TextDisplay("### ⚙️ Runtime Settings"))
        container.add_item(
            discord.ui.ActionRow(
                _SettingsButton(
                    "Context & limits",
                    [
                        "default_context_messages",
                        "context_length",
                        "scrollback_blob_messages",
                        "max_attachment_bytes",
                    ],
                ),
                _SettingsButton(
                    "Timeouts & limits",
                    [
                        "stream_idle_timeout_seconds",
                        "tool_timeout_seconds",
                        "rate_limit_requests",
                        "rate_limit_window_seconds",
                    ],
                ),
                _SettingsButton(
                    "Behaviour",
                    [
                        "squeeze_code_chars",
                        "banter_chance",
                        "banter_min_messages",
                        "banter_cooldown_seconds",
                    ],
                ),
                _SettingsButton(
                    "Audio & voice",
                    [
                        "max_transcription_seconds",
                        "max_voice_playback_seconds",
                        "voice_volume_percent",
                        "voice_idle_disconnect_seconds",
                        "live_silence_ms",
                    ],
                ),
            )
        )

    # ── TAB 3: TOOLS & MCP ────────────────────────────────────────────────────
    elif active_tab == "tools":
        container.add_item(discord.ui.TextDisplay("### 🧰 Built-in Tool Families"))
        container.add_item(discord.ui.ActionRow(_FamilySelect(TOOL_FAMILIES)))

        container.add_item(discord.ui.TextDisplay(
            "### 🎙️ Voice Tools\n-# What the model may use in /voice live. Each must also be on above; "
            "MCP servers are never offered to voice."
        ))
        container.add_item(discord.ui.ActionRow(_VoiceFamilySelect(TOOL_FAMILIES)))

        container.add_item(discord.ui.Separator())
        container.add_item(discord.ui.TextDisplay("### 🔌 Model Context Protocol (MCP) Servers"))

        servers = list_mcp_servers()
        if servers:
            summary_lines = []
            for s in servers:
                adm = " · `admin-only`" if s.admin_only else ""
                en = "🟢 Enabled" if s.enabled else "⚪ Disabled"
                summary_lines.append(f"• **{s.name}** ({en}{adm}) — {s.tool_count} tools")
            container.add_item(discord.ui.TextDisplay("\n".join(summary_lines)))
            container.add_item(discord.ui.ActionRow(_McpSelect(servers)))
        else:
            container.add_item(discord.ui.TextDisplay("-# No MCP servers configured."))

        container.add_item(
            discord.ui.ActionRow(
                _McpAddButton(),
                _McpDeleteButton(disabled=(len(servers) == 0)),
            )
        )

    # ── TAB 4: PERSONAS ───────────────────────────────────────────────────────
    elif active_tab == "personas":
        all_personas = list_personas()
        global_default_id = get_global_default_persona_id()
        global_default = get_persona(global_default_id) or DEFAULT_PERSONA

        if not selected_persona or get_persona(selected_persona) is None:
            selected_persona = global_default_id

        current = get_persona(selected_persona) or DEFAULT_PERSONA

        from bananabot.persona_manager import get_voice_persona_id

        voice_id = get_voice_persona_id()
        voice_persona = get_persona(voice_id) if voice_id else None
        voice_label = voice_persona.display_label if voice_persona else "follows the default"
        container.add_item(
            discord.ui.TextDisplay(
                "### 🎭 Persona Manager\n"
                f"-# ⭐ Default: {global_default.display_label} · 🎙️ Voice: {voice_label}"
            )
        )

        container.add_item(discord.ui.ActionRow(_PersonaSelect(all_personas, current.id)))

        subtitle = f"> *{current.description}*\n" if current.description else ""
        container.add_item(discord.ui.TextDisplay(f"{subtitle}{_prompt_block(current.system_prompt)}"))

        container.add_item(
            discord.ui.ActionRow(
                _PersonaSetGlobalButton(current.id, is_active=(current.id == global_default_id)),
                _PersonaVoiceButton(current.id, is_active=(current.id == voice_id)),
            )
        )
        container.add_item(
            discord.ui.ActionRow(
                _PersonaCreateButton(),
                _PersonaEditButton(current.id, disabled=current.is_builtin),
                _PersonaDeleteButton(current.id, disabled=current.is_builtin),
            )
        )

    # ── TAB 5: DIAGNOSTICS & SYSTEM HEALTH ────────────────────────────────────
    elif active_tab == "diagnostics":
        from bananabot.config import config
        from bananabot.generation import active_ops
        from bananabot.rag import embedding_status

        container.add_item(discord.ui.TextDisplay("### 📊 Diagnostics & System Health"))

        # WebSocket Ping
        ws_ping = "N/A"
        if bot and hasattr(bot, "latency") and bot.latency is not None:
            ws_ping = f"{bot.latency * 1000:.1f} ms"

        # Process Uptime
        uptime_str = "N/A"
        if bot and hasattr(bot, "start_time"):
            sec = int(time.time() - bot.start_time)
            mins, s = divmod(sec, 60)
            hrs, mins = divmod(mins, 60)
            uptime_str = f"{hrs}h {mins}m {s}s" if hrs else f"{mins}m {s}s"

        # In-Flight Operations
        op_count = len(active_ops)
        ops_badge = f"🟡 {op_count} in-flight" if op_count > 0 else "🟢 Idle (0 in-flight)"

        # Knowledge RAG Status
        rag_info = embedding_status()
        if rag_info.get("exists"):
            tot = rag_info.get("total", 0)
            colls = rag_info.get("collections", 0)
            stale = rag_info.get("stale", 0)
            rag_badge = f"🟢 Ready ({tot} chunks across {colls} collections)"
            if stale > 0:
                rag_badge += f" · ⚠️ {stale} stale"
        else:
            rag_badge = "⚪ Empty / Not Initialized"

        # Docker Sandbox Proxy
        sandbox_configured = bool(config.sandbox_host)
        sandbox_badge = f"🟢 Configured (`{config.sandbox_host}`)" if sandbox_configured else "⚪ Not Configured"

        # Voice channels
        from bananabot.voice_player import sessions as voice_sessions

        voice = voice_sessions(bot) if bot is not None else []
        voice_lines = "".join(
            f"\n  ◦ {'🎙️ live' if v.live else '🔊'} **{v.guild}** › {v.channel}"
            + (f" — ▶️ {v.now_playing}" if v.now_playing else "")
            + (f" · {v.queued} queued" if v.queued else "")
            for v in voice[:8]
        )
        voice_badge = f"🟢 {len(voice)} channel(s){voice_lines}" if voice else "⚪ Not in any voice channel"

        container.add_item(
            discord.ui.TextDisplay(
                f"• **WebSocket Ping:** `{ws_ping}`\n"
                f"• **Process Uptime:** `{uptime_str}`\n"
                f"• **Active Operations:** {ops_badge}\n"
                f"• **Knowledge RAG DB:** {rag_badge}\n"
                f"• **Docker Sandbox:** {sandbox_badge}\n"
                f"• **Voice:** {voice_badge}"
            )
        )

        container.add_item(
            discord.ui.ActionRow(
                _AbortAllOpsButton(),
                _DiagnosticsRefreshButton(),
                _LeaveVoiceButton(disabled=not voice),
            )
        )

    container.add_item(discord.ui.Separator())
    container.add_item(
        discord.ui.TextDisplay(
            "-# Only you can see or use this panel · times out after 10 idle minutes"
        )
    )
    return container


# ── Panel View Class ──────────────────────────────────────────────────────────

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
        self.selected_model_group: str | None = None
        self.selected_provider_id: str | None = None
        self.channel_id = channel_id
        self.bot: Any | None = None
        self.message: discord.Message | discord.InteractionMessage | None = None
        self.add_item(
            _build_container(
                self.active_tab,
                self.selected_target,
                self.selected_persona,
                self.channel_id,
                self.selected_model_group,
                self.selected_provider_id,
                self.bot,
            )
        )

    async def interaction_check(self, interaction: discord.Interaction) -> bool:
        if self.bot is None:
            self.bot = interaction.client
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
        self.bot = interaction.client
        self.clear_items()
        self.add_item(
            _build_container(
                self.active_tab,
                self.selected_target,
                self.selected_persona,
                self.channel_id,
                self.selected_model_group,
                self.selected_provider_id,
                self.bot,
            )
        )
        if interaction.response.is_done():
            await interaction.edit_original_response(view=self)
        else:
            await interaction.response.edit_message(view=self)


# ── Feature Toggle Buttons ────────────────────────────────────────────────────

class _ToggleButton(discord.ui.Button):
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
        if self.setting in {"external_web_fallback", "external_chart_fallback"}:
            from bananabot.external_services_state import (
                is_external_chart_fallback_enabled,
                is_external_web_fallback_enabled,
            )
            on = (is_external_web_fallback_enabled() if self.setting == "external_web_fallback"
                  else is_external_chart_fallback_enabled())
            label = "External web" if self.setting == "external_web_fallback" else "External chart"
            return f"{label}: {'On' if on else 'Off'}", discord.ButtonStyle.success if on else discord.ButtonStyle.secondary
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
            log.info(f"📝 Admin {interaction.user} toggled footer via panel.")
        elif self.setting == "banter":
            from bananabot.banter_state import is_banter_enabled, set_banter_enabled

            set_banter_enabled(not is_banter_enabled())
            log.info(f"🎭 Admin {interaction.user} toggled banter via panel.")
        elif self.setting == "mermaid":
            from bananabot.render_state import is_mermaid_text_enabled, set_mermaid_text_enabled

            set_mermaid_text_enabled(not is_mermaid_text_enabled())
            log.info(f"📊 Admin {interaction.user} toggled mermaid text via panel.")
        elif self.setting == "math":
            from bananabot.render_state import is_math_text_enabled, set_math_text_enabled

            set_math_text_enabled(not is_math_text_enabled())
            log.info(f"🧮 Admin {interaction.user} toggled math text via panel.")
        elif self.setting == "table":
            from bananabot.render_state import is_table_text_enabled, set_table_text_enabled

            set_table_text_enabled(not is_table_text_enabled())
            log.info(f"📋 Admin {interaction.user} toggled table text via panel.")
        elif self.setting == "show_artifacts":
            from bananabot.discussion_state import is_show_artifacts_enabled, set_show_artifacts_enabled

            set_show_artifacts_enabled(not is_show_artifacts_enabled())
            log.info(f"💭 Admin {interaction.user} toggled discussion artifacts via panel.")
        elif self.setting == "show_tools":
            from bananabot.discussion_state import is_show_tools_enabled, set_show_tools_enabled

            set_show_tools_enabled(not is_show_tools_enabled())
            log.info(f"🔧 Admin {interaction.user} toggled discussion tools via panel.")
        elif self.setting == "show_thinking":
            from bananabot.discussion_state import is_show_thinking_enabled, set_show_thinking_enabled

            set_show_thinking_enabled(not is_show_thinking_enabled())
            log.info(f"🧠 Admin {interaction.user} toggled discussion thinking trace via panel.")
        elif self.setting == "thinking":
            from bananabot.thinking_state import cycle_thinking_mode

            new_mode = cycle_thinking_mode()
            log.info(f"🧠 Admin {interaction.user} cycled thinking generation to '{new_mode}' via panel.")
        elif self.setting == "external_web_fallback":
            from bananabot.external_services_state import is_external_web_fallback_enabled, set_external_web_fallback_enabled
            set_external_web_fallback_enabled(not is_external_web_fallback_enabled())
        elif self.setting == "external_chart_fallback":
            from bananabot.external_services_state import is_external_chart_fallback_enabled, set_external_chart_fallback_enabled
            set_external_chart_fallback_enabled(not is_external_chart_fallback_enabled())
        else:
            await self._toggle_lockdown(interaction)

        await view.refresh(interaction)

    async def _toggle_lockdown(self, interaction: discord.Interaction) -> None:
        from bananabot.lockdown_state import is_locked, set_locked

        if is_locked():
            set_locked(False)
            log.info(f"🔓 Admin {interaction.user} lifted lockdown via panel.")
            return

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


# ── Settings Components ───────────────────────────────────────────────────────

class _SettingsButton(discord.ui.Button):
    def __init__(self, label: str, keys: list[str]):
        super().__init__(label=label, style=discord.ButtonStyle.primary)
        self.keys = keys

    async def callback(self, interaction: discord.Interaction) -> None:
        await interaction.response.send_modal(_SettingsModal(self.keys, self.view))  # type: ignore[arg-type]


class _SettingsModal(discord.ui.Modal):
    def __init__(self, keys: list[str], panel_view: AdminPanelView):
        super().__init__(title="Edit runtime settings")
        self.keys = keys
        self.panel_view = panel_view
        self.inputs: dict[str, discord.ui.TextInput] = {}
        for key in keys:
            setting = runtime_settings.SETTINGS[key]
            curr = runtime_settings.current(key)
            curr_str = "unset" if curr is None else str(curr)

            label = f"{setting.label} ({setting.minimum}-{setting.maximum})"
            if len(label) > 45:
                label = setting.label[:45]

            field = discord.ui.TextInput(
                label=label,
                placeholder=f"Current: {curr_str} (min {setting.minimum}, max {setting.maximum}, blank to keep)"[:100],
                required=False,
                max_length=30,
            )
            self.inputs[key] = field
            self.add_item(field)

    async def on_submit(self, interaction: discord.Interaction) -> None:
        errors = []
        for key, field in self.inputs.items():
            val = field.value.strip()
            if not val:
                continue
            err = runtime_settings.set_setting(key, val)
            if err:
                errors.append(err)

        if errors:
            await interaction.response.send_message(
                "\n".join(f"⚠️ {e}" for e in errors), ephemeral=True
            )
            return

        await self.panel_view.refresh(interaction)


# ── Audio Components ──────────────────────────────────────────────────────────

# ── Feature switches ──────────────────────────────────────────────────────────


class _Switch(NamedTuple):
    key: str
    label: str
    description: str
    getter: Any
    setter: Any


def _switches(group: str) -> list[_Switch]:
    """The on/off settings one Features section shows, in display order."""
    from bananabot import audio_state, discussion_state, external_services_state, footer_state, render_state
    from bananabot import banter_state

    groups = {
        "formatting": [
            _Switch("footer", "📝 Footer", "Model, speed and tools under each reply",
                    footer_state.is_footer_enabled, footer_state.set_footer_enabled),
            _Switch("mermaid", "📊 Mermaid source", "Keep diagram source next to the rendered image",
                    render_state.is_mermaid_text_enabled, render_state.set_mermaid_text_enabled),
            _Switch("math", "🧮 Math source", "Keep LaTeX next to the rendered formula",
                    render_state.is_math_text_enabled, render_state.set_math_text_enabled),
            _Switch("table", "📋 Table source", "Keep the markdown table next to its image",
                    render_state.is_table_text_enabled, render_state.set_table_text_enabled),
        ],
        "traces": [
            _Switch("show_thinking", "💭 Thinking trace", "Post the model's reasoning in a thread",
                    discussion_state.is_show_thinking_enabled, discussion_state.set_show_thinking_enabled),
            _Switch("show_artifacts", "🧩 Artifacts", "Show generated artifacts in the trace",
                    discussion_state.is_show_artifacts_enabled, discussion_state.set_show_artifacts_enabled),
            _Switch("show_tools", "🔧 Tool calls", "List the tools a reply used",
                    discussion_state.is_show_tools_enabled, discussion_state.set_show_tools_enabled),
        ],
        "moderation": [
            _Switch("banter", "🎭 Banter", "Chime into busy channels unprompted, now and then",
                    banter_state.is_banter_enabled, banter_state.set_banter_enabled),
            _Switch("external_web_fallback", "🌐 External web fallback", "Use outside services when web search fails",
                    external_services_state.is_external_web_fallback_enabled,
                    external_services_state.set_external_web_fallback_enabled),
            _Switch("external_chart_fallback", "📈 External chart fallback", "Use an outside renderer when charts fail",
                    external_services_state.is_external_chart_fallback_enabled,
                    external_services_state.set_external_chart_fallback_enabled),
        ],
        "audio": [
            _Switch("transcription", "🎧 Transcription", "Hear voice messages, audio and video sound",
                    audio_state.is_transcription_enabled, audio_state.set_transcription_enabled),
            _Switch("voice_replies", "🗣️ Spoken replies", "Answer a voice message out loud as well",
                    audio_state.is_voice_replies_enabled, audio_state.set_voice_replies_enabled),
            _Switch("live_transcript", "🎙️ Live transcript", "Write /voice live exchanges into the channel chat",
                    audio_state.is_live_transcript_enabled, audio_state.set_live_transcript_enabled),
        ],
    }
    return groups[group]


class _SwitchSelect(discord.ui.Select):
    """A Features section's switches: ticked is on, unticked is off."""

    def __init__(self, group: str) -> None:
        self.group = group
        switches = _switches(group)
        # Discord shows the ticked options in the box itself; the placeholder
        # only appears when nothing is on.
        super().__init__(
            placeholder="All off — tick what to turn on",
            min_values=0,
            max_values=len(switches),
            options=[
                discord.SelectOption(label=sw.label, value=sw.key, description=sw.description, default=sw.getter())
                for sw in switches
            ],
        )

    async def callback(self, interaction: discord.Interaction) -> None:
        chosen = set(self.values)
        for sw in _switches(self.group):
            if (sw.key in chosen) != bool(sw.getter()):
                sw.setter(sw.key in chosen)
                log.info(f"🎛️ Admin {interaction.user} turned {sw.key} {'on' if sw.key in chosen else 'off'} via panel.")
        view: AdminPanelView = self.view  # type: ignore[assignment]
        await view.refresh(interaction)


class _ThinkingSelect(discord.ui.Select):
    _MODES = (
        ("auto", "🧠 Thinking: Auto", "Let each model do what it does by default"),
        ("on", "🧠 Thinking: On", "Ask models to reason before answering"),
        ("off", "🧠 Thinking: Off", "Skip reasoning: faster, cheaper replies"),
    )

    def __init__(self) -> None:
        from bananabot.thinking_state import get_thinking_mode

        current = get_thinking_mode()
        super().__init__(
            min_values=1,
            max_values=1,
            options=[
                discord.SelectOption(label=label, value=mode, description=desc, default=(mode == current))
                for mode, label, desc in self._MODES
            ],
        )

    async def callback(self, interaction: discord.Interaction) -> None:
        from bananabot.thinking_state import set_thinking_mode

        set_thinking_mode(self.values[0])
        view: AdminPanelView = self.view  # type: ignore[assignment]
        await view.refresh(interaction)


class _MusicLibrarySelect(discord.ui.Select):
    def __init__(self) -> None:
        from bananabot.config import DEFAULT_MUSIC_MANIFEST_URL
        from bananabot.tools.music_tools import LOCAL, MUSIC_DIR, get_music_library, local_music_files

        current = get_music_library()
        files = len(local_music_files())
        options = [
            discord.SelectOption(
                label="🎵 Music: BananINT library", value="default",
                description=DEFAULT_MUSIC_MANIFEST_URL[:100], default=(current == DEFAULT_MUSIC_MANIFEST_URL),
            ),
            discord.SelectOption(
                label=f"🎵 Music: local folder ({files} file{'s' if files != 1 else ''})", value=LOCAL,
                description=f"Audio files in {MUSIC_DIR}/"[:100], default=(current == LOCAL),
            ),
        ]
        if current not in (LOCAL, DEFAULT_MUSIC_MANIFEST_URL):
            options.append(discord.SelectOption(
                label="🎵 Music: custom manifest", value="custom", description=current[:100], default=True,
            ))
        options.append(discord.SelectOption(
            label="✏️ Use another manifest URL…", value="edit", description="A JSON manifest of tracks",
        ))
        super().__init__(min_values=1, max_values=1, options=options)

    async def callback(self, interaction: discord.Interaction) -> None:
        from bananabot.tools.music_tools import set_music_library

        choice = self.values[0]
        view: AdminPanelView = self.view  # type: ignore[assignment]
        if choice == "edit":
            await interaction.response.send_modal(_MusicUrlModal(view))
            return
        if choice != "custom":
            set_music_library("" if choice == "default" else choice)
        await view.refresh(interaction)


class _MusicUrlModal(discord.ui.Modal):
    def __init__(self, panel_view: AdminPanelView) -> None:
        super().__init__(title="Music library manifest")
        from bananabot.tools.music_tools import LOCAL, get_music_library

        self.panel_view = panel_view
        current = get_music_library()
        self.url_input = discord.ui.TextInput(
            label="Manifest URL",
            default=current if current != LOCAL else "",
            placeholder="https://example.com/audio/manifest.json (blank for the default)",
            required=False,
            max_length=300,
        )
        self.add_item(self.url_input)

    async def on_submit(self, interaction: discord.Interaction) -> None:
        from bananabot.tools.music_tools import set_music_library

        try:
            set_music_library(self.url_input.value)
        except ValueError as exc:
            await interaction.response.send_message(f"⚠️ {exc}", ephemeral=True)
            return
        await self.panel_view.refresh(interaction)


# ── Speech Components ─────────────────────────────────────────────────────────

class _DefaultVoiceSelect(discord.ui.Select):
    def __init__(self, current: str) -> None:
        from bananabot.tools.speech_tools import VOICES

        super().__init__(
            placeholder="Default voice...",
            min_values=1,
            max_values=1,
            options=[
                discord.SelectOption(label=spec.label[:100], value=name, default=(name == current))
                for name, spec in list(VOICES.items())[:25]
            ],
        )

    async def callback(self, interaction: discord.Interaction) -> None:
        from bananabot.audio_state import set_default_voice

        set_default_voice(self.values[0])
        log.info(f"🗣️ Admin {interaction.user} set the default voice to '{self.values[0]}' via panel.")
        view: AdminPanelView = self.view  # type: ignore[assignment]
        await view.refresh(interaction)


class _ProviderVoiceButton(discord.ui.Button):
    def __init__(self, disabled: bool = False) -> None:
        super().__init__(label="Provider voice…", style=discord.ButtonStyle.secondary, disabled=disabled)

    async def callback(self, interaction: discord.Interaction) -> None:
        await interaction.response.send_modal(_ProviderVoiceModal(self.view))  # type: ignore[arg-type]


class _ProviderVoiceModal(discord.ui.Modal):
    def __init__(self, panel_view: AdminPanelView) -> None:
        super().__init__(title="Speech provider voice")
        from bananabot.audio_state import DEFAULT_PROVIDER_VOICE, get_provider_voice

        self.panel_view = panel_view
        self.voice_input = discord.ui.TextInput(
            label="Voice name",
            default=get_provider_voice(),
            placeholder=f"e.g. alloy, nova, af_bella (blank for {DEFAULT_PROVIDER_VOICE})",
            required=False,
            max_length=100,
        )
        self.add_item(self.voice_input)

    async def on_submit(self, interaction: discord.Interaction) -> None:
        from bananabot.audio_state import set_provider_voice

        set_provider_voice(self.voice_input.value)
        await self.panel_view.refresh(interaction)


class _LeaveVoiceButton(discord.ui.Button):
    def __init__(self, disabled: bool = False) -> None:
        super().__init__(label="🔇 Leave all voice", style=discord.ButtonStyle.danger, disabled=disabled)

    async def callback(self, interaction: discord.Interaction) -> None:
        from bananabot.voice_player import leave_all

        await interaction.response.defer()
        left = await leave_all(interaction.client)
        log.info(f"🔇 Admin {interaction.user} left {left} voice channel(s) via panel.")
        view: AdminPanelView = self.view  # type: ignore[assignment]
        await view.refresh(interaction)


# ── Tools & MCP Components ────────────────────────────────────────────────────

# One per family, so the select reads at a glance.
FAMILY_EMOJI = {
    "knowledge_recall": "🧠", "knowledge_manage": "📚", "math": "🧮", "time": "🕒",
    "reminders": "⏰", "web_search": "🔎", "web_fetch": "🌐", "image_generation": "🎨",
    "media": "🖼️", "memes": "🤡", "charts": "📈", "music": "🎵", "speech": "🗣️",
    "audio": "🎧", "voice_channel": "🔊", "polls": "🗳️", "history": "📜", "ocr": "🔤",
    "search": "🧭", "sandbox": "🧪", "chaos": "🌀",
}


class _VoiceFamilySelect(discord.ui.Select):
    """Which tool families the live voice model gets."""

    def __init__(self, families: dict) -> None:
        from bananabot.tools.families import is_family_enabled, voice_families

        chosen = voice_families()
        options = []
        for name, tools in families.items():
            off = "" if is_family_enabled(name) else " — off globally"
            options.append(discord.SelectOption(
                label=f"{FAMILY_EMOJI.get(name, '🧩')} {name} ({len(tools)}){off}"[:100],
                value=name,
                default=name in chosen,
            ))
        super().__init__(
            placeholder="No tools in voice — tick what it may use",
            min_values=0,
            max_values=len(options),
            options=options[:25],
        )

    async def callback(self, interaction: discord.Interaction) -> None:
        from bananabot.tools.families import set_voice_families

        set_voice_families(set(self.values))
        log.info(f"🎙️ Admin {interaction.user} set voice tool families via panel: {sorted(self.values)}")
        view: AdminPanelView = self.view  # type: ignore[assignment]
        await view.refresh(interaction)


class _FamilySelect(discord.ui.Select):
    def __init__(self, families: dict):
        from bananabot.tools.families import list_families

        infos = list_families(families)
        options = []
        for f in infos:
            label = f"{FAMILY_EMOJI.get(f.name, '🧩')} {f.name} ({f.tool_count})"
            if not f.available and f.status_note:
                label += f" — {f.status_note}"
            options.append(discord.SelectOption(label=label[:100], value=f.name, default=f.enabled))

        super().__init__(
            placeholder="Select enabled tool families...",
            min_values=0,
            max_values=len(infos),
            options=options,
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
            placeholder="Select MCP servers enabled by default...",
            min_values=0,
            max_values=len(servers),
            options=[
                discord.SelectOption(
                    label=f"{s.name}{' (admin-only)' if s.admin_only else ''} ({s.tool_count} tools)"[:100],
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


class _McpAddButton(discord.ui.Button):
    def __init__(self) -> None:
        super().__init__(label="➕ Add MCP Server", style=discord.ButtonStyle.success)

    async def callback(self, interaction: discord.Interaction) -> None:
        view: AdminPanelView = self.view  # type: ignore[assignment]
        await interaction.response.send_modal(_McpAddModal(view))


class _McpAddModal(discord.ui.Modal):
    def __init__(self, panel_view: AdminPanelView) -> None:
        super().__init__(title="Add MCP Server")
        self.panel_view = panel_view

        self.name_input = discord.ui.TextInput(
            label="Server Identifier / Name",
            placeholder="e.g. sqlite or filesystem",
            required=True,
            max_length=50,
        )
        self.cmd_or_url_input = discord.ui.TextInput(
            label="Command (stdio) or URL (http or sse)",
            placeholder="e.g. npx or http://localhost:8000/mcp/",
            required=True,
            max_length=200,
        )
        self.args_input = discord.ui.TextInput(
            label="Arguments (space-separated)",
            placeholder="e.g. -y @modelcontextprotocol/server-sqlite --db /data.db",
            required=False,
            max_length=300,
        )
        self.env_input = discord.ui.TextInput(
            label="Env Vars or HTTP Headers",
            placeholder="e.g. Authorization: Bearer xyz, KEY=val",
            required=False,
            max_length=300,
        )
        self.admin_only_input = discord.ui.TextInput(
            label="Admin Only? (yes / no)",
            default="no",
            placeholder="yes or no",
            required=False,
            max_length=10,
        )

        self.add_item(self.name_input)
        self.add_item(self.cmd_or_url_input)
        self.add_item(self.args_input)
        self.add_item(self.env_input)
        self.add_item(self.admin_only_input)

    async def on_submit(self, interaction: discord.Interaction) -> None:
        from bananabot.mcp_client import McpServerConfig, add_or_update_mcp_server

        await interaction.response.defer()
        name = self.name_input.value.strip()
        cmd_or_url = self.cmd_or_url_input.value.strip()
        args_raw = self.args_input.value.strip()
        env_raw = self.env_input.value.strip()
        admin_only = self.admin_only_input.value.strip().lower() in ("yes", "true", "1", "y")

        args: list[str] = []
        if args_raw:
            try:
                args = shlex.split(args_raw)
            except Exception:
                args = args_raw.split()

        parsed_pairs: dict[str, str] = {}
        if env_raw:
            for part in re.split(r"[\n,]+", env_raw):
                part = part.strip()
                if not part:
                    continue
                match = re.split(r"[:=]", part, maxsplit=1)
                if len(match) == 2:
                    k, v = match[0].strip(), match[1].strip()
                    if k:
                        parsed_pairs[k] = v

        is_url = cmd_or_url.startswith("http://") or cmd_or_url.startswith("https://")
        server_cfg = McpServerConfig(
            command=None if is_url else cmd_or_url,
            url=cmd_or_url if is_url else None,
            args=[] if is_url else args,
            env={} if is_url else parsed_pairs,
            headers=parsed_pairs if is_url else {},
            admin_only=admin_only,
        )

        try:
            await add_or_update_mcp_server(name, server_cfg)
        except Exception as exc:
            await interaction.followup.send(f"⚠️ Error adding MCP server: {exc}", ephemeral=True)
            return

        await self.panel_view.refresh(interaction)


class _McpDeleteButton(discord.ui.Button):
    def __init__(self, disabled: bool = False) -> None:
        super().__init__(label="🗑️ Delete MCP Server", style=discord.ButtonStyle.danger, disabled=disabled)

    async def callback(self, interaction: discord.Interaction) -> None:
        view: AdminPanelView = self.view  # type: ignore[assignment]
        await interaction.response.send_modal(_McpDeleteModal(view))


class _McpDeleteModal(discord.ui.Modal):
    def __init__(self, panel_view: AdminPanelView) -> None:
        super().__init__(title="Delete MCP Server")
        self.panel_view = panel_view
        self.name_input = discord.ui.TextInput(
            label="Server Name to Delete",
            placeholder="e.g. sqlite",
            required=True,
            max_length=50,
        )
        self.add_item(self.name_input)

    async def on_submit(self, interaction: discord.Interaction) -> None:
        from bananabot.mcp_client import delete_mcp_server

        await interaction.response.defer()
        name = self.name_input.value.strip()
        try:
            await delete_mcp_server(name)
        except Exception as exc:
            await interaction.followup.send(f"⚠️ Error deleting MCP server: {exc}", ephemeral=True)
            return
        await self.panel_view.refresh(interaction)


# ── Provider Components ───────────────────────────────────────────────────────

class _ProviderSelect(discord.ui.Select):
    def __init__(
        self,
        target: str,
        providers: list[Provider],
        selected_id: str | None,
        is_inherited: bool = False,
    ) -> None:
        self.target = target
        options = []
        if target == "speech":
            # Speech is the one target with a backend on this machine: the
            # Piper voices, listed first because they're the default.
            options.append(
                discord.SelectOption(
                    label="🗣️ Piper (local voices)",
                    value="piper",
                    description="Built in and offline — pick the default voice below",
                    default=(selected_id == "piper"),
                )
            )
        if target in ("image", "embedding", "transcription", "speech"):
            options.append(
                discord.SelectOption(
                    label="🔗 Inherit from Chat",
                    value="inherit",
                    description="Zero-config: use same provider and credentials as Chat",
                    default=(selected_id == "inherit" or is_inherited),
                )
            )

        for p in providers:
            desc = f"{p.engine.upper()} @ {p.host}"[:100]
            options.append(
                discord.SelectOption(
                    label=f"{p.icon} {p.name}"[:100],
                    value=p.id,
                    description=desc,
                    default=(p.id == selected_id and not is_inherited),
                )
            )

        super().__init__(
            placeholder=f"Select provider for {target.title()}...",
            min_values=1,
            max_values=1,
            options=options[:25],
        )

    async def callback(self, interaction: discord.Interaction) -> None:
        view: AdminPanelView = self.view  # type: ignore[assignment]
        await _defer_interaction(interaction)
        selected = self.values[0]
        if self.target == "speech":
            from bananabot.audio_state import set_speech_backend
            from bananabot.provider_manager import set_active_provider_for_target

            set_speech_backend("piper" if selected == "piper" else "provider")
            if selected == "piper":
                set_active_provider_for_target("speech", "piper")
                view.selected_provider_id = "piper"
                await view.refresh(interaction)
                return
        if selected == "inherit":
            from bananabot.router_state import switch_provider

            res = await switch_provider(interaction.client, target=self.target, inherit=True)
            success = res[0] if isinstance(res, (tuple, list)) and len(res) >= 2 else bool(res)
            msg = res[1] if isinstance(res, (tuple, list)) and len(res) >= 2 else ""
            if success:
                view.selected_provider_id = "inherit"
            else:
                await _safe_followup_send(interaction, f"⚠️ Failed to inherit from Chat: {msg}", ephemeral=True)
                return
        else:
            from bananabot.provider_manager import get_provider, set_active_provider_for_target
            from bananabot.router_state import switch_provider

            provider = get_provider(selected)
            if not provider:
                await _safe_followup_send(interaction, f"⚠️ Provider '{selected}' not found.", ephemeral=True)
                return

            res = await switch_provider(
                interaction.client,
                target=self.target,
                engine_name=provider.engine,
                host=f"{provider.scheme}://{provider.host}",
                api_key=provider.api_key,
                model=provider.default_model,
            )
            success = res[0] if isinstance(res, (tuple, list)) and len(res) >= 2 else bool(res)
            msg = res[1] if isinstance(res, (tuple, list)) and len(res) >= 2 else ""
            if success:
                set_active_provider_for_target(self.target, selected)
                view.selected_provider_id = selected
            else:
                await _safe_followup_send(
                    interaction,
                    f"⚠️ Failed to activate provider **{provider.display_label}**: {msg}",
                    ephemeral=True,
                )
                return
        await view.refresh(interaction)


class _ProviderActivateButton(discord.ui.Button):
    def __init__(self, target: str, provider_id: str | None, is_active: bool = False) -> None:
        self.target = target
        self.provider_id = provider_id
        label = "⭐ Active Provider" if is_active else f"🎯 Use for {target.title()}"
        style = discord.ButtonStyle.success if is_active else discord.ButtonStyle.primary
        super().__init__(label=label, style=style, disabled=is_active)

    async def callback(self, interaction: discord.Interaction) -> None:
        if not self.provider_id or self.provider_id == "inherit":
            return
        from bananabot.provider_manager import get_provider, set_active_provider_for_target
        from bananabot.router_state import switch_provider

        await _defer_interaction(interaction)
        provider = get_provider(self.provider_id)
        if provider:
            res = await switch_provider(
                interaction.client,
                target=self.target,
                engine_name=provider.engine,
                host=f"{provider.scheme}://{provider.host}",
                api_key=provider.api_key,
                model=provider.default_model,
            )
            success = res[0] if isinstance(res, (tuple, list)) and len(res) >= 2 else bool(res)
            msg = res[1] if isinstance(res, (tuple, list)) and len(res) >= 2 else ""
            if success:
                set_active_provider_for_target(self.target, self.provider_id)
            else:
                await _safe_followup_send(
                    interaction,
                    f"⚠️ Failed to activate provider: {msg}",
                    ephemeral=True,
                )
                return
        view: AdminPanelView = self.view  # type: ignore[assignment]
        await view.refresh(interaction)


class _ProviderAddButton(discord.ui.Button):
    def __init__(self) -> None:
        super().__init__(label="➕ New Provider", style=discord.ButtonStyle.secondary)

    async def callback(self, interaction: discord.Interaction) -> None:
        view: AdminPanelView = self.view  # type: ignore[assignment]
        await interaction.response.send_modal(_ProviderModal(view, provider=None))


class _ProviderEditButton(discord.ui.Button):
    def __init__(self, provider_id: str, disabled: bool = False) -> None:
        self.provider_id = provider_id
        super().__init__(
            label="✏️ Edit Provider",
            style=discord.ButtonStyle.secondary,
            disabled=disabled,
        )

    async def callback(self, interaction: discord.Interaction) -> None:
        from bananabot.provider_manager import get_provider

        view: AdminPanelView = self.view  # type: ignore[assignment]
        provider = get_provider(self.provider_id)
        if not provider:
            await interaction.response.send_message("⚠️ Provider not found.", ephemeral=True)
            return
        await interaction.response.send_modal(_ProviderModal(view, provider=provider))


class _ProviderDeleteButton(discord.ui.Button):
    def __init__(self, provider_id: str, disabled: bool = False) -> None:
        self.provider_id = provider_id
        super().__init__(
            label="🗑️ Delete",
            style=discord.ButtonStyle.danger,
            disabled=disabled,
        )

    async def callback(self, interaction: discord.Interaction) -> None:
        from bananabot.provider_manager import delete_custom_provider, get_active_provider_for_target
        from bananabot.router_state import switch_provider

        view: AdminPanelView = self.view  # type: ignore[assignment]
        await _defer_interaction(interaction)
        try:
            delete_custom_provider(self.provider_id)
            view.selected_provider_id = None
            active_p = get_active_provider_for_target(view.selected_target)
            if active_p:
                await switch_provider(
                    interaction.client,
                    target=view.selected_target,
                    engine_name=active_p.engine,
                    host=f"{active_p.scheme}://{active_p.host}",
                    api_key=active_p.api_key,
                    model=active_p.default_model,
                )
            await view.refresh(interaction)
        except Exception as exc:
            await _safe_followup_send(interaction, f"⚠️ Error deleting provider: {exc}", ephemeral=True)


class _ProviderModal(discord.ui.Modal):
    def __init__(
        self,
        panel_view: AdminPanelView,
        provider: Provider | None = None,
    ) -> None:
        title = "Edit Provider" if provider else "Create New Provider"
        super().__init__(title=title)
        self.panel_view = panel_view
        self.original_id = provider.id if provider else None

        self.slug_input = discord.ui.TextInput(
            label="ID / Slug (a-z, 0-9, _, -)",
            default=provider.id if provider else "",
            placeholder="e.g. runpod_vllm",
            required=True,
            max_length=32,
        )
        self.name_input = discord.ui.TextInput(
            label="Display Name & Emoji Icon",
            default=f"{provider.icon} {provider.name}" if provider else "",
            placeholder="e.g. 🚀 RunPod vLLM",
            required=True,
            max_length=50,
        )
        self.engine_input = discord.ui.TextInput(
            label="Engine Family",
            default=provider.engine if provider else "openai",
            placeholder="omniroute, openai, anthropic, llamacpp",
            required=True,
            max_length=25,
        )
        self.host_input = discord.ui.TextInput(
            label="Host or Base URL",
            default=f"{provider.scheme}://{provider.host}" if provider else "http://localhost:8000",
            placeholder="e.g. http://localhost:8000 or https://api.openai.com",
            required=True,
            max_length=120,
        )
        self.key_input = discord.ui.TextInput(
            label="API Key / Token",
            default=provider.api_key if provider else "",
            placeholder="leave blank if none",
            required=False,
            max_length=150,
        )

        self.add_item(self.slug_input)
        self.add_item(self.name_input)
        self.add_item(self.engine_input)
        self.add_item(self.host_input)
        self.add_item(self.key_input)

    async def on_submit(self, interaction: discord.Interaction) -> None:
        from bananabot.provider_manager import (
            BUILTIN_PROVIDERS,
            LEGACY_PROVIDER_ALIASES,
            delete_custom_provider,
            save_custom_provider,
            set_active_provider_for_target,
        )
        from bananabot.router_state import switch_provider

        clean_slug = re.sub(r"[^a-zA-Z0-9_\-]", "_", self.slug_input.value.lower().strip()).strip("_-")
        if not clean_slug:
            await interaction.response.send_message("⚠️ Provider ID cannot be empty.", ephemeral=True)
            return

        if clean_slug in BUILTIN_PROVIDERS or clean_slug in LEGACY_PROVIDER_ALIASES:
            await interaction.response.send_message(
                f"⚠️ '{clean_slug}' is a reserved built-in provider ID.", ephemeral=True
            )
            return

        await _defer_interaction(interaction)

        raw_name = self.name_input.value.strip()
        icon = "🔌"
        name = raw_name
        first_char = raw_name[0] if raw_name else ""
        if ord(first_char) > 127:
            parts = raw_name.split(maxsplit=1)
            icon = parts[0]
            name = parts[1] if len(parts) > 1 else raw_name

        engine_str = self.engine_input.value.strip().lower()
        from bananabot.engines import _ENGINES
        if engine_str not in _ENGINES:
            engine_str = "openai"
        host_str = self.host_input.value.strip()
        api_key = self.key_input.value.strip()

        if self.original_id and self.original_id != clean_slug:
            try:
                delete_custom_provider(self.original_id)
            except ValueError:
                pass

        try:
            saved = save_custom_provider(
                id=clean_slug,
                name=name,
                engine=engine_str,
                host=host_str,
                api_key=api_key,
                icon=icon,
            )
        except Exception as exc:
            await interaction.followup.send(f"⚠️ Error saving provider: {exc}", ephemeral=True)
            return

        target = self.panel_view.selected_target
        res = await switch_provider(
            interaction.client,
            target=target,
            engine_name=saved.engine,
            host=f"{saved.scheme}://{saved.host}",
            api_key=saved.api_key,
            model=saved.default_model,
        )
        success = res[0] if isinstance(res, (tuple, list)) and len(res) >= 2 else bool(res)
        msg = res[1] if isinstance(res, (tuple, list)) and len(res) >= 2 else ""
        self.panel_view.selected_provider_id = saved.id
        if success:
            set_active_provider_for_target(target, saved.id)
        else:
            await _safe_followup_send(
                interaction,
                f"Saved provider **{saved.name}**, but failed to activate it: {msg}",
                ephemeral=True,
            )
        await self.panel_view.refresh(interaction)


# ── Target & Model Configuration Controls ─────────────────────────────────────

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
            is_llamacpp = (not inherited and (current_engine == "llamacpp" or "llamacpp" in config.embeddings.host))
            options = [
                discord.SelectOption(
                    label="Inherit from Chat",
                    value="inherit",
                    description="Use same server as Chat (/v1/embeddings)",
                    default=inherited,
                ),
                discord.SelectOption(
                    label="Llama.cpp Embeddings",
                    value="llamacpp",
                    description="Dedicated llama-server (embeddinggemma-2)",
                    default=is_llamacpp,
                ),
                discord.SelectOption(
                    label="OpenAI-compatible Embeddings",
                    value="openai",
                    description="Dedicated embedding server (TEI, Ollama, OpenAI)",
                    default=(not inherited and not is_llamacpp),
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
            await switch_provider(interaction.client, target=self.target, inherit=True)
        else:
            await switch_provider(interaction.client, target=self.target, engine_name=selected)

        view: AdminPanelView = self.view  # type: ignore[assignment]
        await view.refresh(interaction)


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
        elif target in ("transcription", "speech"):
            endpoint = getattr(config, target)
            current_host = endpoint.root_url
            current_key = endpoint.api_key
            current_model = getattr(config, f"{target}_model") or ""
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
            placeholder=f"Current: {current_key or 'none'} (leave blank to keep unchanged)"[:100],
            required=False,
            max_length=150,
        )
        self.model_input = discord.ui.TextInput(
            label="Active Model / Route",
            placeholder=f"Current: {current_model or 'unset'} (leave blank to keep, 'unset' to clear)"[:100],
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

        key_raw = self.key_input.value.strip()
        if not key_raw:
            key_val = None
        elif key_raw.lower() in ("unset", "none", "clear"):
            key_val = ""
        else:
            key_val = key_raw

        model_raw = self.model_input.value.strip()
        if not model_raw:
            model_val = None
        elif model_raw.lower() in ("unset", "none", "clear"):
            model_val = ""
        else:
            model_val = model_raw

        await switch_provider(
            interaction.client,
            target=self.target,
            host=host_val,
            api_key=key_val,
            model=model_val,
        )
        await self.panel_view.refresh(interaction)


class _TargetEditButton(discord.ui.Button):
    def __init__(self, target: str) -> None:
        self.target = target
        super().__init__(label="Custom Endpoint", style=discord.ButtonStyle.secondary)

    async def callback(self, interaction: discord.Interaction) -> None:
        await interaction.response.send_modal(_TargetEditModal(self.view, self.target))  # type: ignore[arg-type]


class _TargetTestButton(discord.ui.Button):
    def __init__(self, target: str) -> None:
        self.target = target
        super().__init__(label="🔌 Test Connection", style=discord.ButtonStyle.secondary)

    async def callback(self, interaction: discord.Interaction) -> None:
        from bananabot.router_state import test_provider

        await interaction.response.defer(ephemeral=True)
        ok, msg = await test_provider(interaction.client, target=self.target)
        await interaction.followup.send(msg, ephemeral=True)


class _TargetResetButton(discord.ui.Button):
    def __init__(self, target: str) -> None:
        self.target = target
        label = "Reset to Default" if target != "chat" else "Reset Target"
        super().__init__(label=label, style=discord.ButtonStyle.secondary)

    async def callback(self, interaction: discord.Interaction) -> None:
        from bananabot.router_state import reset_provider

        await interaction.response.defer()
        await reset_provider(interaction.client, target=self.target)
        view: AdminPanelView = self.view  # type: ignore[assignment]
        await view.refresh(interaction)


class _ModelGroupSelect(discord.ui.Select):
    def __init__(self, target: str, groups: dict[str, list[str]], selected_group: str) -> None:
        self.target = target
        options = []
        for grp, m_list in list(groups.items())[:25]:
            count = len(m_list)
            label = f"{grp.title()} ({count})" if not grp.startswith("⭐") else f"{grp} ({count})"
            desc = f"Filter models by {grp}"[:100]
            options.append(
                discord.SelectOption(
                    label=label[:100],
                    value=grp,
                    description=desc,
                    default=(grp == selected_group),
                )
            )
        super().__init__(
            placeholder="Select provider prefix or group...",
            min_values=1,
            max_values=1,
            options=options,
        )

    async def callback(self, interaction: discord.Interaction) -> None:
        view: AdminPanelView = self.view  # type: ignore[assignment]
        view.selected_model_group = self.values[0]
        await view.refresh(interaction)


class _ModelSelect(discord.ui.Select):
    def __init__(self, target: str, models: list[str], current_model: str | None) -> None:
        self.target = target
        from bananabot.model_state import get_vision_capable_models

        vision_capable = get_vision_capable_models()
        options = []
        for m in models[:25]:
            is_active = (m == current_model)
            is_vision = m in vision_capable
            desc_parts = []
            if is_active:
                desc_parts.append("⭐ Active")
            if is_vision:
                desc_parts.append("👁️ Vision")
            desc = " · ".join(desc_parts) if desc_parts else None

            label = m if len(m) <= 100 else m[:97] + "..."
            options.append(
                discord.SelectOption(
                    label=label,
                    value=m[:100],
                    description=desc,
                    default=is_active,
                )
            )
        super().__init__(
            placeholder=f"Select active route/model for {target.title()}...",
            min_values=1,
            max_values=1,
            options=options,
        )

    async def callback(self, interaction: discord.Interaction) -> None:
        from bananabot.router_state import switch_provider

        selected_model = self.values[0]
        await interaction.response.defer()
        await switch_provider(interaction.client, target=self.target, model=selected_model)
        view: AdminPanelView = self.view  # type: ignore[assignment]
        await view.refresh(interaction)


class _ModelSearchButton(discord.ui.Button):
    def __init__(self, target: str, is_router: bool = False) -> None:
        self.target = target
        label = "🔍 Custom Route" if is_router else "🔍 Custom Model"
        super().__init__(label=label, style=discord.ButtonStyle.secondary)

    async def callback(self, interaction: discord.Interaction) -> None:
        view: AdminPanelView = self.view  # type: ignore[assignment]
        await interaction.response.send_modal(_ModelSearchModal(view, self.target))


class _ModelSearchModal(discord.ui.Modal):
    def __init__(self, panel_view: AdminPanelView, target: str) -> None:
        super().__init__(title=f"Set {target.title()} Model / Route")
        self.panel_view = panel_view
        self.target = target

        from bananabot.engines import engine

        current_model = engine.slots[target].active if target in engine.slots else ""

        self.model_input = discord.ui.TextInput(
            label="Model ID or Route Name",
            default=current_model or "",
            placeholder="e.g. anthropic/claude-3-7-sonnet or my-custom-model",
            required=True,
            max_length=150,
        )
        self.add_item(self.model_input)

    async def on_submit(self, interaction: discord.Interaction) -> None:
        from bananabot.router_state import switch_provider

        await interaction.response.defer()
        val = self.model_input.value.strip()
        await switch_provider(interaction.client, target=self.target, model=val)
        await self.panel_view.refresh(interaction)


class _TargetRefreshButton(discord.ui.Button):
    def __init__(self, target: str) -> None:
        self.target = target
        super().__init__(label="🔄 Refresh", style=discord.ButtonStyle.secondary)

    async def callback(self, interaction: discord.Interaction) -> None:
        from bananabot.model_cache import model_cache

        await interaction.response.defer()
        model_cache.invalidate(self.target)
        client = getattr(interaction.client, "client", None)
        await model_cache.get_available_models(self.target, client=client, force_refresh=True)
        view: AdminPanelView = self.view  # type: ignore[assignment]
        await view.refresh(interaction)


# Backward compatibility aliases
_RouterEngineSelect = lambda: _TargetEngineSelect("chat")  # noqa: E731
_RouterEndpointButton = lambda: _TargetEditButton("chat")  # noqa: E731
_RouterTestButton = lambda: _TargetTestButton("chat")  # noqa: E731
_RouterResetButton = lambda: _TargetResetButton("chat")  # noqa: E731


# ── Persona Components ────────────────────────────────────────────────────────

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
        await _defer_interaction(interaction)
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
        await _defer_interaction(interaction)
        set_global_default_persona(self.persona_id)
        await view.refresh(interaction)


class _PersonaVoiceButton(discord.ui.Button):
    """Makes this persona the one /voice live speaks as; again to follow the default."""

    def __init__(self, persona_id: str, is_active: bool = False) -> None:
        self.persona_id = persona_id
        self.is_active = is_active
        label = "🎙️ Voice persona" if is_active else "🎙️ Use for voice"
        style = discord.ButtonStyle.success if is_active else discord.ButtonStyle.secondary
        super().__init__(label=label, style=style)

    async def callback(self, interaction: discord.Interaction) -> None:
        from bananabot.persona_manager import set_voice_persona

        view: AdminPanelView = self.view  # type: ignore[assignment]
        await _defer_interaction(interaction)
        set_voice_persona(None if self.is_active else self.persona_id)
        await view.refresh(interaction)


# The whole panel shares Discord's 4000-character text budget.
_PROMPT_PREVIEW_CHARS = 1500


def _prompt_block(prompt: str) -> str:
    text = (prompt or "").strip() or "(empty prompt)"
    if len(text) > _PROMPT_PREVIEW_CHARS:
        text = text[:_PROMPT_PREVIEW_CHARS].rstrip() + "\n… (truncated — Edit to see it all)"
    return "```\n" + text.replace("```", "ˋˋˋ") + "\n```"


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
        await _defer_interaction(interaction)
        try:
            delete_custom_persona(self.persona_id)
            view.selected_persona = None
            await view.refresh(interaction)
        except Exception as exc:
            await interaction.followup.send(f"⚠️ Error deleting persona: {exc}", ephemeral=True)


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
        from bananabot.persona_manager import (
            BUILTIN_PERSONAS,
            delete_custom_persona,
            get_global_default_persona_id,
            save_custom_persona,
            set_global_default_persona,
        )

        clean_slug = re.sub(r"[^a-zA-Z0-9_\-]", "_", self.slug_input.value.lower().strip()).strip("_-")
        if not clean_slug:
            await interaction.response.send_message("⚠️ Persona ID cannot be empty.", ephemeral=True)
            return

        if clean_slug in BUILTIN_PERSONAS:
            await interaction.response.send_message(
                f"⚠️ '{clean_slug}' is a reserved built-in persona ID.", ephemeral=True
            )
            return

        await _defer_interaction(interaction)

        was_global = False
        if self.original_id and self.original_id != clean_slug:
            was_global = get_global_default_persona_id() == self.original_id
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
            await interaction.followup.send(f"⚠️ Error saving persona: {exc}", ephemeral=True)
            return

        if was_global:
            set_global_default_persona(saved.id)

        self.panel_view.selected_persona = saved.id
        await self.panel_view.refresh(interaction)


# ── Diagnostics Components ───────────────────────────────────────────────────

class _AbortAllOpsButton(discord.ui.Button):
    def __init__(self) -> None:
        super().__init__(label="🛑 Abort All In-Flight", style=discord.ButtonStyle.danger)

    async def callback(self, interaction: discord.Interaction) -> None:
        await interaction.response.defer()
        from bananabot.generation import active_ops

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

        log.info(f"🛑 Admin {interaction.user} cancelled {cancelled} in-flight operation(s) via Diagnostics.")
        view: AdminPanelView = self.view  # type: ignore[assignment]
        await view.refresh(interaction)


class _DiagnosticsRefreshButton(discord.ui.Button):
    def __init__(self) -> None:
        super().__init__(label="🔄 Refresh Diagnostics", style=discord.ButtonStyle.secondary)

    async def callback(self, interaction: discord.Interaction) -> None:
        await interaction.response.defer()
        view: AdminPanelView = self.view  # type: ignore[assignment]
        await view.refresh(interaction)


# ── Entry Point ───────────────────────────────────────────────────────────────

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
    view.bot = interaction.client
    await interaction.response.send_message(view=view, ephemeral=True)
    view.message = await interaction.original_response()
