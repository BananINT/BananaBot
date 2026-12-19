"""
registry.py — what the admin can change, described once for every front-end.

The Discord admin panel and the web admin page both edit the same switches,
lockdown, thinking mode and runtime settings. Defining them here, as plain data
plus getters and setters, keeps the two from drifting apart: a switch added
here appears in both. Nothing in this module knows about Discord or HTTP.
"""
from __future__ import annotations

from typing import Any, NamedTuple

from bananabot import runtime_settings


class Switch(NamedTuple):
    key: str
    label: str
    description: str
    getter: Any
    setter: Any
    # Platform capabilities (names in platform.capabilities.CAPABILITIES) the
    # setting only has an effect with. Build via `make_switch` to validate them.
    requires: frozenset[str] = frozenset()


def make_switch(
    key: str, label: str, description: str, getter: Any, setter: Any, requires: tuple[str, ...] | frozenset[str] = (),
) -> Switch:
    """A `Switch` whose `requires` names are checked against the known
    capabilities, so a typo fails loudly (ValueError) like `@requires` does."""
    from bananabot.platform.capabilities import CAPABILITIES

    needs = frozenset(requires)
    unknown = sorted(needs - CAPABILITIES.keys())
    if unknown:
        raise ValueError(f"unknown capability name(s): {', '.join(unknown)}")
    return Switch(key, label, description, getter, setter, needs)


# Display order and heading of each switch group (the web page renders these;
# the Discord panel draws its own headings around the same groups).
SWITCH_GROUP_TITLES: dict[str, str] = {
    "formatting": "Rendering & formatting",
    "traces": "Traces & thinking",
    "moderation": "Moderation",
    "audio": "Audio",
}


def switches(group: str) -> list[Switch]:
    """The on/off settings one group shows, in display order.

    State modules are imported here rather than at module level because some
    of them read persisted state as they load; callers that never ask for
    switches shouldn't pay for that.
    """
    from bananabot import audio_state, discussion_state, external_services_state, footer_state, render_state
    from bananabot import banter_state, bot_chat_state, memory_state

    groups = {
        "formatting": [
            Switch("footer", "📝 Footer", "Model, speed and tools under each reply",
                   footer_state.is_footer_enabled, footer_state.set_footer_enabled),
            Switch("mermaid", "📊 Mermaid source", "Keep diagram source next to the rendered image",
                   render_state.is_mermaid_text_enabled, render_state.set_mermaid_text_enabled),
            Switch("math", "🧮 Math source", "Keep LaTeX next to the rendered formula",
                   render_state.is_math_text_enabled, render_state.set_math_text_enabled),
            Switch("table", "📋 Table source", "Keep the markdown table next to its image",
                   render_state.is_table_text_enabled, render_state.set_table_text_enabled),
        ],
        "traces": [
            make_switch("show_thinking", "💭 Thinking trace", "Post the model's reasoning in a thread",
                   discussion_state.is_show_thinking_enabled, discussion_state.set_show_thinking_enabled, requires=("Threads",)),
            Switch("show_artifacts", "🧩 Artifacts", "Show generated artifacts in the trace",
                   discussion_state.is_show_artifacts_enabled, discussion_state.set_show_artifacts_enabled),
            Switch("show_tools", "🔧 Tool calls", "List the tools a reply used",
                   discussion_state.is_show_tools_enabled, discussion_state.set_show_tools_enabled),
        ],
        "moderation": [
            Switch("banter", "🎭 Banter", "Chime into busy channels unprompted, now and then",
                   banter_state.is_banter_enabled, banter_state.set_banter_enabled),
            Switch("bot_replies", "🤖 Talk to bots", "Answer other bots that @mention it",
                   bot_chat_state.is_bot_replies_enabled, bot_chat_state.set_bot_replies_enabled),
            Switch("auto_memory", "🧠 Auto memory", "Show the model saved notes that match each message",
                   memory_state.is_auto_memory_enabled, memory_state.set_auto_memory_enabled),
            Switch("external_web_fallback", "🌐 External web fallback", "Use outside services when web search fails",
                   external_services_state.is_external_web_fallback_enabled,
                   external_services_state.set_external_web_fallback_enabled),
            Switch("external_chart_fallback", "📈 External chart fallback", "Use an outside renderer when charts fail",
                   external_services_state.is_external_chart_fallback_enabled,
                   external_services_state.set_external_chart_fallback_enabled),
        ],
        "audio": [
            Switch("transcription", "🎧 Transcription", "Hear voice messages, audio and video sound",
                   audio_state.is_transcription_enabled, audio_state.set_transcription_enabled),
            make_switch("voice_replies", "🗣️ Spoken replies", "Answer a voice message out loud as well",
                   audio_state.is_voice_replies_enabled, audio_state.set_voice_replies_enabled, requires=("Voice",)),
            make_switch("live_transcript", "🎙️ Live transcript", "Write /voice live exchanges into the channel chat",
                   audio_state.is_live_transcript_enabled, audio_state.set_live_transcript_enabled, requires=("VoiceChannels",)),
        ],
    }
    return groups[group]


# ── Lockdown ──────────────────────────────────────────────────────────────────

def is_locked() -> bool:
    from bananabot.lockdown_state import is_locked as _is_locked

    return _is_locked()


async def engage_lockdown(by_id: int | str, by_name: str) -> int:
    """Lock the bot and cancel everything in flight; returns how many ops.

    Engaging is more than flipping the flag: running generations are aborted
    too, which is what makes it a kill switch. Every front-end goes through
    here so they cancel identically.
    """
    from bananabot.generation import active_ops
    from bananabot.lockdown_state import set_locked

    set_locked(True)
    cancelled = 0
    for op in list(active_ops.values()):
        op.aborted_by_id = by_id  # type: ignore[assignment]
        op.aborted_by_name = by_name
        if op.stream:
            try:
                await op.stream.cancel()
            except Exception:
                pass
        elif op.task:
            op.task.cancel()
        cancelled += 1
    return cancelled


def lift_lockdown() -> None:
    from bananabot.lockdown_state import set_locked

    set_locked(False)


# ── Thinking mode ─────────────────────────────────────────────────────────────

THINKING_MODES: tuple[str, ...] = ("auto", "on", "off")


def thinking_mode() -> str:
    from bananabot import thinking_state

    return thinking_state.get_thinking_mode()


def set_thinking_mode(mode: str) -> None:
    """Raises ValueError for anything but auto/on/off."""
    from bananabot import thinking_state

    thinking_state.set_thinking_mode(mode)


# ── Runtime settings ──────────────────────────────────────────────────────────

class SettingsSection(NamedTuple):
    label: str
    keys: tuple[str, ...]


# The runtime settings, grouped as the Discord panel's buttons group them.
# `web_admin_port` is deliberately absent: it is edited from the Discord panel
# only, since changing it from the page being served would cut the session.
SETTINGS_SECTIONS: tuple[SettingsSection, ...] = (
    SettingsSection("Context & limits", (
        "default_context_messages", "context_length", "scrollback_blob_messages", "max_attachment_bytes",
    )),
    SettingsSection("Timeouts", (
        "stream_idle_timeout_seconds", "tool_timeout_seconds", "image_timeout_seconds",
        "music_timeout_seconds", "stream_retry_attempts",
    )),
    SettingsSection("Rate limits", ("rate_limit_requests", "rate_limit_window_seconds")),
    SettingsSection("Behaviour", (
        "max_tool_calls", "squeeze_code_chars", "banter_chance", "banter_min_messages", "banter_cooldown_seconds",
    )),
    SettingsSection("Audio & voice", (
        "max_transcription_seconds", "max_voice_playback_seconds", "voice_volume_percent",
        "voice_idle_disconnect_seconds", "live_silence_ms",
    )),
    SettingsSection("Message record", ("message_record_per_conversation", "message_record_retention_days")),
)


class SettingView(NamedTuple):
    key: str
    label: str
    minimum: float
    maximum: float
    current: Any  # None when unset (context_length's "auto")
    default: Any


def describe_setting(key: str) -> SettingView:
    setting = runtime_settings.SETTINGS[key]
    return SettingView(
        key=key,
        label=setting.label,
        minimum=setting.minimum,
        maximum=setting.maximum,
        current=runtime_settings.current(key),
        default=runtime_settings._DEFAULTS_BY_ATTR.get(setting.attr),
    )


def set_setting(key: str, raw: str) -> str:
    """Apply one setting; returns an error line, or "" on success.

    "unset"/"none"/"clear"/"default" restore the code default, exactly as in
    the Discord panel.
    """
    return runtime_settings.set_setting(key, raw)


def clear_setting(key: str) -> None:
    runtime_settings.clear_setting(key)


# ── Social settings ───────────────────────────────────────────────────────────

# What the web admin's Social page owns. The web Overview and Settings pages
# skip these so nothing shows twice; the Discord panel still lists them where
# it always did (the switch groups and SETTINGS_SECTIONS above are unchanged).
SOCIAL_SWITCH_KEYS: tuple[str, ...] = ("bot_replies", "banter", "show_thinking", "voice_replies", "live_transcript")
SOCIAL_SETTING_KEYS: tuple[str, ...] = (
    "banter_chance", "banter_min_messages", "banter_cooldown_seconds",
    "message_record_per_conversation", "message_record_retention_days",
)


def find_switch(key: str) -> Switch | None:
    """The switch with this key, from any group, or None."""
    for group in SWITCH_GROUP_TITLES:
        for sw in switches(group):
            if sw.key == key:
                return sw
    return None


class CapabilityInfo(NamedTuple):
    label: str
    icon: str
    enables: str
    fallback: str  # what happens on a platform without it; "" when nothing needs saying


# Platform capabilities in the order the Social page shows them, with plain
# copy taken from how the core actually uses each one.
CAPABILITY_INFO: dict[str, CapabilityInfo] = {
    "Editable": CapabilityInfo("Live replies", "edit", "Streamed replies and approval prompts that update in place.",
                               "The reply is sent once and prompts stay as sent."),
    "Threads": CapabilityInfo("Threads", "forum", "The thinking trace is posted in a thread.", ""),
    "Voice": CapabilityInfo("Voice messages", "record_voice_over", "Spoken replies to voice messages.", "Replies are text only."),
    "VoiceChannels": CapabilityInfo("Voice channels", "call", "Live voice conversations and the voice tools.", ""),
    "Polls": CapabilityInfo("Polls", "ballot", "The bot can create polls.", ""),
    "History": CapabilityInfo("History", "history", "Search and recall tools read past messages from the platform.",
                              "Tools use the bot's own message record instead."),
    "Directory": CapabilityInfo("Directory", "group", "Look up members, channels and roles by name.", ""),
    "Reactions": CapabilityInfo("Reactions", "add_reaction", "Reaction controls on messages.", ""),
    "Commands": CapabilityInfo("Slash commands", "terminal", "Commands registered with the platform.", "Text commands work instead."),
    "Interactive": CapabilityInfo("Buttons", "touch_app", "Approval buttons users can press.", "Approvals are asked in text."),
    "Typing": CapabilityInfo("Typing indicator", "chat", "Shows the bot is typing while it works.", ""),
}


def switches_requiring(capability: str) -> list[Switch]:
    """The switches that only matter on platforms with this capability."""
    return [sw for g in SWITCH_GROUP_TITLES for sw in switches(g) if capability in sw.requires]


def families_requiring(capability: str) -> list[str]:
    """Names of the tool families with at least one tool needing this
    capability, derived from the tools' own `@requires` marks."""
    from bananabot.tools import TOOL_FAMILIES

    return [
        name for name, tools in TOOL_FAMILIES.items()
        if any(capability in getattr(t, "__requires__", frozenset()) for t in tools)
    ]


def family_platforms(name: str) -> frozenset[str]:
    """Platforms a tool family is limited to, from its tools' `@only_on`
    marks (union). Empty means it is offered on any platform."""
    from bananabot.tools import TOOL_FAMILIES

    found: set[str] = set()
    for tool in TOOL_FAMILIES.get(name, ()):
        found |= getattr(tool, "__platforms__", frozenset())
    return frozenset(found)
