"""What the admin can change, described once for every front-end.

The switches, lockdown, thinking mode and runtime settings, as plain data plus
getters and setters. The web admin page renders all of it; the Discord panel
uses the few it needs in an emergency. Nothing here knows about Discord or HTTP.
"""
from __future__ import annotations

from typing import Callable

from bananabot.settings import runtime_settings
from bananabot.interfaces.admin import CapabilityInfo, SettingView, SettingsSection, Switch


def make_switch(
    key: str, label: str, description: str, getter: Callable[[], bool], setter: Callable[[bool], object],
    requires: tuple[str, ...] | frozenset[str] = (),
) -> Switch:
    """A `Switch` whose `requires` names are checked against the known
    capabilities, so a typo fails loudly (ValueError) like `@requires` does."""
    from bananabot.platform.capabilities import CAPABILITIES

    needs = frozenset(requires)
    unknown = sorted(needs - CAPABILITIES.keys())
    if unknown:
        raise ValueError(f"unknown capability name(s): {', '.join(unknown)}")
    return Switch(key, label, description, getter, setter, needs)


# Display order and heading of each switch group on the web page.
SWITCH_GROUP_TITLES: dict[str, str] = {
    "formatting": "How replies look",
    "traces": "Thinking & tool use",
    "sandbox": "Sandbox",
    "moderation": "Memory & fallbacks",
    "audio": "Voice",
}


def switches(group: str) -> list[Switch]:
    """The on/off settings one group shows, in display order.

    State modules are imported here rather than at module level because some
    of them read persisted state as they load; callers that never ask for
    switches shouldn't pay for that.
    """
    from bananabot.audio import audio_state
    from bananabot.settings import flags

    groups = {
        "formatting": [
            Switch("footer", "📝 Footer", "Model, speed and tools under each reply",
                   flags.is_footer_enabled, flags.set_footer_enabled),
            Switch("mermaid", "📊 Mermaid source", "Keep diagram source next to the rendered image",
                   flags.is_mermaid_text_enabled, flags.set_mermaid_text_enabled),
            Switch("math", "🧮 Math source", "Keep LaTeX next to the rendered formula",
                   flags.is_math_text_enabled, flags.set_math_text_enabled),
            Switch("table", "📋 Table source", "Keep the markdown table next to its image",
                   flags.is_table_text_enabled, flags.set_table_text_enabled),
        ],
        "traces": [
            make_switch("show_thinking", "💭 Thinking trace", "Post the model's reasoning in a thread",
                   flags.is_show_thinking_enabled, flags.set_show_thinking_enabled, requires=("Threads",)),
            Switch("show_artifacts", "🧩 Artifacts", "Show generated artifacts in the trace",
                   flags.is_show_artifacts_enabled, flags.set_show_artifacts_enabled),
            Switch("show_tools", "🔧 Tool calls", "List the tools a reply used",
                   flags.is_show_tools_enabled, flags.set_show_tools_enabled),
        ],
        "sandbox": [
            Switch("sandbox_open", "🌍 Open network",
                   "Commands reach any public website. Off: you approve each uncommon one. Your local network is blocked either way",
                   flags.is_sandbox_open_enabled, flags.set_sandbox_open_enabled),
        ],
        "moderation": [
            Switch("banter", "🎭 Banter", "Chime into busy channels unprompted, now and then",
                   flags.is_banter_enabled, flags.set_banter_enabled),
            Switch("bot_replies", "🤖 Talk to bots", "Answer other bots that @mention it",
                   flags.is_bot_replies_enabled, flags.set_bot_replies_enabled),
            Switch("auto_memory", "🧠 Auto memory", "Show the model saved notes that match each message",
                   flags.is_auto_memory_enabled, flags.set_auto_memory_enabled),
            Switch("short_tool_list", "🔧 Short tool list",
                   "Show the model the everyday tools and let it load the others: easier for small models",
                   flags.is_short_tool_list_enabled, flags.set_short_tool_list_enabled),
            Switch("external_web_fallback", "🌐 External web fallback", "Use outside services when web search fails",
                   flags.is_external_web_fallback_enabled,
                   flags.set_external_web_fallback_enabled),
            Switch("external_chart_fallback", "📈 External chart fallback", "Use an outside renderer when charts fail",
                   flags.is_external_chart_fallback_enabled,
                   flags.set_external_chart_fallback_enabled),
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
    from bananabot.settings.flags import is_locked as _is_locked

    return _is_locked()


async def engage_lockdown(by_id: int | str, by_name: str) -> int:
    """Lock the bot and cancel everything in flight; returns how many ops.

    Engaging is more than flipping the flag: running generations are aborted
    too, which is what makes it a kill switch. Every front-end goes through
    here so they cancel identically.
    """
    from bananabot.settings.flags import set_locked

    # Cancels even when the save fails (SaveFailed): the lock holds until a restart.
    try:
        set_locked(True)
    finally:
        cancelled = await cancel_all(by_id, by_name)
    return cancelled


async def cancel_all(by_id: int | str, by_name: str) -> int:
    """Abort every generation in flight; returns how many."""
    from bananabot.pipeline import generation

    cancelled = 0
    for key in list(generation.active_ops):
        cancelled += bool(await generation.cancel_active_op(key, by_id, by_name))
    return cancelled


def lift_lockdown() -> None:
    from bananabot.settings.flags import set_locked

    set_locked(False)


# ── Thinking mode ─────────────────────────────────────────────────────────────

THINKING_MODES: tuple[str, ...] = ("auto", "on", "off")


def thinking_mode() -> str:
    from bananabot.settings import thinking_state

    return thinking_state.get_thinking_mode()


def set_thinking_mode(mode: str) -> None:
    """Raises ValueError for anything but auto/on/off."""
    from bananabot.settings import thinking_state

    thinking_state.set_thinking_mode(mode)


# ── Runtime settings ──────────────────────────────────────────────────────────


# The runtime settings, grouped as the Settings page shows them.
# `web_admin_port` is deliberately absent: changing it from the page being served
# would cut the admin off, so only the command line does (`bananabot.admin --port`).
SETTINGS_SECTIONS: tuple[SettingsSection, ...] = (
    SettingsSection("Context & limits", (
        "default_context_messages", "context_length", "temperature", "scrollback_blob_messages", "max_attachment_bytes",
        "max_tool_calls",
    )),
    SettingsSection("Timeouts", (
        "stream_idle_timeout_seconds", "tool_timeout_seconds", "image_timeout_seconds",
        "music_timeout_seconds", "stream_retry_attempts",
    ), advanced=True),
    SettingsSection("Rate limits", ("rate_limit_requests", "rate_limit_window_seconds", "max_parallel_requests")),
    SettingsSection("How replies look", ("squeeze_code_chars",)),  # shares its card with the switches of that name
    SettingsSection("Banter", ("banter_chance", "banter_min_messages", "banter_cooldown_seconds")),
    SettingsSection("Voice messages", ("max_transcription_seconds",)),
    SettingsSection("Voice calls", (
        "max_voice_playback_seconds", "voice_volume_percent",
        "voice_idle_disconnect_seconds", "live_silence_ms",
    )),
    SettingsSection("Message record", ("message_record_per_conversation", "message_record_retention_days")),
)


def describe_setting(key: str) -> SettingView:
    setting = runtime_settings.SETTINGS[key]
    return SettingView(
        key=key,
        label=setting.label,
        help=setting.help,
        minimum=setting.minimum,
        maximum=setting.maximum,
        current=runtime_settings.current(key),
        default=runtime_settings.default(key),
    )


def set_setting(key: str, raw: str) -> str:
    """Apply one setting; returns an error line, or "" on success.

    "unset"/"none"/"clear"/"default" restore the code default, in
    any letter case.
    """
    return runtime_settings.set_setting(key, raw)


def clear_setting(key: str) -> None:
    runtime_settings.clear_setting(key)


# ── Which page owns what ──────────────────────────────────────────────────────

# The Social and Voice pages own these; the Settings page shows the rest, so
# nothing shows twice.
SOCIAL_SWITCH_KEYS: tuple[str, ...] = ("bot_replies", "banter", "show_thinking")
SOCIAL_SETTING_KEYS: tuple[str, ...] = (
    "banter_chance", "banter_min_messages", "banter_cooldown_seconds",
    "message_record_per_conversation", "message_record_retention_days",
)
VOICE_MESSAGE_SWITCH_KEYS: tuple[str, ...] = ("transcription", "voice_replies")
VOICE_MESSAGE_SETTING_KEYS: tuple[str, ...] = ("max_transcription_seconds",)
VOICE_CALL_SWITCH_KEYS: tuple[str, ...] = ("live_transcript",)
VOICE_CALL_SETTING_KEYS: tuple[str, ...] = (
    "voice_volume_percent", "live_silence_ms", "voice_idle_disconnect_seconds", "max_voice_playback_seconds",
)
OWNED_ELSEWHERE: frozenset[str] = frozenset(
    SOCIAL_SWITCH_KEYS + SOCIAL_SETTING_KEYS + VOICE_MESSAGE_SWITCH_KEYS + VOICE_MESSAGE_SETTING_KEYS
    + VOICE_CALL_SWITCH_KEYS + VOICE_CALL_SETTING_KEYS
)


def find_switch(key: str) -> Switch | None:
    """The switch with this key, from any group, or None."""
    for group in SWITCH_GROUP_TITLES:
        for sw in switches(group):
            if sw.key == key:
                return sw
    return None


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
    "Commands": CapabilityInfo("Commands", "terminal", "Commands listed in the platform's own menu.", "Text commands work instead."),
}


def families_requiring(capability: str) -> list[str]:
    """Names of the tool families with at least one tool needing this
    capability, derived from the tools' own `@requires` marks."""
    from bananabot.interfaces.tools import tool_metadata
    from bananabot.tools import TOOL_FAMILIES

    return [
        name for name, tools in TOOL_FAMILIES.items()
        if any(capability in tool_metadata(t).requires for t in tools)
    ]
