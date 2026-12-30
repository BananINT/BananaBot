"""
Admin-tunable numeric knobs, editable without a restart.

Settings persist in data/config.json, laid over config.py's code defaults;
clearing one restores its default. Every existing `config.foo` read site sees
a change immediately.

Deliberately a fixed table, not reflection over the Config dataclass: a field
becomes editable here because it's listed, never by accident just because it
exists on Config. Connection details stay out: platform credentials, admins,
providers and models have pages (and keys) of their own.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Union

from bananabot.settings.config import config
from bananabot.log import get_logger
from bananabot.settings.persisted_state import load_dict, save_dict

log = get_logger(__name__)

_KEY = "runtime_settings"


@dataclass(frozen=True)
class Setting:
    attr: str  # Config attribute name
    label: str  # shown in the admin panel
    kind: type  # int or float
    minimum: float
    maximum: float
    help: str = ""  # what it changes, for someone who has not read the code


SETTINGS: dict[str, Setting] = {
    "max_attachment_bytes": Setting(
        "max_attachment_bytes", "Attachment limit (MB, 0 = unlimited)", int,
        0, 2**63 - 1,
        help="The largest file the bot downloads to read.",
    ),
    "default_context_messages": Setting(
        "default_context_messages", "Default context messages", int, 0, 50,
        help="How many earlier messages the bot reads before answering.",
    ),
    "context_length": Setting(
        "context_length", "Context length (tokens)", int, 512, 1_000_000,
        help="How much the chat model can hold. Leave blank to ask the model.",
    ),
    "temperature": Setting(
        "temperature", "Temperature", float, 0.0, 2.0,
        help="0 is steady, higher is more varied. Blank leaves it to the server. Not used by Anthropic models.",
    ),
    "stream_idle_timeout_seconds": Setting(
        "stream_idle_timeout_seconds", "Stream idle timeout (s)", int, 5, 3600,
        help="Give up on a reply when the model stays silent this long.",
    ),
    "tool_timeout_seconds": Setting(
        "tool_timeout_seconds", "Tool timeout (s)", int, 5, 600,
        help="Stop a tool that takes longer than this.",
    ),
    "image_timeout_seconds": Setting(
        "image_timeout_seconds", "Image generation timeout (s)", int, 30, 3600,
        help="Stop waiting for a picture after this long.",
    ),
    "music_timeout_seconds": Setting(
        "music_timeout_seconds", "Music generation timeout (s)", int, 30, 3600,
        help="Stop waiting for a song after this long.",
    ),
    "message_record_per_conversation": Setting(
        "message_record_per_conversation", "Message record per conversation (0=off)",
        int, 0, 100_000,
        help="How many messages the bot keeps for each conversation.",
    ),
    "message_record_retention_days": Setting(
        "message_record_retention_days", "Message record retention (days)", int, 1, 3650,
        help="Older messages are deleted from the record.",
    ),
    "max_tool_calls": Setting(
        "max_tool_calls", "Max tool calls per reply", int, 1, 500,
        help="Stops a reply that keeps calling tools without finishing.",
    ),
    "stream_retry_attempts": Setting(
        "stream_retry_attempts", "Retries of an empty model stream", int, 0, 5,
        help="Ask again when the model answers with nothing.",
    ),
    "max_parallel_requests": Setting(
        "max_parallel_requests", "Requests answered at once", int, 1, 64,
        help="A local model usually manages one. Applies after a restart.",
    ),
    "rate_limit_requests": Setting(
        "rate_limit_requests", "Rate limit (requests)", int, 1, 1000,
        help="How many requests one person can make in the window below.",
    ),
    "rate_limit_window_seconds": Setting(
        "rate_limit_window_seconds", "Rate limit window (s)", int, 1, 86400,
        help="The period those requests are counted over.",
    ),
    "scrollback_blob_messages": Setting(
        "scrollback_blob_messages", "Earlier messages whose attachments are read in full", int, 0, 50,
        help="Reading more old attachments costs time and context.",
    ),
    "squeeze_code_chars": Setting(
        "squeeze_code_chars", "Collapse code blocks longer than (characters)", int, 100, 4000,
        help="Longer code is sent as a file or folded away.",
    ),
    "banter_chance": Setting(
        "banter_chance", "Banter chance (0-1)", float, 0.0, 1.0,
        help="How likely the bot is to join in, for each message: 0.015 is 1.5%.",
    ),
    "banter_min_messages": Setting(
        "banter_min_messages", "Banter min messages", int, 0, 1000,
        help="Messages that must pass before it may join in again.",
    ),
    "banter_cooldown_seconds": Setting(
        "banter_cooldown_seconds", "Banter cooldown (s)", int, 0, 86400,
        help="The least time between two such remarks.",
    ),
    "max_transcription_seconds": Setting(
        "max_transcription_seconds", "Max transcription length (s)", int, 10, 14400,
        help="Longer audio is not transcribed.",
    ),
    "max_voice_playback_seconds": Setting(
        "max_voice_playback_seconds", "Max voice playback (s)", int, 10, 14400,
        help="The longest track played into a call.",
    ),
    "voice_volume_percent": Setting(
        "voice_volume_percent", "Voice channel volume (%)", int, 0, 200,
        help="How loud the bot is in a call.",
    ),
    "voice_idle_disconnect_seconds": Setting(
        "voice_idle_disconnect_seconds", "Voice idle disconnect (s, 0=never)", int, 0, 86400,
        help="Leave a call when nothing happens for this long.",
    ),
    "live_silence_ms": Setting(
        "live_silence_ms", "Live: pause that ends a turn (ms)", int, 200, 5000,
        help="How long you pause before the bot takes its turn.",
    ),
    "web_admin_port": Setting(
        "web_admin_port", "Web admin port", int, 1024, 65535,
    ),
}


# config.py's own values, taken before anything persisted is laid over them.
_DEFAULTS_BY_ATTR: dict[str, Union[int, float, None]] = {
    s.attr: getattr(config, s.attr) for s in SETTINGS.values()
}


def _apply_persisted() -> None:
    """Overlay the persisted overrides onto the config singleton. Runs once
    at import time below — anything not persisted keeps config.py's default."""
    overrides = load_dict(_KEY)
    for name, value in overrides.items():
        setting = SETTINGS.get(name)
        if setting is None:
            continue
        if setting.attr == "context_length" and (value is None or str(value).lower() in ("unset", "none", "0", "")):
            setattr(config, setting.attr, None)
            continue
        try:
            parsed = setting.kind(value)
            whole = type(value) is int  # JSON may hold a float setting as 1
            if not (
                (type(value) is setting.kind or (whole and setting.kind is float))
                and setting.minimum <= parsed <= setting.maximum
            ):
                raise ValueError("Invalid persisted setting")
            setattr(config, setting.attr, parsed)
        except (TypeError, ValueError):
            log.warning(f"Ignoring bad persisted value for '{name}': {value!r}")


def current(name: str) -> Union[int, float, None]:
    return getattr(config, SETTINGS[name].attr)


def default(name: str) -> Union[int, float, None]:
    return _DEFAULTS_BY_ATTR.get(SETTINGS[name].attr)


def clear_setting(name: str) -> None:
    """Clear an override, restoring its code default."""
    setting = SETTINGS.get(name)
    if setting is None:
        return
    overrides = load_dict(_KEY)
    if name in overrides:
        overrides.pop(name, None)
        save_dict(_KEY, overrides)

    setattr(config, setting.attr, _DEFAULTS_BY_ATTR[setting.attr])
    log.info(f"Runtime setting '{name}' cleared (reverted to {getattr(config, setting.attr)}).")


def set_setting(name: str, raw_value: str) -> str:
    """Parse, validate, persist, and apply one setting.

    Returns an error string on failure, empty string on success — a plain
    return rather than an exception because both callers (the panel's
    modals) just need one line to show the user, not a traceback.
    """
    setting = SETTINGS.get(name)
    if setting is None:
        return f"Unknown setting '{name}'."

    cleaned = raw_value.strip().lower()
    if cleaned in ("unset", "none", "clear", "default") or (setting.attr == "context_length" and cleaned in ("0", "auto")):
        clear_setting(name)
        return ""

    try:
        value = setting.kind(raw_value)
    except (TypeError, ValueError):
        return f"{setting.label} must be a number (or 'unset' to clear)."

    if not (setting.minimum <= value <= setting.maximum):
        return f"{setting.label} must be between {setting.minimum} and {setting.maximum}."

    setattr(config, setting.attr, value)

    overrides = load_dict(_KEY)
    overrides[name] = value
    save_dict(_KEY, overrides)

    log.info(f"Runtime setting '{name}' set to {value} by admin.")
    return ""


_apply_persisted()
