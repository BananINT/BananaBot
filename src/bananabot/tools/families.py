"""
tools/families.py — runtime enable/disable for whole families of built-in tools.

Mirrors mcp_client's admin toggle exactly: a *disabled* set persisted to
disk, checked once per request in get_all_tools, so a family that's
unwanted in a given deployment (or just misbehaving) can be turned off
without a restart or a code change. The set is of names disabled rather
than names enabled for the same reason mcp_client's is: a family added
later is live by default, not silently off until someone remembers it
exists.

There is no per-request override the way /ask's `mcp:` selection is one —
these are the tools that ship with the bot, not a server someone plugged
in, so there's no "not the caller's to decide" case to carve out. The
admin's toggle is simply what every request gets.
"""
from __future__ import annotations

from typing import Callable, NamedTuple

from bananabot.log import get_logger
from bananabot.persisted_state import load_disabled_set, save_disabled_set

log = get_logger(__name__)

_KEY = "disabled_tool_families"

_LEGACY_ALIASES: dict[str, list[str]] = {
    "image": ["image_generation"],
    "images": ["image_generation"],
    "web": ["web_search", "web_fetch"],
    "knowledge": ["knowledge_recall", "knowledge_manage"],
}


def _migrate_disabled(raw_disabled: set[str]) -> set[str]:
    """Migrate legacy family names in persisted state to decoupled families."""
    migrated = set(raw_disabled)
    changed = False
    for legacy_name, target_families in _LEGACY_ALIASES.items():
        if legacy_name in migrated:
            migrated.discard(legacy_name)
            migrated.update(target_families)
            changed = True
    if changed:
        save_disabled_set(_KEY, migrated)
        log.info(f"Migrated legacy tool families in persisted state: {migrated}")
    return migrated


_disabled_families: set[str] = _migrate_disabled(load_disabled_set(_KEY))


class FamilyText(NamedTuple):
    label: str
    does: str
    group: str


# What each family is to someone choosing whether the bot may use it, in the
# order the dashboard shows them. Every family of TOOL_FAMILIES is here (tested).
FAMILY_TEXT: dict[str, FamilyText] = {
    "knowledge_recall": FamilyText("Recall memories", "Looks up saved notes and documents", "Memory & messages"),
    "knowledge_manage": FamilyText("Save memories", "Adds, edits and deletes saved notes", "Memory & messages"),
    "search": FamilyText("Search messages", "Finds messages, people, channels and roles", "Memory & messages"),
    "history": FamilyText("Reopen attachments", "Reads a file sent earlier again", "Memory & messages"),
    "messaging": FamilyText("Send messages", "Writes to another chat when asked", "Memory & messages"),
    "polls": FamilyText("Polls", "Creates a poll", "Memory & messages"),
    "web_search": FamilyText("Web search", "Searches the internet", "Web"),
    "web_fetch": FamilyText("Read web pages", "Opens a link and reads it", "Web"),
    "video": FamilyText("Watch videos", "Follows an online video", "Web"),
    "image_generation": FamilyText("Create images", "Draws and edits pictures", "Pictures"),
    "media": FamilyText("Send images", "Attaches a picture from the web", "Pictures"),
    "memes": FamilyText("Memes", "Finds and makes memes, captions GIFs", "Pictures"),
    "charts": FamilyText("Charts", "Turns numbers into a chart", "Pictures"),
    "ocr": FamilyText("Read text in images", "Reads scans and screenshots", "Pictures"),
    "music": FamilyText("Music library", "Lists and sends tracks", "Sound"),
    "music_generation": FamilyText("Compose music", "Writes a new song", "Sound"),
    "speech": FamilyText("Speak", "Sends a reply as audio", "Sound"),
    "audio": FamilyText("Transcribe audio", "Writes down what is said in a file", "Sound"),
    "voice_channel": FamilyText("Voice channel", "Speaks and plays music in a call", "Sound"),
    "math": FamilyText("Maths", "Calculates exactly", "Everyday"),
    "time": FamilyText("Date and time", "Knows what time it is", "Everyday"),
    "reminders": FamilyText("Reminders", "Sets, lists and cancels reminders", "Everyday"),
    "sandbox": FamilyText("Run code", "Works with code and files in an isolated computer", "Everyday"),
    "planning": FamilyText("Plan long tasks", "Keeps a to-do list while it works", "Everyday"),
    "chaos": FamilyText("Jokes", "Silly tools for fun", "Everyday"),
}


def family_label(name: str) -> str:
    return FAMILY_TEXT[name].label if name in FAMILY_TEXT else name


class FamilyInfo(NamedTuple):
    name: str
    enabled: bool
    tool_count: int
    available: bool = True
    status_note: str = ""


def list_families(families: dict[str, list[Callable]]) -> list[FamilyInfo]:
    """Every known family, in the order `families` defines, with its state and availability."""
    from bananabot.model_targets import targets

    can_draw = targets["image"].backend is not None
    can_compose = targets["music"].backend is not None

    infos = []
    for name, tools in families.items():
        is_enabled = name not in _disabled_families
        is_avail = True
        status_note = ""
        if (name == "image_generation" and not can_draw) or (name == "music_generation" and not can_compose):
            is_avail = False
            status_note = "the model chosen for it cannot do this"
        infos.append(FamilyInfo(name, is_enabled, len(tools), is_avail, status_note))
    return infos


def is_family_enabled(name: str) -> bool:
    if name in _LEGACY_ALIASES:
        return all(t not in _disabled_families for t in _LEGACY_ALIASES[name])
    return name not in _disabled_families


def set_family_enabled(name: str, enabled: bool) -> None:
    targets = _LEGACY_ALIASES.get(name, [name])
    for target in targets:
        if enabled:
            _disabled_families.discard(target)
        else:
            _disabled_families.add(target)
    save_disabled_set(_KEY, _disabled_families)
    log.info(f"Tool family '{name}' {'enabled' if enabled else 'disabled'} by admin.")


def enabled_tools(families: dict[str, list[Callable]]) -> list[Callable]:
    """Tools from every family the admin hasn't disabled and the active backend supports."""
    from bananabot.model_targets import targets

    can_draw = targets["image"].backend is not None
    can_compose = targets["music"].backend is not None

    active: list[Callable] = []
    for name, tools in families.items():
        if name in _disabled_families:
            continue
        if (name == "image_generation" and not can_draw) or (name == "music_generation" and not can_compose):
            continue
        active.extend(tools)
    return active



# ── Voice ─────────────────────────────────────────────────────────────────────
#
# The families the live voice model (live_session.py) is offered: a separate
# choice, because every tool round is seconds of silence in a spoken
# conversation, and some tools (MCP above all) aren't something to hand to a
# voice nobody is reading the output of. Stored as the families that are ON,
# unlike the global toggle: voice starts small and is opted into.

_VOICE_KEY = "voice_tool_families"
DEFAULT_VOICE_FAMILIES = frozenset({"time", "math", "voice_channel"})


def voice_families() -> set[str]:
    from bananabot.persisted_state import load_dict

    stored = load_dict(_VOICE_KEY)
    names = stored.get("enabled") if isinstance(stored, dict) else None
    return set(names) if isinstance(names, list) else set(DEFAULT_VOICE_FAMILIES)


def set_voice_family(name: str, enabled: bool) -> None:
    chosen = voice_families()
    set_voice_families(chosen | {name} if enabled else chosen - {name})


def set_voice_families(names: set[str]) -> None:
    from bananabot.persisted_state import save_dict

    save_dict(_VOICE_KEY, {"enabled": sorted(names)})
    log.info(f"Voice tool families set to {sorted(names)} by admin.")


def voice_tools(
    families: dict[str, list[Callable]], adapter: object | None = None
) -> list[Callable]:
    """Tools for the live voice model: its chosen families, where the admin
    hasn't disabled them globally and the backend supports them."""
    from bananabot.platform.capabilities import supported_tools

    chosen = voice_families()
    allowed = set(enabled_tools({name: tools for name, tools in families.items() if name in chosen}))
    ordered = [tool for name in families if name in chosen for tool in families[name] if tool in allowed]
    return supported_tools(ordered, adapter)
