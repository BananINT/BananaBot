"""
The registry of optional platform capabilities, and the marks that keep a tool
from platforms it can't work on. Shared code never assumes a capability: it
asks `capabilities_of(adapter)` (or `isinstance(adapter, Editable)`) and picks
a fallback.
"""
from __future__ import annotations

from bananabot.interfaces.adapter import PlatformAdapter
from bananabot.interfaces.capabilities import Commands, Directory, Editable, History, Polls, Threads, Voice, VoiceChannels
from bananabot.interfaces.tools import set_tool_metadata, tool_metadata

CAPABILITIES: dict[str, type] = {
    "Editable": Editable,
    "History": History,
    "Threads": Threads,
    "Polls": Polls,
    "Directory": Directory,
    "Commands": Commands,
    "Voice": Voice,
    "VoiceChannels": VoiceChannels,
}


def capabilities_of(adapter: PlatformAdapter | object) -> frozenset[str]:
    """The names of the optional capabilities this adapter implements."""
    return frozenset(name for name, proto in CAPABILITIES.items() if isinstance(adapter, proto))


def requires(*capability_names: str):
    """Mark a tool as needing optional platform capabilities.

    Unknown names fail at import, so a typo can't silently turn into a tool
    that no platform ever offers.
    """
    unknown = [n for n in capability_names if n not in CAPABILITIES]
    if unknown:
        raise ValueError(f"unknown capability name(s): {', '.join(unknown)}")

    def mark(fn):
        return set_tool_metadata(fn, requires=frozenset(capability_names))

    return mark


def only_on(*platform_names: str):
    """Mark a tool as working on the named platforms only.

    For tools that still reach for one platform's own objects (a Discord
    guild, say) rather than going through the adapter: the capability gate
    alone would offer them to any platform that happens to implement
    `History`.
    """
    if not platform_names:
        raise ValueError("only_on needs at least one platform name")

    def mark(fn):
        return set_tool_metadata(fn, platforms=frozenset(platform_names))

    return mark


def sends_files(fn):
    """Mark a tool whose whole result is a file on the reply, so a platform
    that can't take files (`limits.max_upload_bytes` 0) is never offered it."""
    return set_tool_metadata(fn, sends_files=True)


def _supports(tool, have: frozenset, platform: str | None, takes_files: bool) -> bool:
    meta = tool_metadata(tool)
    if not takes_files and meta.sends_files:
        return False
    if meta.platforms and platform not in meta.platforms:
        return False
    return meta.requires <= have


def supported_by(tools, status) -> bool:
    """Whether a platform, described by a `running.PlatformStatus`, can use at
    least one of `tools` (the rule of `supported_tools`)."""
    return any(_supports(t, status.capabilities, status.name, status.limits.max_upload_bytes > 0) for t in tools)


def supported_tools(tools, adapter: PlatformAdapter | object | None):
    """`tools` minus those needing a capability or platform `adapter` lacks,
    order kept.

    A tool that requires nothing (every MCP tool, and most built-ins) is
    always kept. `adapter=None` means "don't filter" — callers that have no
    adapter (tests, schema dumps) get the full list as before.
    """
    if adapter is None:
        return list(tools)
    have = capabilities_of(adapter)
    name = getattr(adapter, "name", None)
    takes_files = getattr(getattr(adapter, "limits", None), "max_upload_bytes", 1) > 0
    return [t for t in tools if _supports(t, have, name, takes_files)]
