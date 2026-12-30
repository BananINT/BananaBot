"""
capabilities.py — optional features, as small Protocols.

A platform implements whichever of these it genuinely supports, on the same
adapter object. The core never assumes one: it asks `capabilities_of(adapter)`
(or `isinstance(adapter, Editable)`) and picks a fallback — buffer and send
once instead of live-editing, post a trace as a file instead of a thread, ask
for approval in text instead of buttons. Signatures are the minimum the core
needs, not a mirror of any one platform's API.
"""
from __future__ import annotations

from typing import TYPE_CHECKING

from bananabot.interfaces.adapter import PlatformAdapter
from bananabot.interfaces.capabilities import Commands, Directory, Editable, History, Polls, Threads, Voice, VoiceChannels

if TYPE_CHECKING:
    pass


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

    Sets `fn.__requires__` on the original function and returns it unwrapped:
    tool schemas are derived from the function's own signature and docstring
    (`engines.payloads.describe_tool`), so a wrapper would risk changing what
    the model sees. Unknown names fail at import, so a typo can't silently
    turn into a tool that no platform ever offers.
    """
    unknown = [n for n in capability_names if n not in CAPABILITIES]
    if unknown:
        raise ValueError(f"unknown capability name(s): {', '.join(unknown)}")

    def mark(fn):
        fn.__requires__ = frozenset(capability_names)
        return fn

    return mark


def only_on(*platform_names: str):
    """Mark a tool as working on the named platforms only.

    For tools that still reach for one platform's own objects (a Discord
    guild, say) rather than going through the adapter: the capability gate
    alone would offer them to any platform that happens to implement
    `History`. Sets `fn.__platforms__` and returns `fn` unwrapped, like
    `requires`.
    """
    if not platform_names:
        raise ValueError("only_on needs at least one platform name")

    def mark(fn):
        fn.__platforms__ = frozenset(platform_names)
        return fn

    return mark


def sends_files(fn):
    """Mark a tool whose whole result is a file on the reply, so a platform
    that can't take files (`limits.max_upload_bytes` 0) is never offered it."""
    fn.__sends_files__ = True
    return fn


def _supports(tool, have: frozenset, platform: str | None, takes_files: bool) -> bool:
    if not takes_files and getattr(tool, "__sends_files__", False):
        return False
    platforms = getattr(tool, "__platforms__", None)
    if platforms and platform not in platforms:
        return False
    return getattr(tool, "__requires__", frozenset()) <= have


def supported_by(tools, status) -> bool:
    """Whether a platform, described by a `running.PlatformStatus`, can use at
    least one of `tools` (the rule of `supported_tools`)."""
    return any(_supports(t, status.capabilities, status.name, status.limits.max_upload_bytes > 0) for t in tools)


def supported_tools(tools, adapter: PlatformAdapter | object | None):
    """`tools` minus those needing a capability or platform `adapter` lacks,
    order kept.

    A tool without `__requires__` (every MCP tool, and most built-ins) is
    always kept. `adapter=None` means "don't filter" — callers that have no
    adapter (tests, schema dumps) get the full list as before.
    """
    if adapter is None:
        return list(tools)
    have = capabilities_of(adapter)
    name = getattr(adapter, "name", None)
    takes_files = getattr(getattr(adapter, "limits", None), "max_upload_bytes", 1) > 0
    return [t for t in tools if _supports(t, have, name, takes_files)]
