"""The capability gate has to be honest: a tool offered to every platform that
has a capability must not reach for one platform's own objects."""
from __future__ import annotations

import inspect
from types import SimpleNamespace

from bananabot.interfaces.tools import tool_metadata
from bananabot.platform.capabilities import CAPABILITIES, only_on, requires, supported_tools
from bananabot.tools import TOOL_FAMILIES
from bananabot.tools.voice_tools import VOICE_TOOLS

_FORBIDDEN = ("current_discord", "import discord", "discord.")


def _all_tools() -> list:
    seen: dict[int, object] = {}
    for tool in [*(t for tools in TOOL_FAMILIES.values() for t in tools), *VOICE_TOOLS]:
        seen[id(tool)] = tool
    return list(seen.values())


def test_gated_tools_without_a_platform_do_not_touch_discord() -> None:
    checked = 0
    for tool in _all_tools():
        if not tool_metadata(tool).requires or tool_metadata(tool).platforms:
            continue
        source = inspect.getsource(inspect.getmodule(tool))
        checked += 1
        for needle in _FORBIDDEN:
            assert needle not in source, f"{tool.__name__} is capability-gated but its module uses {needle!r}"
    assert checked >= 4  # polls and the voice tools at least


# Modules whose tools are offered everywhere although the module mentions
# Discord, each checked by hand: the Discord path is one branch, and the tool
# still works (or says plainly what it can't do) on another platform.
_DEGRADE_OFF_DISCORD = {
    # Network approvals fall back to a text prompt through the adapter.
    "bananabot.tools.sandbox_tools": "approvals fall back to text prompts",
    # remember(attachment_id=...) says attachments can't be saved there yet.
    "bananabot.tools.knowledge_tools": "attachments refused off Discord",
}


def test_every_tool_that_reaches_for_discord_is_marked_or_degrades() -> None:
    """Every tool, gated or not: its own code must not use Discord unless it
    is marked only_on, and its module only when listed above."""
    for tool in _all_tools():
        if tool_metadata(tool).platforms:
            continue
        own = inspect.getsource(tool)
        for needle in _FORBIDDEN:
            assert needle not in own, f"{tool.__name__} uses {needle!r}: mark it only_on(\"discord\")"
        module = inspect.getmodule(tool)
        source = inspect.getsource(module)
        if any(needle in source for needle in _FORBIDDEN):
            assert module.__name__ in _DEGRADE_OFF_DISCORD, (
                f"{tool.__name__}: {module.__name__} uses Discord; mark the tool only_on(\"discord\") "
                "or make it work without Discord and list the module in _DEGRADE_OFF_DISCORD"
            )


def test_degrade_list_is_not_stale() -> None:
    import importlib

    for name in _DEGRADE_OFF_DISCORD:
        source = inspect.getsource(importlib.import_module(name))
        assert any(needle in source for needle in _FORBIDDEN), f"{name} no longer uses Discord; drop it from the list"


def test_history_and_directory_tools_are_discord_only() -> None:
    for tool in _all_tools():
        if tool_metadata(tool).requires & {"History", "Directory"}:
            assert tool_metadata(tool).platforms == frozenset({"discord"}), tool.__name__


def _adapter(name: str):
    ns = SimpleNamespace(name=name)
    # Every capability, via a class implementing each protocol's methods.
    methods: dict = {}
    for proto in CAPABILITIES.values():
        for attr in dir(proto):
            if not attr.startswith("_") and callable(getattr(proto, attr)):
                methods[attr] = lambda self, *a, **k: None
    return type("All", (), {"name": name, **methods})()


def test_only_on_filters_by_adapter_name() -> None:
    @only_on("discord")
    async def d() -> str: ...

    @requires("Polls")
    async def p() -> str: ...

    async def free() -> str: ...

    assert tool_metadata(d).platforms == frozenset({"discord"})
    tools = [d, p, free]
    assert supported_tools(tools, _adapter("discord")) == tools
    assert supported_tools(tools, _adapter("telegram")) == [p, free]
    assert supported_tools(tools, None) == tools
