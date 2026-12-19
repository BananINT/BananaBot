"""The capability gate has to be honest: a tool offered to every platform that
has a capability must not reach for one platform's own objects."""
from __future__ import annotations

import inspect
from types import SimpleNamespace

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
        if not getattr(tool, "__requires__", None) or hasattr(tool, "__platforms__"):
            continue
        source = inspect.getsource(inspect.getmodule(tool))
        checked += 1
        for needle in _FORBIDDEN:
            assert needle not in source, f"{tool.__name__} is capability-gated but its module uses {needle!r}"
    assert checked >= 4  # polls and the voice tools at least


def test_history_and_directory_tools_are_discord_only() -> None:
    for tool in _all_tools():
        if getattr(tool, "__requires__", frozenset()) & {"History", "Directory"}:
            assert tool.__platforms__ == frozenset({"discord"}), tool.__name__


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

    assert d.__platforms__ == frozenset({"discord"})
    tools = [d, p, free]
    assert supported_tools(tools, _adapter("discord")) == tools
    assert supported_tools(tools, _adapter("telegram")) == [p, free]
    assert supported_tools(tools, None) == tools
