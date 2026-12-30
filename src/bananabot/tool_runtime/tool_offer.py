"""
Which tools a request starts with, and turning on the rest.

Every tool offered is something a model has to read past before choosing one,
and small models choose worse the longer the list. With the short tool list
switched on, a request starts with the everyday tools and `load_tools`, whose
description lists the others by group. Nothing is out of reach: a model that
calls a tool it wasn't shown gets it, too.
"""
from __future__ import annotations

from typing import Callable, Iterable

from bananabot.interfaces.tools import tool_metadata
from bananabot.settings.flags import is_short_tool_list_enabled

# The families most requests are served by.
CORE_FAMILIES = frozenset({
    "knowledge_recall", "knowledge_manage", "math", "time", "web_search", "web_fetch",
    "messaging", "history", "search", "sandbox", "planning", "skills",
})


def _name(tool: Callable) -> str:
    return getattr(tool, "__name__", "tool")


def _group_of(tool: Callable) -> str:
    """The family of a built-in tool, the server of an MCP one."""
    from bananabot.tools import TOOL_FAMILIES

    if server := tool_metadata(tool).mcp_server:
        return server
    name = _name(tool)
    return next((family for family, tools in TOOL_FAMILIES.items() if name in map(_name, tools)), "")


def _purpose(group: str, tools: list[Callable]) -> str:
    from bananabot.tools.families import FAMILY_TEXT

    if group in FAMILY_TEXT:
        return FAMILY_TEXT[group].does
    names = ", ".join(_name(t) for t in tools[:6])
    return names + (", …" if len(tools) > 6 else "")


class ToolOffer:
    """The tools of one request: `initial` is what the model is shown first,
    `tools` everything it may call, by name."""

    def __init__(self, tools: Iterable[Callable] | None) -> None:
        available = list(tools or [])
        self.initial = available
        self.tools: dict[str, Callable] = {_name(t): t for t in available}
        self._groups: dict[str, list[Callable]] = {}
        self._loaded: list[Callable] = []
        if not is_short_tool_list_enabled():
            return
        core = []
        for tool in available:
            group = _group_of(tool)
            if not group or group in CORE_FAMILIES:
                core.append(tool)
            else:
                self._groups.setdefault(group, []).append(tool)
        if self._groups:
            loader = self._make_loader()
            self.initial = [*core, loader]
            self.tools[loader.__name__] = loader

    def _make_loader(self) -> Callable:
        listing = "\n".join(f"- {group}: {_purpose(group, tools)}" for group, tools in self._groups.items())

        async def load_tools(groups: list[str]) -> str:
            chosen = [t for g in groups for t in self._groups.get(str(g).strip(), ())]
            if not chosen:  # a tool's own name, rather than its group's
                wanted = {str(g).strip() for g in groups}
                chosen = [t for tools in self._groups.values() for t in tools if _name(t) in wanted]
            if not chosen:
                return f"Error: no such group. The groups are: {', '.join(self._groups)}."
            self._loaded.extend(chosen)
            return f"Ready to call now: {', '.join(_name(t) for t in chosen)}."

        load_tools.__doc__ = (
            "Turn on more tools. You have the ones below as well, but must load a group "
            "before calling its tools. Do that whenever a request needs one; never say you "
            f"can't do something listed here.\n{listing}\n\n"
            "Args:\n    groups: Names of the groups to load, from the list above."
        )
        return load_tools

    def take_loaded(self) -> list[Callable]:
        """The tools `load_tools` turned on since the last call."""
        loaded, self._loaded = self._loaded, []
        return loaded


def initial_tools(tools: Iterable[Callable] | None) -> list[Callable]:
    """What a request starts with, for estimating its size."""
    return ToolOffer(tools).initial
