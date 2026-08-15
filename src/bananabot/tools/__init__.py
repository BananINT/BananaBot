"""
tools/__init__.py — Central registry for modular tools.
"""
from __future__ import annotations
from typing import Callable, Iterable

from .math_tools import TOOLS as MATH_TOOLS
from .time_tools import get_current_time
from .reminder_tools import set_reminder
from .web_tools import web_search, fetch_webpage
from .funny_tools import FUNNY_TOOLS
from .image_tools import generate_image
from .music_tools import list_music_tracks, play_music
from .knowledge_tools import edit, forget, list_knowledge_dbs, recall, remember
from .families import enabled_tools
from bananabot.mcp_client import get_mcp_tools

# Every built-in tool, grouped into the families /admin tools enable/disable
# toggles by name (families.py). Order matters more than it looks within and
# across groups: it's the order the schemas reach the model, and a model
# that isn't reasoning about the choice tends to take the first one that
# plausibly fits. Knowledge goes first because it's the family that gets
# skipped — "what do you know about X" is answerable by web_search too, just
# wrongly.
TOOL_FAMILIES: dict[str, list[Callable]] = {
    "knowledge": [
        # Which databases exist comes before searching or storing in one,
        # since both of those now take a collection name to guess at.
        list_knowledge_dbs,
        recall,
        remember,
        # After the two they depend on: correcting or forgetting an entry is
        # always a follow-up to a recall that turned something wrong up,
        # never the first move.
        edit,
        forget,
    ],
    "math": list(MATH_TOOLS),
    "time": [get_current_time],
    "reminders": [set_reminder],
    "web": [web_search, fetch_webpage],
    "image": [generate_image],
    # A title has to come from the library before it can be played, so list
    # goes right before play — the pairing recall/remember use too.
    "music": [list_music_tracks, play_music],
    # The funny tools are a family like any other now, not a mode. They used
    # to be gated behind /ask chaos_tools, which also switched the bot's
    # personality — the personality was the reason nobody turned it on, and
    # the tools are harmless on their own.
    "chaos": list(FUNNY_TOOLS),
}

# Flattened, ignoring the admin's toggle — for callers that always want
# everything (schema dumps, tests) rather than one request's active set.
ALL_TOOLS: list[Callable] = [tool for tools in TOOL_FAMILIES.values() for tool in tools]

def get_all_tools(
    include_mcp: bool = True,
    mcp_servers: Iterable[str] | None = None,
) -> list[Callable]:
    """Return every tool function active for a request.

    Built-ins come from whichever families the admin hasn't disabled
    (`/admin tools`, families.py) — there's no per-request override for
    those, unlike MCP servers, since these ship with the bot rather than
    being plugged in.

    `mcp_servers` is one request's resolved MCP selection
    (`mcp_client.resolve_mcp_selection`); None means the admin's defaults,
    which is what the paths with no parameters to carry a choice (@mention,
    DM, reactions) always get. `include_mcp` is for callers that want the
    built-ins alone regardless.
    """
    return enabled_tools(TOOL_FAMILIES) + (get_mcp_tools(mcp_servers) if include_mcp else [])
