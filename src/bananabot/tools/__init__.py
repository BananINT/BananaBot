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
from .knowledge_tools import edit, forget, recall, remember
from bananabot.mcp_client import get_mcp_tools

# Aggregate all tools from various modules here.
#
# Order matters more than it looks: it's the order the schemas reach the
# model, and a model that isn't reasoning about the choice tends to take the
# first one that plausibly fits. Knowledge tools go first because they're the
# ones that get skipped — "what do you know about X" is answerable by
# web_search too, just wrongly.
ALL_TOOLS: list[Callable] = [
    recall,
    remember,
    # After the two they depend on: correcting or forgetting an entry is
    # always a follow-up to a recall that turned something wrong up, never
    # the first move.
    edit,
    forget,
    *MATH_TOOLS,
    get_current_time,
    # Straight after the clock, because that is the pair: a reminder for a
    # named time is get_current_time followed by set_reminder, and a model
    # that has just read the two descriptions together is far likelier to do
    # the subtraction than to guess at it.
    set_reminder,
    web_search,
    fetch_webpage,
    generate_image,
    # Paired the same way recall/remember are: a title has to come from the
    # library before it can be played, so list goes right before play.
    list_music_tracks,
    play_music,
    # The funny tools are part of the standing set, not a mode. They used to
    # be gated behind /ask chaos_tools, which also switched the bot's
    # personality — the personality was the reason nobody turned it on, and
    # the tools are harmless on their own.
    *FUNNY_TOOLS,
]

def get_all_tools(
    include_mcp: bool = True,
    mcp_servers: Iterable[str] | None = None,
) -> list[Callable]:
    """Return every registered tool function.

    `mcp_servers` is one request's resolved MCP selection
    (`mcp_client.resolve_mcp_selection`); None means the admin's defaults,
    which is what the paths with no parameters to carry a choice (@mention,
    DM, reactions) always get. `include_mcp` is for callers that want the
    built-ins alone regardless.

    There is no `include_funny` any more: the funny tools are in ALL_TOOLS
    like everything else.
    """
    return ALL_TOOLS + (get_mcp_tools(mcp_servers) if include_mcp else [])
