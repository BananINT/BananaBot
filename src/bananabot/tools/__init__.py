"""
tools/__init__.py — Central registry for modular tools.
"""
from __future__ import annotations
from typing import Callable, Iterable

from .math_tools import TOOLS as MATH_TOOLS
from .time_tools import get_current_time, get_timestamp
from .reminder_tools import cancel_reminder, list_reminders, set_reminder
from .web_tools import web_search, fetch_webpage
from .funny_tools import FUNNY_TOOLS
from .image_tools import attach_image, generate_image
from .meme_tools import create_meme, fetch_meme
from .gif_tools import caption_gif
from .chart_tools import render_chart
from .speech_tools import speak
from .music_tools import generate_music, list_music_tracks, play_music
from .audio_tools import AUDIO_TOOLS
from .voice_tools import VOICE_TOOLS
from .knowledge_tools import (
    create_knowledge_collection,
    edit,
    forget,
    list_knowledge_collections,
    recall,
    remember,
)
from .video_tools import watch_video
from .history_tools import ocr_image, recall_attachment, recall_history as recall_history, reload_image as reload_image
from .search_tools import (
    catch_up,
    find_channel,
    find_member,
    find_role,
    read_message,
    search_discord,
    search_messages as search_messages,
)
from .sandbox_tools import (
    SANDBOX_TOOLS,
    sandbox_attach_file as sandbox_attach_file,
    sandbox_load_discord_file as sandbox_load_discord_file,
)
from .poll_tools import create_poll
from .families import enabled_tools
from bananabot.platform.capabilities import supported_tools
from bananabot.mcp_client import get_mcp_tools

# Every built-in tool, grouped into the families /admin panel toggles by
# name (families.py). Order matters more than it looks within and
# across groups: it's the order the schemas reach the model, and a model
# that isn't reasoning about the choice tends to take the first one that
# plausibly fits. Knowledge goes first because it's the family that gets
# skipped — "what do you know about X" is answerable by web_search too, just
# wrongly.
TOOL_FAMILIES: dict[str, list[Callable]] = {
    # ── Knowledge & Memory ──
    "knowledge_recall": [
        list_knowledge_collections,
        recall,
    ],
    "knowledge_manage": [
        remember,
        edit,
        forget,
        create_knowledge_collection,
    ],

    # ── Calculations & Time ──
    "math": list(MATH_TOOLS),
    "time": [get_current_time, get_timestamp],
    "reminders": [set_reminder, list_reminders, cancel_reminder],

    # ── Web & Network ──
    "web_search": [web_search],
    "web_fetch": [fetch_webpage],
    "video": [watch_video],

    # ── Visual & Media ──
    "image_generation": [generate_image],
    "media": [attach_image],
    "memes": [fetch_meme, create_meme, caption_gif],
    "charts": [render_chart],
    "music": [list_music_tracks, play_music],
    "music_generation": [generate_music],
    "speech": [speak],
    "audio": list(AUDIO_TOOLS),
    "voice_channel": list(VOICE_TOOLS),

    # ── Discord Navigation & History ──
    "polls": [create_poll],
    # recall_history isn't offered: search_discord with no query reads the
    # channel further back (with `before` to page), and a reply's parent is
    # put in the prompt directly (context.build_conversation), which was most
    # of what it got called for.
    "history": [recall_attachment],
    "ocr": [ocr_image],
    "search": [search_discord, read_message, catch_up, find_channel, find_member, find_role],

    # ── Execution Sandbox ──
    "sandbox": list(SANDBOX_TOOLS),

    # ── Chaos & Humor ──
    "chaos": list(FUNNY_TOOLS),
}

# Flattened, ignoring the admin's toggle — for callers that always want
# everything (schema dumps, tests) rather than one request's active set.
ALL_TOOLS: list[Callable] = [tool for tools in TOOL_FAMILIES.values() for tool in tools]

def get_all_tools(
    include_mcp: bool = True,
    mcp_servers: Iterable[str] | None = None,
    adapter: object | None = None,
) -> list[Callable]:
    """Return every tool function active for a request.

    Built-ins come from whichever families the admin hasn't disabled
    (`/admin panel`, families.py) — there's no per-request override for
    those, unlike MCP servers, since these ship with the bot rather than
    being plugged in.

    `mcp_servers` is one request's resolved MCP selection
    (`mcp_client.resolve_mcp_selection`); None means the admin's defaults,
    which is what the paths with no parameters to carry a choice (@mention,
    DM, reactions) always get. `include_mcp` is for callers that want the
    built-ins alone regardless.

    `adapter` is the platform the request runs on: tools that need a
    capability it lacks (polls, member lookup, voice channels...) are dropped
    here, before the schemas and the tool guidance are built, so the model is
    never offered something that can only fail. None means no filtering. MCP
    tools declare no requirements and are always kept.
    """
    tools = supported_tools(enabled_tools(TOOL_FAMILIES), adapter)

    return tools + (get_mcp_tools(mcp_servers) if include_mcp else [])


def for_request(tools: list[Callable] | None, channel_id: int | None) -> list[Callable] | None:
    """`tools` with each per-request tool swapped for this request's copy.

    A tool whose description should change between requests (create_meme's
    rotating template shortlist) carries `__per_request__`, a factory taking
    the channel id. Schemas are memoised per callable, so the variation has to
    be a fresh callable rather than an edited docstring — and a copy that
    was already made for a request (/automeme's) carries no factory and stays.
    """
    if not tools:
        return tools
    return [
        factory(channel_id) if (factory := getattr(tool, "__per_request__", None)) else tool
        for tool in tools
    ]
