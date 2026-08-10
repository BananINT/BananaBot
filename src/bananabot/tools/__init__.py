"""
tools/__init__.py — Central registry for modular tools.
"""
from __future__ import annotations
from typing import Callable

from .math_tools import TOOLS as MATH_TOOLS
from .time_tools import get_current_time
from .web_tools import web_search, fetch_webpage
from .funny_tools import FUNNY_TOOLS
from .knowledge_tools import remember_fact, recall_facts
from bananabot.mcp_client import get_mcp_tools

# Aggregate all tools from various modules here
ALL_TOOLS: list[Callable] = [
    *MATH_TOOLS,
    get_current_time,
    web_search,
    fetch_webpage,
    remember_fact,
    recall_facts,
]

def get_all_tools(include_funny: bool = False, include_mcp: bool = True) -> list[Callable]:
    """Return every registered tool function.

    MCP tools are governed by the admin's runtime toggles and the ENABLE_MCP
    master switch, both applied inside `get_mcp_tools()` — `include_mcp` here
    is only for callers that want the built-ins alone regardless.
    """
    base = ALL_TOOLS + (get_mcp_tools() if include_mcp else [])
    if include_funny:
        return base + FUNNY_TOOLS
    return base
