"""
tools/__init__.py — Central registry for modular tools.
"""
from __future__ import annotations
from typing import Callable

from .math_tools import TOOLS as MATH_TOOLS
from .time_tools import get_current_time
from .web_tools import web_search, fetch_webpage

# Aggregate all tools from various modules here
ALL_TOOLS: list[Callable] = [
    *MATH_TOOLS,
    get_current_time,
    web_search,
    fetch_webpage,
]

def get_all_tools() -> list[Callable]:
    """Return a list of all registered tool functions."""
    return ALL_TOOLS
