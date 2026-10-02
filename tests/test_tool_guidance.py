"""
Tests for dynamic tool guidance filtering in ask.py.
"""
from __future__ import annotations

import os
os.environ.setdefault("DISCORD_TOKEN", "x")
os.environ.setdefault("ADMIN_USER_ID", "1")

from bananabot.cogs.ask import build_tool_guidance, with_tool_guidance
from bananabot.tools import ALL_TOOLS, TOOL_FAMILIES
from bananabot.tools.music_tools import list_music_tracks, play_music
from bananabot.tools.reminder_tools import set_reminder
from bananabot.tools.web_tools import fetch_webpage, web_search


def test_empty_tools_returns_prompt_unmodified():
    prompt = "System instructions"
    assert with_tool_guidance(prompt, []) == prompt


def test_only_mcp_tools_returns_prompt_unmodified():
    """When only external MCP tools are present and no built-in tool families are present,
    tools explanations should be empty."""
    def fake_mcp_tool():
        pass
    fake_mcp_tool.__name__ = "custom_mcp_query"

    prompt = "System instructions"
    assert with_tool_guidance(prompt, [fake_mcp_tool]) == prompt


def test_build_tool_guidance_empty_families():
    assert build_tool_guidance(set()) == ""


def test_single_family_web_contains_only_web_instructions():
    prompt = "Base system prompt"
    tools = [web_search, fetch_webpage]
    result = with_tool_guidance(prompt, tools)

    assert "<TOOLS>" in result
    assert "</TOOLS>" in result
    # General rules are included
    assert "Call a tool immediately instead of offering to." in result
    assert "Synthesize tool results thoroughly" in result
    # Web instructions are included
    assert "Searching the web, use category=" in result
    assert "fetch_webpage" in result

    # Absent families MUST NOT be present
    assert "set_reminder" not in result
    assert "generate_image" not in result
    assert "list_music_tracks" not in result
    assert "play_music" not in result
    assert "sandbox" not in result
    assert "sandbox_run_bash" not in result
    assert "knowledge base" not in result
    assert "recall_attachment" not in result


def test_reminders_and_music_instructions():
    prompt = "Base"
    tools = [set_reminder, list_music_tracks, play_music]
    result = with_tool_guidance(prompt, tools)

    assert "set_reminder" in result
    assert "play_music" in result
    assert "generate_image" not in result
    assert "sandbox" not in result
    assert "fetch_webpage" not in result


def test_disabled_sandbox_removes_sandbox_instructions():
    prompt = "Base"
    # All tools excluding sandbox
    tools = [t for name, fam in TOOL_FAMILIES.items() if name != "sandbox" for t in fam]
    result = with_tool_guidance(prompt, tools)

    assert "sandbox" not in result
    assert "sandbox_run_bash" not in result
    assert "sandbox_write_file" not in result
    assert "generate_image" in result
    assert "set_reminder" in result
    assert "fetch_webpage" in result


def test_all_families_enabled_includes_all_instructions():
    prompt = "Base"
    result = with_tool_guidance(prompt, ALL_TOOLS)

    assert "knowledge base" in result
    assert "set_reminder" in result
    assert "generate_image" in result
    assert "attach_image" in result
    assert "list_music_tracks" in result
    assert "play_music" in result
    assert "recall_attachment" in result
    assert "search_messages" in result
    assert "get_timestamp" in result
    assert "fetch_webpage" in result
    assert "sandbox_run_bash" in result
