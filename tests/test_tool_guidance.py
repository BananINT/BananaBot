"""
Tests for lean tool guidance in ask.py.
"""
from __future__ import annotations

import os
os.environ.setdefault("DISCORD_TOKEN", "x")
os.environ.setdefault("ADMIN_USER_ID", "1")

from bananabot.cogs.ask import TOOL_GUIDANCE, build_tool_guidance, with_tool_guidance
from bananabot.tools import ALL_TOOLS
from bananabot.tools.music_tools import list_music_tracks, play_music
from bananabot.tools.reminder_tools import set_reminder
from bananabot.tools.web_tools import fetch_webpage, web_search


def test_empty_tools_returns_prompt_unmodified():
    prompt = "System instructions"
    assert with_tool_guidance(prompt, []) == prompt


def test_empty_families_returns_empty_guidance():
    assert build_tool_guidance(set()) == ""
    assert build_tool_guidance([]) == ""


def test_tools_injects_resilience_guidance():
    prompt = "Base system prompt"
    tools = [web_search, fetch_webpage]
    result = with_tool_guidance(prompt, tools)

    assert "<TOOLS>" in result
    assert "</TOOLS>" in result
    assert "If a tool fails, times out, or returns an error, do not repeat the identical call." in result
    assert "Formulate your final response only after all required tool calls have completed" in result
    assert "always finish with a reply to the last <M>" in result
    assert "Banter, jokes and casual chat get a direct reply with no tool calls" in result
    assert "fetch that attachment by its id" in result


def test_mcp_tools_receive_tool_guidance():
    def fake_mcp_tool():
        pass
    fake_mcp_tool.__name__ = "custom_mcp_query"

    prompt = "System instructions"
    result = with_tool_guidance(prompt, [fake_mcp_tool])

    assert "<TOOLS>" in result
    assert "</TOOLS>" in result
    assert "If a tool fails, times out, or returns an error, do not repeat the identical call." in result


def test_tools_guidance_contains_no_individual_tool_descriptions_or_harness_tags():
    prompt = "Base"
    tools = [set_reminder, list_music_tracks, play_music, web_search, fetch_webpage]
    result = with_tool_guidance(prompt, tools)

    # Tool execution guidance is present
    assert TOOL_GUIDANCE in result

    # Absent individual tool descriptions and context formatting
    forbidden_terms = [
        "knowledge base",
        "recall",
        "set_reminder",
        "generate_image",
        "attach_image",
        "list_music_tracks",
        "play_music",
        "sandbox",
        "sandbox_run_bash",
        "sandbox_write_file",
        "fetch_webpage",
        'category="it"',
        'category="news"',
        "search_messages",
        "find_member",
        "find_channel",
        "find_role",
        "get_timestamp",
        "recall_attachment",
        "<FILE",
        "<IMAGE",
    ]
    for term in forbidden_terms:
        assert term not in result, f"Forbidden term '{term}' leaked into tool guidance"


def test_all_tools_still_retains_lean_guidance():
    prompt = "Base"
    result = with_tool_guidance(prompt, ALL_TOOLS)

    assert "<TOOLS>" in result
    assert TOOL_GUIDANCE in result

    forbidden_terms = [
        "knowledge base",
        "set_reminder",
        "generate_image",
        "attach_image",
        "list_music_tracks",
        "play_music",
        "sandbox_run_bash",
        "fetch_webpage",
        "recall_attachment",
    ]
    for term in forbidden_terms:
        assert term not in result
