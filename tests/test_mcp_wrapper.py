"""
Tests for mcp_client.wrap_mcp_tool's argument forwarding.

The reconstructed signature gives every optional parameter a None default, and
models routinely send an explicit null for "not given". A server that declares
the parameter as a plain `string` rejects that null (FastMCP does, for one), so
the wrapper must drop it rather than forward it.

No network, no MCP server: call_tool is replaced by a recorder.
"""
from __future__ import annotations

import os

# config.py exits the process on a missing variable, and it's imported
# transitively by nearly everything. Satisfy it before the first import.
os.environ.setdefault("DISCORD_TOKEN", "x")
os.environ.setdefault("ADMIN_USER_ID", "1")

from bananabot import mcp_client  # noqa: E402
from bananabot.mcp_client import wrap_mcp_tool  # noqa: E402


class FakeTool:
    name = "get_schedule"
    description = "A student's classes on one date."
    inputSchema = {
        "type": "object",
        "properties": {
            "student": {"type": "string"},
            "date": {"type": "string", "default": ""},
        },
        "required": ["student"],
    }


async def test_null_optional_arguments_are_left_out(monkeypatch):
    sent = {}

    async def record(tool_name, arguments):
        sent[tool_name] = arguments
        return "ok"

    monkeypatch.setattr(mcp_client.mcp_manager, "call_tool", record)
    tool = wrap_mcp_tool("get_schedule", FakeTool())

    await tool(student="yabab", date=None)
    assert sent["get_schedule"] == {"student": "yabab"}

    await tool(student="yabab", date="2026-10-12")
    assert sent["get_schedule"] == {"student": "yabab", "date": "2026-10-12"}


async def test_null_required_argument_is_still_sent(monkeypatch):
    """The server's error for a missing required value is the useful one."""
    sent = {}

    async def record(tool_name, arguments):
        sent[tool_name] = arguments
        return "ok"

    monkeypatch.setattr(mcp_client.mcp_manager, "call_tool", record)
    await wrap_mcp_tool("get_schedule", FakeTool())(student=None)
    assert sent["get_schedule"] == {"student": None}
