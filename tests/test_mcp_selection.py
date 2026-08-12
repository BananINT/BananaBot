"""
Tests for mcp_client's per-request server selection.

The rule this file exists to pin down: a /ask caller chooses which MCP servers
their own request uses, *except* for servers marked `adminOnly`, which follow
the admin's toggle for everyone. Getting that backwards either takes a switch
away from users or hands them one that was meant to stay with the admin, and
neither shows up as an error anywhere — the request just runs with the wrong
tools attached.

No network, no MCP server, no Discord: the manager's config/tool maps are
populated by hand.
"""
from __future__ import annotations

import os

import pytest

# config.py exits the process on a missing variable, and it's imported
# transitively by nearly everything. Satisfy it before the first import.
for _key in (
    "DISCORD_TOKEN",
    "SYSTEM_PROMPT",
    "TLDR_PROMPT",
    "TRANSLATE_PROMPT",
    "BANANA_REACTION_PROMPT",
    "SUMMARY_REACTION_PROMPT",
):
    os.environ.setdefault(_key, "x")
os.environ.setdefault("ADMIN_USER_ID", "1")

from bananabot import mcp_client  # noqa: E402
from bananabot.mcp_client import (  # noqa: E402
    McpSelectionError,
    McpServerConfig,
    get_mcp_tools,
    list_mcp_servers,
    resolve_mcp_selection,
    selectable_mcp_servers,
)


class FakeTool:
    """The parts of an MCP tool object that wrap_mcp_tool touches."""

    def __init__(self, name: str) -> None:
        self.name = name
        self.description = f"does {name}"
        self.inputSchema = {}


@pytest.fixture
def servers(monkeypatch):
    """Three servers: two free, one admin-only. `paid` is disabled by default."""
    configs = {
        "fetch": McpServerConfig(command="uvx", args=["mcp-server-fetch"]),
        "notes": McpServerConfig(command="notes"),
        "paid": McpServerConfig(command="paid", admin_only=True),
    }
    monkeypatch.setattr(mcp_client.mcp_manager, "configs", configs)
    monkeypatch.setattr(
        mcp_client.mcp_manager,
        "tool_map",
        {name: (name, FakeTool(name)) for name in configs},
    )
    monkeypatch.setattr(mcp_client, "_disabled_servers", set())
    return configs


def disable(monkeypatch, *names: str) -> None:
    monkeypatch.setattr(mcp_client, "_disabled_servers", set(names))


# ── Defaults ──────────────────────────────────────────────────────────────────

def test_no_selection_means_the_admins_defaults(servers):
    """None, not a set — the mention path relies on this to mean 'defaults'."""
    assert resolve_mcp_selection(None, is_admin=False) is None
    assert resolve_mcp_selection("   ", is_admin=False) is None


def test_default_tools_follow_the_admin_toggle(servers, monkeypatch):
    disable(monkeypatch, "notes")
    names = {tool.__name__ for tool in get_mcp_tools()}
    assert names == {"fetch", "paid"}


# ── A user's own request ──────────────────────────────────────────────────────

def test_user_can_name_a_subset(servers):
    # `paid` rides along regardless: it's admin-only and the admin has it on.
    assert resolve_mcp_selection("fetch", is_admin=False) == {"fetch", "paid"}


def test_user_can_turn_on_a_server_the_admin_left_off(servers, monkeypatch):
    """The admin's toggle is the default, not a ceiling — for free servers."""
    disable(monkeypatch, "notes", "paid")
    assert resolve_mcp_selection("notes", is_admin=False) == {"notes"}


def test_names_are_case_insensitive_and_whitespace_tolerant(servers, monkeypatch):
    disable(monkeypatch, "paid")
    assert resolve_mcp_selection(" FETCH ,notes ", is_admin=False) == {"fetch", "notes"}


def test_all_and_none_cover_only_what_the_caller_may_set(servers):
    assert resolve_mcp_selection("all", is_admin=False) == {"fetch", "notes", "paid"}
    assert resolve_mcp_selection("none", is_admin=False) == {"paid"}


def test_unknown_server_is_rejected(servers):
    with pytest.raises(McpSelectionError, match="Unknown"):
        resolve_mcp_selection("fetsh", is_admin=False)


# ── Admin-only servers ────────────────────────────────────────────────────────

def test_user_cannot_add_an_admin_only_server(servers, monkeypatch):
    disable(monkeypatch, "paid")
    with pytest.raises(McpSelectionError, match="admin-only"):
        resolve_mcp_selection("paid", is_admin=False)


def test_user_cannot_drop_an_admin_only_server(servers):
    """Leaving it out of a selection is not a way to switch it off."""
    assert "paid" in resolve_mcp_selection("fetch", is_admin=False)
    assert "paid" in resolve_mcp_selection("none", is_admin=False)


def test_admin_only_server_the_admin_disabled_stays_off_for_users(servers, monkeypatch):
    disable(monkeypatch, "paid")
    assert resolve_mcp_selection("all", is_admin=False) == {"fetch", "notes"}


def test_admin_may_set_admin_only_servers_for_their_own_request(servers):
    assert resolve_mcp_selection("paid", is_admin=True) == {"paid"}
    assert resolve_mcp_selection("none", is_admin=True) == set()


def test_admin_only_servers_are_hidden_from_the_users_autocomplete(servers):
    assert selectable_mcp_servers(is_admin=False) == ["fetch", "notes"]
    assert selectable_mcp_servers(is_admin=True) == ["fetch", "notes", "paid"]


# ── Wiring the selection through to the tools ────────────────────────────────

def test_tools_come_from_the_resolved_selection(servers, monkeypatch):
    disable(monkeypatch, "notes")
    selection = resolve_mcp_selection("notes", is_admin=False)
    assert {tool.__name__ for tool in get_mcp_tools(selection)} == {"notes", "paid"}


def test_empty_selection_yields_no_tools(servers):
    assert get_mcp_tools(set()) == []


def test_listing_reports_state_and_lock(servers, monkeypatch):
    disable(monkeypatch, "paid")
    by_name = {s.name: s for s in list_mcp_servers()}
    assert by_name["fetch"].enabled and not by_name["fetch"].admin_only
    assert by_name["paid"].admin_only and not by_name["paid"].enabled
    assert by_name["fetch"].tool_count == 1
