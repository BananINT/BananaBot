"""Which MCP servers' tools a request gets."""
from __future__ import annotations

from typing import Callable, Dict, Iterable, List, Optional, Set

from bananabot.interfaces.tools import McpSelectionError, McpServerInfo
from bananabot.log import get_logger
from bananabot.mcp_servers import mcp_client
from bananabot.mcp_servers.mcp_tools import wrap_mcp_tool
from bananabot.settings.persisted_state import load_disabled_set, save_disabled_set

log = get_logger(__name__)


# ── Runtime enable/disable ────────────────────────────────────────────────────
#
# Two levels, deliberately different in kind:
#
#   • The admin's persisted toggle (below) sets which servers are live by
#     default — for @mentions and DMs, which take no parameters, that is the
#     whole story.
#   • A /ask caller can name a different set for their one request
#     (`resolve_mcp_selection`). Nothing is persisted: the next request starts
#     from the admin's defaults again.
#
# A server marked `adminOnly` in MCP configuration is exempt from the second
# level: whatever the admin set is what every non-admin request gets, and a
# selection they send neither adds nor removes it. That's the point of the
# flag — a server that costs money or writes to something shouldn't be
# switchable by whoever happens to be typing.
#
# The admin state is a *disabled* set rather than an enabled one so a newly
# added server is live by default — the alternative silently ignores a server
# the admin just configured until they remember to switch it on.

_MCP_STATE_KEY = "disabled_mcp_servers"

_disabled_servers: set[str] = load_disabled_set(_MCP_STATE_KEY)


def list_mcp_servers() -> list[McpServerInfo]:
    """Every configured server, with its default state and who may change it."""
    counts: Dict[str, int] = {}
    for _, (server_name, _tool) in mcp_client.mcp_manager.tool_map.items():
        counts[server_name] = counts.get(server_name, 0) + 1
    return [
        McpServerInfo(
            name=name,
            enabled=name not in _disabled_servers,
            admin_only=config.admin_only,
            tool_count=counts.get(name, 0),
        )
        for name, config in sorted(mcp_client.mcp_manager.configs.items())
    ]


def is_mcp_server_enabled(name: str) -> bool:
    return name not in _disabled_servers


def set_mcp_server_enabled(name: str, enabled: bool) -> None:
    """Turn one server's tools on or off by default, for every future request.

    The connection is left up either way — reconnecting a stdio server costs
    a process spawn, and the admin toggling a server off for a noisy tool
    usually wants it back shortly.
    """
    if enabled:
        _disabled_servers.discard(name)
    else:
        _disabled_servers.add(name)
    save_disabled_set(_MCP_STATE_KEY, _disabled_servers)
    log.info(f"MCP server '{name}' {'enabled' if enabled else 'disabled'} by admin.")


def default_mcp_servers() -> Set[str]:
    """The servers the admin has left on — what a request gets by default."""
    return {name for name in mcp_client.mcp_manager.configs if name not in _disabled_servers}


def selectable_mcp_servers(is_admin: bool) -> list[str]:
    """Servers this caller may name in a /ask selection, in display order."""
    return [
        name
        for name, config in sorted(mcp_client.mcp_manager.configs.items())
        if is_admin or not config.admin_only
    ]


def resolve_mcp_selection(selection: Optional[str], is_admin: bool) -> Optional[Set[str]]:
    """One request's MCP servers, from a caller-supplied selection string.

    Returns None for "whatever the admin has enabled" — the default, and the
    only answer for paths that can't carry a selection at all (@mentions, DMs).

    The selection is a comma-separated list of server names, or the shorthands
    `all` / `none`. It says which servers the caller wants *of the ones they're
    allowed to set*; admin-only servers keep following the admin's toggle and
    are folded back in here, so a non-admin asking for `none` still gets those.

    Raises McpSelectionError, with a message meant for the caller, on a name
    that isn't configured or isn't theirs to set.
    """
    if selection is None or not selection.strip():
        return None

    configured = set(mcp_client.mcp_manager.configs)
    selectable = set(selectable_mcp_servers(is_admin))
    # Not the caller's to change, so their answer is the admin's answer.
    reserved = {
        name
        for name in configured - selectable
        if name not in _disabled_servers
    }

    raw = [part.strip() for part in selection.split(",") if part.strip()]
    lowered = [part.lower() for part in raw]

    if lowered == ["none"]:
        chosen: Set[str] = set()
    elif lowered == ["all"]:
        chosen = set(selectable)
    else:
        # Match case-insensitively — Discord's autocomplete is a suggestion,
        # not a constraint, and a typed name shouldn't fail on capitalisation.
        by_lower = {name.lower(): name for name in configured}
        unknown = [part for part in raw if part.lower() not in by_lower]
        if unknown:
            known = ", ".join(f"`{n}`" for n in sorted(selectable)) or "(none)"
            raise McpSelectionError(
                f"Unknown MCP server(s): {', '.join(f'`{u}`' for u in unknown)}. "
                f"Available to you: {known}."
            )
        resolved = [by_lower[part.lower()] for part in raw]
        forbidden = [name for name in resolved if name not in selectable]
        if forbidden:
            raise McpSelectionError(
                f"{', '.join(f'`{f}`' for f in forbidden)} "
                f"{'is' if len(forbidden) == 1 else 'are'} admin-only — "
                "an admin decides whether it runs. Leave it out of your selection."
            )
        chosen = set(resolved)

    return chosen | reserved


def get_mcp_tools(servers: Optional[Iterable[str]] = None) -> List[Callable]:
    """Return wrapped tools from the given servers, or from the enabled ones.

    `servers` is one request's resolved selection (`resolve_mcp_selection`);
    None means the admin's defaults, which is what every path that can't carry
    a per-request choice uses.
    """
    allowed = default_mcp_servers() if servers is None else set(servers)
    return [
        wrap_mcp_tool(
            unique_name,
            tool_obj,
            mcp_client.mcp_manager.cached_guidance(server_name),
            server=server_name,
        )
        for unique_name, (server_name, tool_obj) in mcp_client.mcp_manager.tool_map.items()
        if server_name in allowed
    ]
