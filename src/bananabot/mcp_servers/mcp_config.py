"""Adding, removing and loading the configured MCP servers."""
from __future__ import annotations

import asyncio
import re
import shlex
from urllib.parse import urlsplit

from bananabot.interfaces.errors import FieldError
from bananabot.interfaces.tools import McpServerConfig
from bananabot.log import get_logger
from bananabot.mcp_servers import mcp_client, mcp_oauth
from bananabot.mcp_servers.mcp_worker import forget_server

log = get_logger(__name__)

_MCP_CONFIGS_KEY = "mcp_servers"

_SERVER_NAME = re.compile(r"^[A-Za-z0-9_-]{1,50}$")
_ENV_KEY = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_HEADER_KEY = re.compile(r"^[!#$%&'*+.^_`|~0-9A-Za-z-]+$")


def _parse_pairs(field_name: str, text: str, *, colon: bool) -> dict[str, str]:
    """KEY=value lines (headers may also be `Name: value`). The error names the
    line number only, never its content: it may be a secret."""
    pairs: dict[str, str] = {}
    key_ok = _HEADER_KEY if colon else _ENV_KEY
    for number, raw in enumerate(text.splitlines(), 1):
        line = raw.strip()
        if not line:
            continue
        cuts = [i for i in (line.find("="), line.find(":") if colon else -1) if i > 0]
        key = line[:min(cuts)].strip() if cuts else ""
        if not cuts or not key_ok.match(key):
            raise FieldError(field_name, f"Line {number} is not a valid {'Name: value' if colon else 'KEY=value'} pair.")
        pairs[key] = line[min(cuts) + 1:].strip()
    return pairs


def _parse_args(text: str) -> list[str]:
    """One argument per line. An option with its value and more after it, as
    copied from a README (`--from git+https://… some-server`), is split the
    way a shell would; anything else keeps its spaces."""
    args: list[str] = []
    for number, raw in enumerate(text.splitlines(), 1):
        line = raw.strip()
        first = line.split(None, 1)[0] if line else ""
        if first.startswith("-") and first != line and "=" not in first:
            try:
                args += shlex.split(line)
            except ValueError:
                raise FieldError("args", f"Line {number} has a quote that is never closed.") from None
        elif line:
            args.append(line)
    return args


def server_config(name: str) -> McpServerConfig | None:
    """The stored configuration of a server, or None."""
    return mcp_client.mcp_manager.configs.get(name)


def is_connected(name: str) -> bool:
    return name in mcp_client.mcp_manager.sessions


def needs_sign_in(name: str) -> bool:
    """Whether the server refused the bot for want of a sign-in."""
    return name in mcp_client.mcp_manager.needs_sign_in


def build_server_config(
    name: str, *, new: bool, transport: str, command: str = "", args: str = "", url: str = "", env: str = "",
    headers: str = "", clear_env: bool = False, clear_headers: bool = False, admin_only: bool = False,
) -> McpServerConfig:
    """Check what an admin entered for a server (one argument, KEY=value or
    header per line) and make its configuration. FieldError names what is wrong.

    Secrets merge: blank `env`/`headers` keep the stored ones, new keys are
    added, and the clear flags drop what was stored."""
    if not _SERVER_NAME.match(name):
        raise FieldError("name", "The name must be 1 to 50 letters, digits, - or _.")
    existing = server_config(name)
    if new and existing is not None:
        raise FieldError("name", f"An MCP server named {name} already exists; edit it instead.")
    if transport == "url":
        try:
            parts = urlsplit(url)
            valid = parts.scheme in ("http", "https") and bool(parts.hostname)
        except ValueError:
            valid = False
        if not valid:
            raise FieldError("url", "The URL must start with http:// or https://.")
        kept = dict(existing.headers) if existing and not clear_headers else {}
        return McpServerConfig(
            url=url, headers={**kept, **_parse_pairs("headers", headers, colon=True)}, admin_only=admin_only,
        )
    if not command or command.startswith(("http://", "https://")) or "\n" in command:
        raise FieldError("command", "Enter the command to run (a URL belongs in the URL transport).")
    kept = dict(existing.env) if existing and not clear_env else {}
    return McpServerConfig(
        command=command, args=_parse_args(args),
        env={**kept, **_parse_pairs("env", env, colon=False)}, admin_only=admin_only,
    )


async def add_or_update_mcp_server(name: str, config: McpServerConfig) -> str | None:
    """Save an MCP server configuration in config.json and establish connection.

    The config is kept even when the connection fails (the server may simply
    be down right now; the bot keeps trying). Returns None when connected,
    otherwise why it could not connect, so the caller can tell the admin."""
    from bananabot.settings.persisted_state import load_dict, save_dict

    all_servers = load_dict(_MCP_CONFIGS_KEY)
    all_servers[name] = config.to_dict()
    save_dict(_MCP_CONFIGS_KEY, all_servers)

    if config.url is None or not mcp_oauth.is_signed_in(name, config.url):
        mcp_oauth.forget(name)  # made for another address, or never finished

    return await reconnect_mcp_server(name, config)


async def reconnect_mcp_server(name: str, config: McpServerConfig) -> str | None:
    """Close a server's connection and open a new one, reading its tools again.
    Returns None when connected, otherwise why it could not."""
    await mcp_client.mcp_manager.disconnect_server(name)
    await mcp_client.mcp_manager.connect_to_server(name, config)
    if name in mcp_client.mcp_manager.sessions:
        log.info(f"Connected MCP server: {name}")
        return None
    error = mcp_client.mcp_manager.last_errors.get(name) or "no session was established"
    log.warning(f"Could not connect to MCP server {name}: {error}")
    return error


async def delete_mcp_server(name: str) -> None:
    """Disconnect an MCP server and remove its configuration from config.json."""
    from bananabot.settings.persisted_state import load_dict, save_dict

    existing = server_config(name)
    had_command = existing is not None and bool(existing.command)
    all_servers = load_dict(_MCP_CONFIGS_KEY)
    if name in all_servers:
        del all_servers[name]
        save_dict(_MCP_CONFIGS_KEY, all_servers)

    await mcp_client.mcp_manager.disconnect_server(name)
    mcp_oauth.forget(name)
    if had_command:
        await forget_server(name)
    log.info(f"Deleted MCP server: {name}")


async def init_mcp():
    """Load MCP config from persisted state and connect to configured servers."""
    from bananabot.settings.persisted_state import load_dict

    servers_dict = load_dict(_MCP_CONFIGS_KEY)
    mcp_client.mcp_manager.reopen()

    for name, srv_data in servers_dict.items():
        if isinstance(srv_data, dict):
            config = McpServerConfig.from_dict(srv_data)
            try:
                await mcp_client.mcp_manager.connect_to_server(name, config)
            except asyncio.CancelledError:
                # A refused transport can surface as a cancel nobody asked for;
                # one server must not abort startup. A real cancel still passes.
                task = asyncio.current_task()
                if task is not None and task.cancelling():
                    raise
                log.error(f"Error connecting to MCP server {name}: cancelled")
            except Exception as e:
                log.error(f"Error connecting to MCP server {name}: {e}")
