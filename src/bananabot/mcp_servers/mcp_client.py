"""Connections to Model Context Protocol (MCP) servers: connecting, discovering
their tools and calling them. `mcp_manager` is the one set of connections."""
from __future__ import annotations

import asyncio
import logging
from contextlib import AsyncExitStack, asynccontextmanager
from dataclasses import dataclass
from typing import Any, Dict

from mcp import ClientSession

from bananabot.log import get_logger
from bananabot.mcp_servers.mcp_worker import run_in_worker
from bananabot.interfaces.tools import McpServerConfig

log = get_logger(__name__)


# Per server, appended to each of its tool descriptions. A server's own
# usage notes are worth having; a small model's whole context window is not
# a reasonable price for them.
MAX_SERVER_GUIDANCE_CHARS = 400


# No caller waits on an MCP server for longer than this for discovery or for a
# connection to close; a server that stalls is abandoned, not waited for.
MCP_OP_TIMEOUT_SECONDS = 15.0
# A command's first start may download its package (uvx) before it answers.
MCP_COMMAND_START_TIMEOUT_SECONDS = 120.0


@dataclass
class _Holder:
    """One server's connection: the task whose scopes its contexts live in."""

    task: asyncio.Task
    stop: asyncio.Event


class McpManager:
    """Connections to MCP servers.

    MCP's transports and sessions are anyio task groups, whose cancel scopes
    must be exited by the very task that entered them. Connects happen from
    whichever task needs one (startup, an admin edit, a tool call finding its
    session gone), so each server gets a *holder* task that enters its
    contexts, keeps them open, and exits them when told to (or at shutdown).
    Lifecycle operations on one server are serialised by a per-server lock;
    servers never wait on one another.
    """

    def __init__(self):
        self.sessions: Dict[str, ClientSession] = {}
        # Why the last connection attempt to a server failed, for the admin
        # front-ends; cleared on success and on disconnect.
        self.last_errors: Dict[str, str] = {}
        self.configs: Dict[str, McpServerConfig] = {}
        self.tool_map: Dict[str, tuple[str, Any]] = {} # tool_name -> (server_name, mcp_tool_obj)
        self._guidance: Dict[str, str] = {}  # server -> cached usage notes
        self._holders: Dict[str, _Holder] = {}
        self._locks: Dict[str, asyncio.Lock] = {}
        self._lock_users: Dict[str, int] = {}  # callers holding or queued on a server's lock
        # Set by `shutdown`: nothing connects, and nothing is published, after.
        self._closed = False

    def _lock(self, name: str) -> asyncio.Lock:
        return self._locks.setdefault(name, asyncio.Lock())

    @asynccontextmanager
    async def _locked(self, name: str):
        """The server's lock, counting who holds or waits for it so an unused
        lock can be dropped."""
        self._lock_users[name] = self._lock_users.get(name, 0) + 1
        try:
            async with self._lock(name):
                yield
        finally:
            left = self._lock_users[name] - 1
            if left:
                self._lock_users[name] = left
            else:
                del self._lock_users[name]

    # ── public API ────────────────────────────────────────────────────────

    async def connect_to_server(self, name: str, config: McpServerConfig):
        """Connect to an MCP server and discover its tools."""
        async with self._locked(name):
            # Store config for possible reconnections
            self.configs[name] = config
            await self._release(name)
            await self._establish_connection(name)

    async def disconnect_server(self, name: str) -> None:
        """Disconnect an MCP server and clean up its tools.

        The state is dropped inside the server's lock, after the connection is
        released: a connect still in flight holds that lock until it has
        published, so it can never write its session and tools back afterwards."""
        async with self._locked(name):
            await self._release(name)
            self._forget(name)
        if name not in self._lock_users:  # nobody holds or waits for it: drop it
            self._locks.pop(name, None)
        log.info(f"Disconnected MCP server: {name}")

    def _forget(self, name: str) -> None:
        self.sessions.pop(name, None)
        self.last_errors.pop(name, None)
        self.configs.pop(name, None)
        self._guidance.pop(name, None)
        self._drop_tools(name)

    def _drop_tools(self, name: str) -> None:
        self.tool_map = {
            t_name: (s_name, tool_obj)
            for t_name, (s_name, tool_obj) in self.tool_map.items()
            if s_name != name
        }

    async def _release(self, name: str) -> None:
        """Close a server's contexts: tell its holder task to exit them and wait
        (bounded; a holder that will not exit is cancelled)."""
        holder = self._holders.pop(name, None)
        if holder is not None:
            holder.stop.set()
            await _finish(holder.task, MCP_OP_TIMEOUT_SECONDS, name)

    async def _hold(self, name: str, config: McpServerConfig, ready: asyncio.Future, stop: asyncio.Event) -> None:
        """Holder task: enter the server's contexts, report the session, keep
        them open until `stop`, then exit them (here, in this task)."""
        stack = AsyncExitStack()
        stopped: list[str] = []  # why the worker says a command stopped
        try:
            if config.url and config.url.rstrip("/").endswith("/sse"):
                # Legacy transport, still served by older servers at an `/sse` path.
                from mcp.client.sse import sse_client
                log.info(f"Using SSE transport for {name} at {config.url}")
                transport_ctx = sse_client(config.url, headers=config.headers, httpx_client_factory=_http_client)
            elif config.url:
                from mcp.client.streamable_http import streamable_http_client
                log.info(f"Using streamable HTTP transport for {name} at {config.url}")
                http_client = await stack.enter_async_context(
                    _http_client(headers=config.headers)
                )
                transport_ctx = streamable_http_client(config.url, http_client=http_client)
            elif config.command:
                log.info(f"Starting {name} in the MCP worker with command: {config.command}")
                transport_ctx = run_in_worker(name, config, stopped)
            else:
                log.error(f"MCP server {name} has neither command nor url configured")
                ready.set_result(None)
                return

            log.debug(f"Entering transport context for {name}...")
            # Streamable HTTP also yields a session-id getter, which we don't need.
            read, write, *_ = await stack.enter_async_context(transport_ctx)
            session = ClientSession(read, write)

            log.info(f"Entering MCP session context for {name}...")
            await stack.enter_async_context(session)

            log.info(f"Initializing MCP session for {name}...")
            limit = MCP_OP_TIMEOUT_SECONDS if config.url else MCP_COMMAND_START_TIMEOUT_SECONDS
            try:
                await asyncio.wait_for(session.initialize(), timeout=limit)
            except TimeoutError:
                raise TimeoutError(f"it did not answer within {limit:.0f} seconds") from None
            log.info(f"MCP session for {name} initialized successfully.")
            ready.set_result(session)
            await stop.wait()
        except asyncio.CancelledError:
            # A transport that dies (a refused connection) cancels its own
            # scope, which can surface here as a cancel nobody asked for. Only
            # a cancel aimed at this task (shutdown) is passed on.
            if not ready.done():
                ready.set_exception(ConnectionError(stopped[0] if stopped else f"{name}: transport closed while connecting"))
            if asyncio.current_task().cancelling():
                raise
        except (Exception, BaseExceptionGroup) as exc:
            if not ready.done() and stopped:
                ready.set_exception(ConnectionError(stopped[0]))
            elif not ready.done():
                ready.set_exception(exc if isinstance(exc, Exception) else ConnectionError(f"{name}: {exc}"))
            else:
                log.debug(f"MCP server {name} failed while connected: {exc}")
        finally:
            try:
                await stack.aclose()
            except BaseException as exc:  # includes anyio's exception groups
                if isinstance(exc, asyncio.CancelledError) and asyncio.current_task().cancelling():
                    raise
                log.debug(f"Error closing MCP server {name}: {exc}")

    async def _establish_connection(self, name: str):
        """Connect `name`; the caller holds the server's lock."""
        config = self.configs.get(name)
        if not config or self._closed:
            return

        log.info(f"Establishing connection to MCP server: {name}")
        loop = asyncio.get_running_loop()
        ready: asyncio.Future = loop.create_future()
        # A connect cancelled while waiting never reads the outcome; mark it read.
        ready.add_done_callback(lambda f: f.cancelled() or f.exception())
        stop = asyncio.Event()
        task = loop.create_task(self._hold(name, config, ready, stop), name=f"mcp-{name}")
        self._holders[name] = _Holder(task, stop)
        try:
            session = await ready
            if session is None:  # nothing to connect to (already logged)
                await self._release(name)
                return
            if self._closed:  # shutdown began while connecting: publish nothing
                await self._release(name)
                return
            self.sessions[name] = session

            # Discover tools
            async with asyncio.timeout(MCP_OP_TIMEOUT_SECONDS):
                tools_result = await session.list_tools()
            if self._closed:
                self.sessions.pop(name, None)
                await self._release(name)
                return
            # A reconnect finds the same tools again; the old entries go first
            # so they are not kept beside new `<server>_<tool>` copies.
            self._drop_tools(name)
            for tool in tools_result.tools:
                unique_name = tool.name
                if self._is_taken(unique_name):
                    unique_name = f"{name}_{tool.name}"
                if self._is_taken(unique_name):
                    log.warning(f"MCP server {name}: tool {tool.name} left out, its name is taken")
                    continue
                self.tool_map[unique_name] = (name, tool)
                log.debug(f"Discovered MCP tool: {unique_name} from {name}")

            # Once, here, rather than on every request that offers these tools.
            await self.server_guidance(name)
            self.last_errors.pop(name, None)

        except asyncio.CancelledError:
            self.sessions.pop(name, None)
            await self._release(name)
            raise
        except Exception as e:
            log.error(f"Failed to connect to MCP server {name}: {e}")
            self.last_errors[name] = str(e) or type(e).__name__
            self.sessions.pop(name, None)
            await self._release(name)

    def _is_taken(self, tool_name: str) -> bool:
        """Whether a built-in tool, even one switched off, or another server's
        tool has this name. Tools are looked up by name, so a server could
        otherwise put its own in the place of `send_message` or `Bash`."""
        from bananabot.tools import ALL_TOOLS

        taken = {*self.tool_map, *(t.__name__ for t in ALL_TOOLS)}
        return tool_name.lower() in {t.lower() for t in taken}

    def _is_gone(self, name: str) -> bool:
        """Whether the server's holder task has ended, so its session is dead
        even though nothing has failed a call on it yet."""
        holder = self._holders.get(name)
        return holder is not None and holder.task.done()

    async def ensure_session(self, server_name: str) -> ClientSession:
        """Ensure a session is active, reconnecting if necessary."""
        if server_name in self.sessions and self._is_gone(server_name):
            self.sessions.pop(server_name, None)
        session = self.sessions.get(server_name)
        if not session:
            async with self._locked(server_name):
                if self._is_gone(server_name):
                    self.sessions.pop(server_name, None)
                if server_name not in self.sessions:  # another caller got there first
                    await self._release(server_name)
                    await self._establish_connection(server_name)
            session = self.sessions.get(server_name)
            if not session:
                raise RuntimeError(f"Could not establish session for {server_name}")
        return session

    async def call_tool(self, tool_name: str, arguments: Dict[str, Any]) -> str:
        """Execute an MCP tool."""
        if tool_name not in self.tool_map:
            raise ValueError(f"Tool {tool_name} not found in MCP registry")
            
        server_name, tool_obj = self.tool_map[tool_name]
        
        try:
            session = await self.ensure_session(server_name)
            log.info(f"Calling MCP tool {tool_name} on server {server_name}")
            result = await session.call_tool(tool_obj.name, arguments)
        except Exception as e:
            # Discard a broken session for a future, independently requested call.
            # Never replay a call: it may already have committed a side effect.
            if _is_closed_error(e):
                self.sessions.pop(server_name, None)
            raise
        
        # Check for error in result
        prefix = "⚠️ MCP Tool Error: " if getattr(result, "isError", False) else ""
        
        # MCP results can have multiple content items
        text_parts = []
        for item in result.content:
            if hasattr(item, "text"):
                text_parts.append(item.text)
            elif (resource := getattr(item, "resource", None)) is not None:
                # An embedded file: its text, or that there is one we can't read.
                uri = getattr(resource, "uri", "")
                if (text := getattr(resource, "text", None)) is not None:
                    text_parts.append(f"[Resource: {uri}]\n{text}")
                else:
                    text_parts.append(f"[Resource: {uri} ({getattr(resource, 'mimeType', None) or 'binary'}), not text]")
            elif hasattr(item, "data"):
                text_parts.append(f"[Binary Data ({getattr(item, 'mimeType', 'unknown')})]")
            elif hasattr(item, "uri"):
                text_parts.append(f"[Resource: {item.uri}]")
        
        return prefix + "\n".join(text_parts)

    async def shutdown(self, timeout: float | None = None):
        """Shutdown all MCP sessions: every holder is told to exit its own
        scopes, waited for at most `timeout` (default `MCP_OP_TIMEOUT_SECONDS`),
        and cancelled if still running. Queues behind nothing."""
        log.info("Shutting down all MCP sessions...")
        self._closed = True
        holders = list(self._holders.items())
        self._holders.clear()
        for _, holder in holders:
            holder.stop.set()
        limit = MCP_OP_TIMEOUT_SECONDS if timeout is None else timeout
        if holders:
            # The straggler wait is part of `limit`, not added to it.
            loop = asyncio.get_running_loop()
            end = loop.time() + limit
            grace = min(1.0, limit / 4)
            await asyncio.wait([h.task for _, h in holders], timeout=max(0.0, limit - grace))
            stragglers = [(n, h) for n, h in holders if not h.task.done()]
            for name, holder in stragglers:
                log.warning(f"MCP server {name} did not close in time; cancelling it.")
                holder.task.cancel()
            if stragglers:
                await asyncio.wait([h.task for _, h in stragglers], timeout=max(0.0, end - loop.time()))
        self._clear()
        log.info("All MCP sessions closed.")

    def reopen(self) -> None:
        """Allow connections again (startup, after a previous `shutdown`)."""
        self._closed = False

    def _clear(self) -> None:
        self.sessions.clear()
        self.tool_map.clear()
        self.configs.clear()
        self._guidance.clear()

    def cached_guidance(self, name: str) -> str:
        """The note `server_guidance` read at connect time; empty if it has none."""
        return self._guidance.get(name, "")

    async def server_guidance(self, name: str) -> str:
        """One server's prompts, as a short note for its tool descriptions.

        Read once at connect time and cached. This used to be fetched for
        every server on every single request and pasted into the system
        prompt — a network round trip per message, and an unbounded number
        of tokens from a server we don't control landing in front of a model
        that might only have 8k of window. Capped for the same reason: an
        MCP server is entitled to its own opinions about how it should be
        used, but not to the whole context.
        """
        if name in self._guidance:
            return self._guidance[name]

        parts: list[str] = []
        try:
            session = await self.ensure_session(name)
            async with asyncio.timeout(MCP_OP_TIMEOUT_SECONDS):
                prompts_result = await session.list_prompts()
                for prompt in prompts_result.prompts:
                    log.debug(f"Fetching MCP prompt '{prompt.name}' from {name}")
                    content = await session.get_prompt(prompt.name)
                    for msg in content.messages:
                        text = None
                        if hasattr(msg.content, "text"):
                            text = msg.content.text
                        elif isinstance(msg.content, dict) and "text" in msg.content:
                            text = msg.content["text"]
                        if text:
                            parts.append(text.strip())
        except Exception as e:
            log.warning(f"Failed to fetch prompts from {name}: {e}")

        guidance = " ".join(" ".join(parts).split())[:MAX_SERVER_GUIDANCE_CHARS]
        if not self._closed:  # shutdown has cleared the caches; do not refill them
            self._guidance[name] = guidance
        return guidance

def _http_client(headers: dict[str, str] | None = None, timeout: Any = None, auth: Any = None) -> Any:
    """MCP's HTTP client, which follows redirects, held to the server's own
    host: elsewhere it would take the configured headers along, and could be
    pointed at a service only the bot can reach."""
    import httpx
    from mcp.shared._httpx_utils import create_mcp_http_client

    async def stay_on_host(response: Any) -> None:
        if not response.has_redirect_location:
            return
        here = response.request.url
        there = here.join(response.headers["location"])
        ports = {"http": 80, "https": 443}
        same = there.scheme == here.scheme and (there.port or ports.get(there.scheme)) == (here.port or ports.get(here.scheme))
        upgrade = here.scheme == "http" and there.scheme == "https"
        if there.host != here.host or not (same or upgrade):
            raise httpx.RequestError(f"it redirects to another address ({there.host})", request=response.request)

    client = create_mcp_http_client(headers=headers, timeout=timeout, auth=auth)
    client.event_hooks["response"].append(stay_on_host)
    return client


def _is_closed_error(exc: BaseException) -> bool:
    """A transport that has gone away. anyio's errors have an empty message, so
    the type is what identifies them."""
    import anyio
    from mcp.shared.exceptions import McpError

    if isinstance(exc, BaseExceptionGroup):
        return any(_is_closed_error(inner) for inner in exc.exceptions)
    if isinstance(exc, (anyio.ClosedResourceError, anyio.BrokenResourceError)):
        return True
    text = str(exc).lower()
    return "stream is closed" in text or (isinstance(exc, McpError) and "connection closed" in text)


async def _finish(task: asyncio.Task, timeout: float, what: str) -> None:
    """Wait for `task` at most `timeout`, then cancel it (and give it a moment)."""
    await asyncio.wait({task}, timeout=timeout)
    if not task.done():
        log.warning(f"MCP server {what} did not close in time; cancelling it.")
        task.cancel()
        await asyncio.wait({task}, timeout=1.0)
    if task.done() and not task.cancelled():
        task.exception()  # mark retrieved


# Global singleton
mcp_manager = McpManager()

# Set logging levels for MCP and HTTPX
logging.getLogger("mcp").setLevel(logging.DEBUG)
logging.getLogger("httpx").setLevel(logging.DEBUG)
