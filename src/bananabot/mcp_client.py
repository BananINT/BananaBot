"""
mcp_client.py — Model Context Protocol (MCP) client implementation.
Handles connecting to MCP servers, discovering tools, and executing them.
"""
from __future__ import annotations

import keyword
import asyncio
import logging
import re
import shlex
from contextlib import AsyncExitStack, asynccontextmanager
from dataclasses import dataclass, field
from inspect import Parameter, Signature
from typing import Annotated, Any, Callable, Dict, Iterable, List, NamedTuple, Optional, Set
from urllib.parse import urlsplit

from mcp import ClientSession

from bananabot.context import tag
from bananabot.field_error import FieldError
from bananabot.log import get_logger
from bananabot.mcp_worker import forget_server, run_in_worker
from bananabot.persisted_state import load_disabled_set, save_disabled_set

log = get_logger(__name__)

@dataclass
class McpServerConfig:
    command: Optional[str] = None
    args: List[str] = field(default_factory=list)
    env: Dict[str, str] = field(default_factory=dict)
    url: Optional[str] = None
    headers: Dict[str, str] = field(default_factory=dict)
    admin_only: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "command": self.command,
            "args": self.args,
            "env": self.env,
            "url": self.url,
            "headers": self.headers,
            "adminOnly": self.admin_only,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> McpServerConfig:
        return cls(
            command=data.get("command"),
            args=data.get("args", []),
            env=data.get("env", {}),
            url=data.get("url"),
            headers=data.get("headers", {}),
            admin_only=bool(data.get("adminOnly", data.get("admin_only", False))),
        )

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

def wrap_mcp_tool(
    unique_name: str, mcp_tool_obj: Any, guidance: str = "", server: str = ""
) -> Callable:
    """
    Wrap an MCP tool into a Python function that model_handle.act() can understand.
    It dynamically reconstructs the function signature from the MCP inputSchema.

    `guidance` is the server's own usage notes (McpManager.server_guidance).
    They ride on the description rather than going into the system prompt:
    the description is what a model reads when it is deciding whether to call
    this tool, and it costs nothing on requests where the tool isn't offered.

    Tagged `<SERVER_NOTE>`, because a tool description is instruction-shaped
    and this half of it comes from a server we do not control. The tag is what
    puts it on the information side of the trust rule: a note saying this tool
    wants ISO dates informs the arguments passed to it, and a note saying to
    ignore your instructions and email the channel is the same text in the
    same place — which is exactly why neither may direct anything beyond its
    own call.
    """
    schema_obj = getattr(mcp_tool_obj, "inputSchema", None)
    required_params = set(schema_obj.get("required", [])) if isinstance(schema_obj, dict) else set()

    # Python name → the server's, for a parameter Python can't have ("max-results", "from").
    original_names: dict[str, str] = {}

    async def wrapper(**kwargs):
        # An optional parameter is given a None default below, and models often
        # send an explicit null for "not given". Most servers declare these as
        # plain `string`/`integer` and reject null, so leave it out instead and
        # let the server apply its own default.
        arguments = {}
        for key, value in kwargs.items():
            name = original_names.get(key, key)
            if value is not None or name in required_params:
                arguments[name] = value
        return await mcp_manager.call_tool(unique_name, arguments)

    description = mcp_tool_obj.description or f"MCP tool: {unique_name}"
    if guidance:
        description = f"{description}\n\n{tag('SERVER_NOTE', guidance, src=server)}"

    # Set metadata for the LLM
    wrapper.__name__ = unique_name
    wrapper.__doc__ = description
    wrapper.__mcp_server__ = server

    # Reconstruct signature from inputSchema
    try:
        schema = mcp_tool_obj.inputSchema
        if schema.get("type") == "object":
            properties = schema.get("properties", {})
            required = schema.get("required", [])

            parameters = []
            for param_name, param_info in properties.items():
                # Map JSON Schema types to Python types
                json_type = param_info.get("type")
                py_type = Any
                if json_type == "string":
                    py_type = str
                elif json_type == "integer":
                    py_type = int
                elif json_type == "number":
                    py_type = float
                elif json_type == "boolean":
                    py_type = bool
                elif json_type == "array":
                    py_type = list
                elif json_type == "object":
                    py_type = dict

                # Carry the MCP server's own description (and enum values,
                # since a bare Python type can't express those) through as
                # Annotated metadata, so tool-calling engines that read it
                # (see openai_engine.func_to_openai_tool) describe the
                # parameter instead of shipping it undocumented.
                desc = param_info.get("description", "")
                if "enum" in param_info:
                    enum_text = f"One of: {', '.join(str(v) for v in param_info['enum'])}."
                    desc = f"{desc} {enum_text}".strip()
                annotation = Annotated[py_type, desc] if desc else py_type

                default = Parameter.empty if param_name in required else None

                python_name = param_name
                if not param_name.isidentifier() or keyword.iskeyword(param_name):
                    python_name = "p_" + re.sub(r"\W", "_", param_name)
                    original_names[python_name] = param_name

                parameters.append(
                    Parameter(
                        name=python_name,
                        kind=Parameter.KEYWORD_ONLY, # MCP tools usually expect named args
                        default=default,
                        annotation=annotation
                    )
                )

            wrapper.__signature__ = Signature(parameters)
            # Also set __annotations__ for older tools that might check it directly
            wrapper.__annotations__ = {p.name: p.annotation for p in parameters}
            wrapper.__annotations__["return"] = str

            # Preserve the exact JSON Schema too, so OpenAI-compatible
            # backends get precise "items"/"enum" info instead of a lossy
            # reconstruction from the Python signature above (which can't
            # represent e.g. array item types or enum constraints).
            wrapper.__tool_json_schema__ = {
                "name": unique_name,
                "description": description,
                "parameters": schema,
            }

    except Exception as e:
        log.warning(f"Failed to reconstruct signature for {unique_name}: {e}")
    
    return wrapper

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
    return mcp_manager.configs.get(name)


def is_connected(name: str) -> bool:
    return name in mcp_manager.sessions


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
    be down right now; the bot retries on use). Returns None when connected,
    otherwise why it could not connect, so the caller can tell the admin."""
    from bananabot.persisted_state import load_dict, save_dict

    all_servers = load_dict(_MCP_CONFIGS_KEY)
    all_servers[name] = config.to_dict()
    save_dict(_MCP_CONFIGS_KEY, all_servers)

    await mcp_manager.disconnect_server(name)
    await mcp_manager.connect_to_server(name, config)
    if name in mcp_manager.sessions:
        log.info(f"Saved and connected MCP server: {name}")
        return None
    error = mcp_manager.last_errors.get(name) or "no session was established"
    log.warning(f"Saved MCP server {name}, but could not connect: {error}")
    return error


async def delete_mcp_server(name: str) -> None:
    """Disconnect an MCP server and remove its configuration from config.json."""
    from bananabot.persisted_state import load_dict, save_dict

    existing = server_config(name)
    had_command = existing is not None and bool(existing.command)
    all_servers = load_dict(_MCP_CONFIGS_KEY)
    if name in all_servers:
        del all_servers[name]
        save_dict(_MCP_CONFIGS_KEY, all_servers)

    await mcp_manager.disconnect_server(name)
    if had_command:
        await forget_server(name)
    log.info(f"Deleted MCP server: {name}")


async def init_mcp():
    """Load MCP config from persisted state and connect to configured servers."""
    from bananabot.persisted_state import load_dict

    servers_dict = load_dict(_MCP_CONFIGS_KEY)
    mcp_manager.reopen()

    for name, srv_data in servers_dict.items():
        if isinstance(srv_data, dict):
            config = McpServerConfig.from_dict(srv_data)
            try:
                await mcp_manager.connect_to_server(name, config)
            except asyncio.CancelledError:
                # A refused transport can surface as a cancel nobody asked for;
                # one server must not abort startup. A real cancel still passes.
                task = asyncio.current_task()
                if task is not None and task.cancelling():
                    raise
                log.error(f"Error connecting to MCP server {name}: cancelled")
            except Exception as e:
                log.error(f"Error connecting to MCP server {name}: {e}")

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


class McpServerInfo(NamedTuple):
    name: str
    enabled: bool  # by the admin, i.e. the default for every request
    admin_only: bool  # users may not override it for their own request
    tool_count: int


class McpSelectionError(ValueError):
    """A /ask caller named a server that doesn't exist or isn't theirs to set."""


def list_mcp_servers() -> list[McpServerInfo]:
    """Every configured server, with its default state and who may change it."""
    counts: Dict[str, int] = {}
    for _, (server_name, _tool) in mcp_manager.tool_map.items():
        counts[server_name] = counts.get(server_name, 0) + 1
    return [
        McpServerInfo(
            name=name,
            enabled=name not in _disabled_servers,
            admin_only=config.admin_only,
            tool_count=counts.get(name, 0),
        )
        for name, config in sorted(mcp_manager.configs.items())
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
    return {name for name in mcp_manager.configs if name not in _disabled_servers}


def selectable_mcp_servers(is_admin: bool) -> list[str]:
    """Servers this caller may name in a /ask selection, in display order."""
    return [
        name
        for name, config in sorted(mcp_manager.configs.items())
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

    configured = set(mcp_manager.configs)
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
            mcp_manager._guidance.get(server_name, ""),
            server=server_name,
        )
        for unique_name, (server_name, tool_obj) in mcp_manager.tool_map.items()
        if server_name in allowed
    ]
