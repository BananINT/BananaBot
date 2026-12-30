"""
mcp_worker.py — MCP servers started by a command, run in the mcp container.

Such a server is third-party code. Started by the bot itself it would share
the bot's user, and with it every token in config.json and every service on
the bot's network. So the bot never starts one: it asks the worker
(docker/mcp) to, and exchanges the server's stdin and stdout lines over a
WebSocket. There is no fallback to running it here when the worker is down.
"""
from __future__ import annotations

from contextlib import asynccontextmanager
from typing import TYPE_CHECKING, Any, AsyncIterator

import aiohttp
import anyio
from mcp.shared.message import SessionMessage
from mcp.types import JSONRPCMessage

from bananabot.log import get_logger
from bananabot.workers.services import CONNECT_TIMEOUT_SECONDS, get_service_url

if TYPE_CHECKING:
    from bananabot.interfaces.tools import McpServerConfig

log = get_logger(__name__)

MAX_MESSAGE_BYTES = 16 * 1024 * 1024


@asynccontextmanager
async def run_in_worker(name: str, config: McpServerConfig, stopped: list[str]) -> AsyncIterator[tuple[Any, Any]]:
    """An MCP transport to a server the worker starts. If the server stops by
    itself, why is added to `stopped` before the streams close."""
    to_session, read = anyio.create_memory_object_stream(0)
    write, from_session = anyio.create_memory_object_stream(0)
    timeout = aiohttp.ClientTimeout(total=None, sock_connect=CONNECT_TIMEOUT_SECONDS)
    async with aiohttp.ClientSession(timeout=timeout) as http:
        try:
            ws = await http.ws_connect(f"{get_service_url('mcp')}/run", heartbeat=30, max_msg_size=MAX_MESSAGE_BYTES)
        except (aiohttp.ClientError, OSError, TimeoutError) as exc:
            log.debug(f"MCP worker unreachable: {exc}")
            raise ConnectionError("The MCP worker, which runs commands, is not reachable.") from None

        async def reader() -> None:
            async with to_session:
                async for frame in ws:
                    if frame.type is aiohttp.WSMsgType.BINARY:
                        stopped.append(frame.data.decode(errors="replace"))
                    elif frame.type is aiohttp.WSMsgType.TEXT:
                        try:
                            message: Any = SessionMessage(JSONRPCMessage.model_validate_json(frame.data))
                        except ValueError as exc:  # a line that isn't MCP, such as a stray print
                            message = exc
                        await to_session.send(message)

        async def writer() -> None:
            async with from_session:
                async for item in from_session:
                    try:
                        await ws.send_str(item.message.model_dump_json(by_alias=True, exclude_none=True))
                    except ConnectionError:  # stopped: the reader has, or is about to get, the reason
                        return

        async with ws:
            await ws.send_json({"name": name, "command": config.command, "args": config.args, "env": config.env})
            async with anyio.create_task_group() as tasks:
                tasks.start_soon(reader)
                tasks.start_soon(writer)
                try:
                    yield read, write
                finally:
                    tasks.cancel_scope.cancel()


async def forget_server(name: str) -> None:
    """Remove what a deleted server downloaded and stored, so a later one of
    the same name doesn't start from it."""
    try:
        async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=30)) as http:
            async with http.delete(f"{get_service_url('mcp')}/servers/{name}") as resp:
                resp.raise_for_status()
    except (aiohttp.ClientError, OSError, TimeoutError) as exc:
        log.warning(f"The files of MCP server {name} were not removed from the worker: {exc}")
