"""McpManager: each server lives in its own holder task; servers never wait on one another.

MCP's transports are anyio task groups, whose cancel scopes must be exited by
the task that entered them. The fakes below use a real anyio task group as the
transport, so a connect from one task and a shutdown from another would raise
exactly as the real thing does.
"""
from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
from types import SimpleNamespace

import anyio
import pytest

from bananabot.mcp_servers import mcp_client, mcp_config
from bananabot.mcp_servers.mcp_client import McpManager
from bananabot.interfaces.tools import McpServerConfig


@pytest.fixture
def transport(monkeypatch):
    """A fake stdio transport on an anyio task group, and a fake session."""
    events: list[tuple[str, str, asyncio.Task]] = []  # (what, server, task)

    @asynccontextmanager
    async def fake_stdio(params):
        name = params.args[0]
        events.append(("enter", name, asyncio.current_task()))
        async with anyio.create_task_group() as group:
            group.start_soon(anyio.sleep_forever)
            try:
                yield object(), object()
            finally:
                events.append(("exit", name, asyncio.current_task()))
                group.cancel_scope.cancel()

    class FakeSession:
        fail = False

        def __init__(self, read, write, message_handler):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *exc):
            return False

        async def initialize(self):
            if FakeSession.fail:
                raise RuntimeError("handshake failed")
            return SimpleNamespace(instructions=None)

        async def list_tools(self):
            return SimpleNamespace(tools=[SimpleNamespace(name="t", description="", inputSchema={})], nextCursor=None)

        async def list_prompts(self):
            return SimpleNamespace(prompts=[])

    monkeypatch.setattr("mcp.client.stdio.stdio_client", fake_stdio)
    monkeypatch.setattr(mcp_client, "ClientSession", FakeSession)
    FakeSession.fail = False
    return SimpleNamespace(events=events, session=FakeSession)


def _cfg(name: str) -> McpServerConfig:
    return McpServerConfig(command="fake", args=[name])


async def _in_new_task(coro):
    return await asyncio.ensure_future(coro)


async def test_connects_from_other_tasks_are_all_entered_and_exited_by_the_owner(transport):
    manager = McpManager()
    await _in_new_task(manager.connect_to_server("a", _cfg("a")))
    await _in_new_task(manager.connect_to_server("b", _cfg("b")))
    assert set(manager.sessions) == {"a", "b"}

    # A session lost to a closed stream is re-established by whoever calls next.
    manager.sessions.pop("a")
    await _in_new_task(manager.ensure_session("a"))
    assert "a" in manager.sessions

    await _in_new_task(manager.disconnect_server("b"))
    assert "b" not in manager.sessions and "t" in manager.tool_map  # a's tool stays

    await _in_new_task(manager.shutdown())  # yet another task: must not raise
    assert manager.sessions == {} and manager._holders == {}

    # Whatever task entered a server's contexts exited them, and it was never
    # one of the tasks that asked for the connect/disconnect/shutdown.
    entered = [(n, t) for what, n, t in transport.events if what == "enter"]
    exited = [(n, t) for what, n, t in transport.events if what == "exit"]
    assert sorted(n for n, _ in entered) == ["a", "a", "b"]
    assert sorted(map(str, exited)) == sorted(map(str, entered))
    assert asyncio.current_task() not in {t for _, t in entered}


async def test_failed_connect_closes_what_it_entered(transport):
    manager = McpManager()
    transport.session.fail = True
    await _in_new_task(manager.connect_to_server("a", _cfg("a")))
    assert "a" not in manager.sessions
    assert manager.last_errors["a"] == "handshake failed"
    assert [w for w, *_ in transport.events] == ["enter", "exit"]
    await manager.shutdown()


async def test_concurrent_reconnects_connect_once(transport):
    manager = McpManager()
    manager.configs["a"] = _cfg("a")
    await asyncio.gather(*(asyncio.ensure_future(manager.ensure_session("a")) for _ in range(4)))
    assert [w for w, *_ in transport.events].count("enter") == 1
    await manager.shutdown()


async def test_shutdown_without_any_connection_is_harmless():
    manager = McpManager()
    await manager.shutdown()
    await manager.shutdown()


async def test_a_spurious_cancel_while_connecting_is_an_error_not_a_cancel(monkeypatch):
    """A refused transport can cancel its own scope; the caller must see a
    failed connect, never a CancelledError, and the next server still works."""
    @asynccontextmanager
    async def refused(params):
        raise asyncio.CancelledError("cancel scope of a dead transport")
        yield  # pragma: no cover

    monkeypatch.setattr("mcp.client.stdio.stdio_client", refused)
    manager = McpManager()
    await asyncio.wait_for(manager.connect_to_server("a", _cfg("a")), 5)
    assert "transport closed" in manager.last_errors["a"] and "a" not in manager.sessions
    await asyncio.wait_for(manager.connect_to_server("b", _cfg("b")), 5)
    assert "b" in manager.last_errors
    await manager.shutdown()


async def test_init_mcp_survives_a_server_that_cannot_connect(monkeypatch):
    from bananabot.settings import persisted_state

    manager = McpManager()
    monkeypatch.setattr(mcp_client, "mcp_manager", manager)
    monkeypatch.setattr(
        persisted_state, "load_dict",
        lambda key: {"refused": {"url": "http://127.0.0.1:9/mcp"}, "gone": {"command": "/nonexistent/x"}},
    )
    await asyncio.wait_for(mcp_config.init_mcp(), 20)
    assert set(manager.last_errors) == {"refused", "gone"} and manager.sessions == {}
    await manager.shutdown()


# ── real servers: scripts run as stdio MCP servers ───────────────────────────

OK_SERVER = """
import asyncio
from mcp.server.fastmcp import FastMCP
m = FastMCP("ok")
@m.tool()
async def slow(n: float) -> str:
    await asyncio.sleep(n)
    return f"slept {n}"
m.run()
"""

HANG_SERVER = """
import sys, json
for line in sys.stdin:
    msg = json.loads(line)
    if msg.get("method") == "initialize":
        print(json.dumps({"jsonrpc": "2.0", "id": msg["id"], "result": {
            "protocolVersion": msg["params"]["protocolVersion"], "capabilities": {"tools": {}},
            "serverInfo": {"name": "h", "version": "1"}}}), flush=True)
"""


@pytest.fixture
def servers(tmp_path):
    import sys

    ok, hang = tmp_path / "ok.py", tmp_path / "hang.py"
    ok.write_text(OK_SERVER)
    hang.write_text(HANG_SERVER)
    return (
        McpServerConfig(command=sys.executable, args=[str(ok)]),
        McpServerConfig(command=sys.executable, args=[str(hang)]),
        McpServerConfig(url="http://127.0.0.1:9/mcp"),  # refused
    )


async def test_a_refused_server_then_a_working_one_both_resolve(servers):
    ok, _, refused = servers
    manager = McpManager()
    await asyncio.wait_for(manager.connect_to_server("refused", refused), 20)
    assert "refused" in manager.last_errors and "refused" not in manager.sessions
    await asyncio.wait_for(manager.connect_to_server("ok", ok), 30)
    assert "ok" in manager.sessions and "slow" in manager.tool_map
    await asyncio.wait_for(manager.shutdown(), 10)


async def test_a_server_hanging_in_discovery_blocks_no_other_server(servers, monkeypatch):
    import time

    ok, hang, _ = servers
    monkeypatch.setattr(mcp_client, "MCP_OP_TIMEOUT_SECONDS", 3.0)
    manager = McpManager()
    hanging = asyncio.ensure_future(manager.connect_to_server("hang", hang))
    await asyncio.sleep(1.0)  # initialized, now stuck in list_tools
    assert not hanging.done()

    start = time.monotonic()
    await asyncio.wait_for(manager.connect_to_server("ok", ok), 30)
    assert "ok" in manager.sessions
    # Tool calls on the working server stay concurrent while the other hangs.
    t0 = time.monotonic()
    results = await asyncio.gather(*(manager.call_tool("slow", {"n": 1}) for _ in range(3)))
    assert time.monotonic() - t0 < 2.5 and results == ["slept 1.0"] * 3
    await asyncio.wait_for(manager.disconnect_server("ok"), 10)
    assert not hanging.done() or time.monotonic() - start < 20
    await asyncio.wait_for(manager.shutdown(timeout=3), 10)  # does not queue behind the hang
    await asyncio.wait_for(hanging, 10)  # the hung connect was bounded, not abandoned
    assert "hang" in manager.last_errors or "hang" not in manager.sessions


async def test_shutdown_cancels_a_holder_that_will_not_exit(monkeypatch):
    @asynccontextmanager
    async def stubborn(params):
        try:
            yield object(), object()
        finally:
            await asyncio.sleep(0.5)  # a slow close

    class Session:
        def __init__(self, r, w): ...
        async def __aenter__(self): return self
        async def __aexit__(self, *e): return False
        async def initialize(self): ...
        async def list_tools(self): return SimpleNamespace(tools=[])
        async def list_prompts(self): return SimpleNamespace(prompts=[])

    monkeypatch.setattr("mcp.client.stdio.stdio_client", stubborn)
    monkeypatch.setattr(mcp_client, "ClientSession", Session)
    manager = McpManager()
    await manager.connect_to_server("a", _cfg("a"))
    start = asyncio.get_running_loop().time()
    await manager.shutdown(timeout=0.1)
    assert asyncio.get_running_loop().time() - start < 1.5
    assert manager.sessions == {} and manager._holders == {}


async def test_a_command_gets_longer_to_start_and_says_when_it_ran_out(monkeypatch):
    """uvx downloads a package on its first start, so a command isn't held to
    the limit for a server that is already running."""
    import sys

    monkeypatch.setattr(mcp_client, "MCP_OP_TIMEOUT_SECONDS", 0.01)
    monkeypatch.setattr(mcp_client, "MCP_COMMAND_START_TIMEOUT_SECONDS", 1.0)
    manager = McpManager()
    silent = McpServerConfig(command=sys.executable, args=["-c", "import time; time.sleep(60)"])
    await asyncio.wait_for(manager.connect_to_server("silent", silent), 20)
    assert manager.last_errors["silent"] == "it did not answer within 1 seconds"
    await asyncio.wait_for(manager.shutdown(timeout=3), 10)
