"""MCP manager lifecycle against real stdio servers (tests/mcp_servers/):
disconnect racing a connect, reconnects, dead servers, and the shutdown budget."""
from __future__ import annotations

import asyncio
import gc
import os
import signal
import subprocess
import sys
from pathlib import Path

import anyio
import pytest

from bananabot import bootstrap
from bananabot.engines import llm_client
from bananabot.mcp_servers import mcp_client, mcp_config
from bananabot.mcp_servers.mcp_client import McpManager, _is_closed_error
from bananabot.interfaces.tools import McpServerConfig

SERVERS = Path(__file__).parent / "mcp_servers"


def _cfg(name: str) -> McpServerConfig:
    return McpServerConfig.from_dict({"command": sys.executable, "args": [str(SERVERS / name)]})


def _child_pids() -> list[int]:
    out = subprocess.run(["pgrep", "-P", str(os.getpid())], capture_output=True, text=True).stdout
    return [int(p) for p in out.split()]


def _kill(pids: list[int]) -> None:
    for pid in pids:
        try:
            os.kill(pid, signal.SIGKILL)
        except ProcessLookupError:
            pass


async def test_disconnect_during_a_connect_leaves_nothing_behind():
    m = McpManager()
    cfg = _cfg("srv_ok.py")
    try:
        connecting = asyncio.create_task(m.connect_to_server("ok", cfg))
        await asyncio.sleep(0.3)  # in flight, holding the server's lock
        await m.disconnect_server("ok")
        await connecting
        assert not m.sessions and not m.configs and not m.tool_map and not m._holders
        assert "ok" not in m._guidance
    finally:
        await m.shutdown()


async def test_a_connect_in_flight_at_shutdown_publishes_nothing_and_none_start_after():
    m = McpManager()
    cfg = _cfg("srv_ok.py")
    m.configs["ok"] = cfg
    connecting = asyncio.create_task(m.connect_to_server("ok", cfg))
    await asyncio.sleep(0.3)
    await m.shutdown(timeout=5)
    await asyncio.wait_for(connecting, 10)
    assert not m.sessions and not m.tool_map and not m._holders and not m._guidance
    await m.connect_to_server("ok", cfg)  # after shutdown: nothing is started
    assert not m._holders and not m.sessions
    m.reopen()
    try:
        await m.connect_to_server("ok", cfg)
        assert list(m.tool_map) == ["slow"]
    finally:
        await m.shutdown()


async def test_disconnect_prunes_the_server_lock():
    m = McpManager()
    await m.connect_to_server("ok", _cfg("srv_ok.py"))
    assert "ok" in m._locks
    await m.disconnect_server("ok")
    assert "ok" not in m._locks
    await m.shutdown()


async def test_reconnect_does_not_duplicate_tools():
    m = McpManager()
    try:
        await m.connect_to_server("ok", _cfg("srv_ok.py"))
        assert list(m.tool_map) == ["slow"]
        m.sessions.pop("ok")  # a dropped session: the next call reconnects
        assert await m.call_tool("slow", {"n": 0}) == "slept 0.0"
        assert list(m.tool_map) == ["slow"]  # no `ok_slow` copy
    finally:
        await m.shutdown()


def test_closed_errors_are_recognised_by_type():
    assert str(anyio.ClosedResourceError()) == ""
    assert _is_closed_error(anyio.ClosedResourceError())
    assert _is_closed_error(anyio.BrokenResourceError())
    assert _is_closed_error(RuntimeError("Stream is closed"))
    assert not _is_closed_error(ValueError("nope"))
    from mcp import types
    from mcp.shared.exceptions import McpError

    assert _is_closed_error(McpError(types.ErrorData(code=-32000, message="Connection closed")))
    assert not _is_closed_error(McpError(types.ErrorData(code=-32601, message="no such tool")))
    assert _is_closed_error(BaseExceptionGroup("g", [ValueError("x"), anyio.ClosedResourceError()]))
    assert not _is_closed_error(BaseExceptionGroup("g", [ValueError("x")]))


async def test_a_killed_server_is_reconnected_by_the_next_call():
    m = McpManager()
    try:
        await m.connect_to_server("ok", _cfg("srv_ok.py"))
        _kill(_child_pids())
        await asyncio.sleep(0.5)
        # The call that finds the transport closed fails, and discards the session...
        with pytest.raises(Exception) as caught:
            await asyncio.wait_for(m.call_tool("slow", {"n": 0}), 10)
        assert _is_closed_error(caught.value) or "ok" not in m.sessions
        assert "ok" not in m.sessions
        # ...so the next, independent call reconnects.
        assert await asyncio.wait_for(m.call_tool("slow", {"n": 0}), 10) == "slept 0.0"
    finally:
        await m.shutdown()


async def test_a_session_whose_holder_task_ended_is_replaced():
    m = McpManager()
    try:
        await m.connect_to_server("ok", _cfg("srv_ok.py"))
        old = m.sessions["ok"]
        holder = m._holders["ok"]
        holder.stop.set()
        await asyncio.wait({holder.task}, timeout=10)
        assert holder.task.done() and m.sessions["ok"] is old  # nothing noticed yet
        assert await asyncio.wait_for(m.call_tool("slow", {"n": 0}), 10) == "slept 0.0"
        assert m.sessions["ok"] is not old
    finally:
        await m.shutdown()


async def test_a_closed_stream_error_discards_the_session(monkeypatch):
    m = McpManager()
    try:
        await m.connect_to_server("ok", _cfg("srv_ok.py"))

        async def broken(*a, **k):
            raise anyio.ClosedResourceError()

        monkeypatch.setattr(m.sessions["ok"], "call_tool", broken)
        with pytest.raises(anyio.ClosedResourceError):
            await m.call_tool("slow", {"n": 0})
        assert "ok" not in m.sessions
    finally:
        await m.shutdown()


async def test_a_cancelled_connect_does_not_leave_an_unretrieved_exception(monkeypatch):
    m = McpManager()
    m.configs["x"] = McpServerConfig(command="x")
    seen: list[dict] = []
    asyncio.get_running_loop().set_exception_handler(lambda loop, ctx: seen.append(ctx))
    holder: dict = {}

    async def fake_hold(name, config, ready, stop):
        ready.set_exception(ConnectionError("boom"))
        holder["task"].cancel()  # the connect is cancelled before it reads the outcome

    monkeypatch.setattr(m, "_hold", fake_hold)

    async def connect():
        async with m._locked("x"):
            await m._establish_connection("x")

    holder["task"] = asyncio.ensure_future(connect())
    with pytest.raises(asyncio.CancelledError):
        await holder["task"]
    gc.collect()
    await asyncio.sleep(0)
    assert not [c for c in seen if "never retrieved" in c.get("message", "")]


async def test_shutdown_stays_inside_its_timeout_with_a_stubborn_server():
    m = McpManager()
    await m.connect_to_server("stub", _cfg("srv_stubborn.py"))
    pids = _child_pids()
    loop = asyncio.get_running_loop()
    try:
        start = loop.time()
        await m.shutdown(timeout=1.2)
        assert loop.time() - start < 1.2 + 0.25  # the straggler wait is inside the timeout
        assert not m.sessions and not m._holders
    finally:
        _kill(pids)


async def test_a_hung_adapter_and_a_stubborn_mcp_server_keep_the_shutdown_in_budget(monkeypatch):
    """Whole shutdown within the budget, and the message record is still closed."""
    from bananabot.pipeline import attachments
    from bananabot.reminders import reminder_scheduler
    from bananabot.admin.web.service import WebAdminService
    from bananabot.engines import engine
    from bananabot.platform import record
    from fakes import NoHistoryAdapter

    monkeypatch.setattr(bootstrap, "SHUTDOWN_BUDGET_SECONDS", 4.0)
    monkeypatch.setattr(bootstrap, "ADAPTER_STOP_SECONDS", 1.0)
    order: list[str] = []

    async def create_client():
        return object()

    async def close_client(c):
        order.append("close_client")

    async def noop(*a, **k):
        return None

    async def start_services(client_=None):
        return []

    class Stuck(NoHistoryAdapter):
        name = "stuck"

        async def start(self):
            await asyncio.sleep(60)

        async def stop(self):
            await asyncio.sleep(60)

    real = McpManager()
    await real.connect_to_server("stub", _cfg("srv_stubborn.py"))
    pids = _child_pids()
    monkeypatch.setattr(mcp_client, "mcp_manager", real)
    monkeypatch.setattr(mcp_config, "init_mcp", noop)
    monkeypatch.setattr(bootstrap, "_start_services", start_services)
    monkeypatch.setattr(WebAdminService, "start", noop)
    monkeypatch.setattr(WebAdminService, "stop", noop)
    monkeypatch.setattr(engine, "create_client", create_client)
    monkeypatch.setattr(engine, "close_client", close_client)
    monkeypatch.setattr(attachments, "close_session", noop)
    monkeypatch.setattr(reminder_scheduler.scheduler, "start", lambda: None)
    monkeypatch.setattr(reminder_scheduler.scheduler, "stop", noop)
    monkeypatch.setattr(record, "shutdown", lambda: order.append("record_shutdown"))
    llm_client.set_llm_client(None)

    loop = asyncio.get_running_loop()
    task = asyncio.ensure_future(bootstrap.run([Stuck()]))
    await asyncio.sleep(0.2)
    start = loop.time()
    task.cancel()
    try:
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(task, 10)
        assert loop.time() - start < 4.0 + 0.3
        assert order[-1] == "record_shutdown"  # still ran, last
        assert not real._holders
    finally:
        _kill(pids)
        for t in asyncio.all_tasks():
            if t is not asyncio.current_task() and "Stuck" in repr(t):
                t.cancel()
        llm_client.set_llm_client(None)
