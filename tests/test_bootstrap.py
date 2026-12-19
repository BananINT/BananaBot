"""bootstrap.run: the neutral startup and shutdown, with a fake adapter and no Discord."""
from __future__ import annotations

import asyncio

import pytest

from bananabot import bootstrap, llm_client
from bananabot.platform import registry
from bananabot.platform.adapter import AdapterStartError
from fakes import NoHistoryAdapter


class RunningAdapter(NoHistoryAdapter):
    """`start` serves until `stop` is called, like a real platform client."""

    def __init__(self, log: list[str], name: str = "fake") -> None:
        super().__init__()
        self.name = name
        self.log = log
        self.done = asyncio.Event()

    async def start(self):
        self.log.append("start")
        await self.done.wait()
        self.log.append("start returned")

    async def stop(self):
        self.log.append("stop")
        self.done.set()


@pytest.fixture
def life(monkeypatch):
    """The process-wide pieces `run` owns, replaced by recorders."""
    from bananabot import attachments, mcp_client, reminder_scheduler
    from bananabot.engines import engine

    class Log(list):
        closed: list

    log = Log()
    client = object()
    closed: list = []

    async def create_client():
        log.append("create_client")
        return client

    async def close_client(c):
        closed.append(c)
        log.append("close_client")

    async def init_mcp():
        log.append("init_mcp")

    async def mcp_shutdown():
        log.append("mcp_shutdown")

    async def close_session():
        log.append("close_session")

    async def scheduler_stop():
        log.append("scheduler_stop")

    monkeypatch.setattr(engine, "create_client", create_client)
    monkeypatch.setattr(engine, "close_client", close_client)
    monkeypatch.setattr(mcp_client, "init_mcp", init_mcp)
    monkeypatch.setattr(mcp_client.mcp_manager, "shutdown", mcp_shutdown)
    monkeypatch.setattr(attachments, "close_session", close_session)
    monkeypatch.setattr(reminder_scheduler.scheduler, "start", lambda: log.append("scheduler_start"))
    monkeypatch.setattr(reminder_scheduler.scheduler, "stop", scheduler_stop)
    llm_client.set_llm_client(None)
    log.closed = closed  # type: ignore[attr-defined]
    yield log, client
    llm_client.set_llm_client(None)


async def test_run_starts_everything_and_stops_it_in_order(life):
    log, client = life
    adapter = RunningAdapter(log)
    task = asyncio.ensure_future(bootstrap.run([adapter]))
    for _ in range(50):
        await asyncio.sleep(0)
        if "start" in log:
            break
    assert llm_client.llm_client() is client
    assert registry.adapter_for("fake") is adapter
    assert log[:4] == ["create_client", "init_mcp", "scheduler_start", "start"]

    task.cancel()  # what Ctrl-C does to the main task
    with pytest.raises(asyncio.CancelledError):
        await task
    assert log[4:] == [
        "scheduler_stop", "stop", "start returned", "close_client", "close_session", "mcp_shutdown",
    ]
    assert llm_client.llm_client() is None
    assert registry.adapter_for("fake") is None


async def test_one_adapter_exiting_stops_the_rest(life):
    log, _ = life
    quits = RunningAdapter(log, "quits")
    stays = RunningAdapter(log, "stays")
    quits.done.set()  # its client is already gone
    await asyncio.wait_for(bootstrap.run([quits, stays]), 5)
    assert "stop" in log and log.count("stop") == 2
    assert "scheduler_stop" in log and "close_client" in log
    assert registry.adapters() == []


async def test_an_adapter_that_fails_to_start_still_shuts_everything_down(life):
    log, _ = life

    class Broken(RunningAdapter):
        async def start(self):
            raise AdapterStartError("bad token")

    with pytest.raises(AdapterStartError, match="bad token"):
        await asyncio.wait_for(bootstrap.run([Broken(log)]), 5)
    assert log[-3:] == ["close_client", "close_session", "mcp_shutdown"]
    assert llm_client.llm_client() is None


def test_unknown_platform_names_raise_a_clear_error():
    with pytest.raises(ValueError, match="unknown platform.*'nope'.*known: discord"):
        bootstrap.build_adapters(["discord", "nope"])


def test_run_adapters_builds_from_the_factory_table(monkeypatch, life):
    log, _ = life
    adapter = RunningAdapter(log)
    adapter.done.set()
    monkeypatch.setitem(bootstrap.ADAPTER_FACTORIES, "fake", lambda: adapter)
    bootstrap.run_adapters(("fake",))
    assert "start returned" in log and "close_client" in log


async def test_the_client_closed_is_the_current_one_after_an_engine_switch(life):
    log, client = life
    adapter = RunningAdapter(log)
    task = asyncio.ensure_future(bootstrap.run([adapter]))
    for _ in range(50):
        await asyncio.sleep(0)
        if "start" in log:
            break
    replacement = object()
    llm_client.set_llm_client(replacement)  # model_targets swaps (and closes the old one)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert log.closed == [replacement]


async def test_a_failing_init_still_closes_the_client_and_mcp(life, monkeypatch):
    from bananabot import mcp_client

    log, client = life

    async def boom():
        raise RuntimeError("mcp down")

    monkeypatch.setattr(mcp_client, "init_mcp", boom)
    with pytest.raises(RuntimeError, match="mcp down"):
        await bootstrap.run([RunningAdapter(log)])
    assert log.closed == [client]
    assert "mcp_shutdown" in log and "start" not in log
    assert llm_client.llm_client() is None
