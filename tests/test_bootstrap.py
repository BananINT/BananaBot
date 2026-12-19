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


async def test_a_hung_adapter_stop_does_not_hang_shutdown(life, monkeypatch):
    log, client = life
    monkeypatch.setattr(bootstrap, "SHUTDOWN_BUDGET_SECONDS", 0.3)

    class Stuck(RunningAdapter):
        async def stop(self):
            self.log.append("stop")
            await asyncio.sleep(60)

    stuck = Stuck(log, "stuck")
    task = asyncio.ensure_future(bootstrap.run([stuck, RunningAdapter(log, "fine")]))
    await asyncio.sleep(0.05)
    stuck.done.set()
    await asyncio.wait_for(task, 5)
    assert log.count("stop") == 2  # the second adapter was still stopped
    assert log.closed == [client] and "mcp_shutdown" in log
    assert registry.adapters() == []


async def test_a_hung_mcp_shutdown_does_not_hang_shutdown(life, monkeypatch):
    from bananabot import mcp_client

    log, _ = life
    monkeypatch.setattr(bootstrap, "SHUTDOWN_BUDGET_SECONDS", 0.3)

    async def stuck():
        await asyncio.sleep(60)

    monkeypatch.setattr(mcp_client.mcp_manager, "shutdown", stuck)
    adapter = RunningAdapter(log)
    adapter.done.set()
    await asyncio.wait_for(bootstrap.run([adapter]), 5)
    assert "close_session" in log


async def test_a_failing_client_creation_leaves_no_signal_handler(life, monkeypatch):
    from bananabot.engines import engine

    log, _ = life
    removed: list = []
    loop = asyncio.get_running_loop()
    real = loop.remove_signal_handler
    monkeypatch.setattr(loop, "remove_signal_handler", lambda sig: (removed.append(sig), real(sig))[1])

    async def boom():
        raise RuntimeError("no client")

    monkeypatch.setattr(engine, "create_client", boom)
    with pytest.raises(RuntimeError, match="no client"):
        await bootstrap.run([RunningAdapter(log)])
    assert removed  # the handler installed first was removed again


async def test_the_message_record_is_closed_by_bootstrap(life, monkeypatch):
    from bananabot.platform import record

    log, _ = life
    monkeypatch.setattr(record, "shutdown", lambda: log.append("record_close"))
    adapter = RunningAdapter(log)
    adapter.done.set()
    await asyncio.wait_for(bootstrap.run([adapter]), 5)
    assert log[-1] == "record_close"


async def test_a_slow_adapter_stop_is_left_running_not_cancelled(life, monkeypatch):
    log, _ = life
    monkeypatch.setattr(bootstrap, "SHUTDOWN_BUDGET_SECONDS", 0.2)
    state = {"cancelled": False, "finished": False}

    class Slow(RunningAdapter):
        async def stop(self):
            self.done.set()
            try:
                await asyncio.sleep(0.6)
            except asyncio.CancelledError:
                state["cancelled"] = True
                raise
            state["finished"] = True

    slow = Slow(log)
    slow.done.set()  # its client is gone, so the run ends and cleans up
    await asyncio.wait_for(bootstrap.run([slow]), 5)
    assert not state["cancelled"]
    await asyncio.sleep(0.7)
    assert state["finished"] and not state["cancelled"]


async def test_hung_steps_share_one_shutdown_budget(life, monkeypatch):
    from bananabot import mcp_client

    log, _ = life
    monkeypatch.setattr(bootstrap, "SHUTDOWN_BUDGET_SECONDS", 0.5)

    async def stuck():
        await asyncio.sleep(60)

    class Stuck(RunningAdapter):
        async def stop(self):
            self.done.set()
            await asyncio.sleep(60)

    monkeypatch.setattr(mcp_client.mcp_manager, "shutdown", stuck)
    loop = asyncio.get_running_loop()
    start = loop.time()
    stuck_adapters = [Stuck(log, "a"), Stuck(log, "b")]
    stuck_adapters[0].done.set()
    task = asyncio.ensure_future(bootstrap.run(stuck_adapters))
    await asyncio.wait_for(task, 5)
    elapsed = loop.time() - start
    # Two hung stops and a hung MCP shutdown: together bounded by one budget
    # (plus the small per-step floors), not one budget each.
    assert elapsed < 0.5 + 1.0
    for t in asyncio.all_tasks():
        if t is not asyncio.current_task() and "Stuck.stop" in repr(t):
            t.cancel()  # the abandoned stops are left running by design


async def test_mcp_shutdown_runs_in_the_task_that_entered_its_cancel_scopes(life, monkeypatch):
    """anyio cancel scopes must be exited by the task that entered them; a
    shutdown step run in another task raised RuntimeError and skipped the rest."""
    import anyio
    from contextlib import AsyncExitStack

    from bananabot import mcp_client
    from bananabot.platform import record

    log, _ = life
    stack = AsyncExitStack()

    async def init_mcp():
        group = anyio.create_task_group()
        await stack.enter_async_context(group)
        group.start_soon(anyio.sleep_forever)

        async def cancel_group():
            group.cancel_scope.cancel()

        stack.push_async_callback(cancel_group)

    async def shutdown():
        await stack.aclose()
        log.append("mcp_shutdown")

    monkeypatch.setattr(mcp_client, "init_mcp", init_mcp)
    monkeypatch.setattr(mcp_client.mcp_manager, "shutdown", shutdown)
    monkeypatch.setattr(record, "shutdown", lambda: log.append("record_close"))
    adapter = RunningAdapter(log)
    adapter.done.set()
    await asyncio.wait_for(bootstrap.run([adapter]), 5)
    assert log[-2:] == ["mcp_shutdown", "record_close"]


async def test_the_record_stays_closed_after_shutdown():
    from fakes import msg
    from bananabot.platform import record

    record.shutdown()
    try:
        await record.record(msg(1, "late"))  # dropped, not reopened
        assert await record.recent(msg(1, "x").conversation.id, 10) == []
        assert record._conn is None
    finally:
        record.reopen()
