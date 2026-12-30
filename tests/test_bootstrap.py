"""bootstrap.run: the neutral startup and shutdown, with a fake adapter and no Discord."""
from __future__ import annotations

import asyncio

import pytest

from bananabot import bootstrap
from bananabot.engines import llm_client
from bananabot.platform import registry
from bananabot.interfaces.adapter import AdapterNeedsSetup, AdapterStartError
from bananabot.interfaces.platform_spec import PlatformSpec
from fakes import NoHistoryAdapter

_real_start_services = bootstrap._start_services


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
def web_up(monkeypatch):
    """The web admin page is enabled (and `life` started it): a platform
    ending does not end the process."""
    from bananabot.admin import web_settings

    monkeypatch.setattr(web_settings, "is_enabled", lambda: True)


@pytest.fixture
def life(monkeypatch):
    """The process-wide pieces `run` owns, replaced by recorders."""
    from bananabot.pipeline import attachments
    from bananabot.mcp_servers import mcp_client, mcp_config
    from bananabot.reminders import reminder_scheduler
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

    async def mcp_shutdown(timeout=None):
        log.append("mcp_shutdown")

    async def close_session():
        log.append("close_session")

    async def scheduler_stop():
        log.append("scheduler_stop")

    async def start_services(client_=None):
        log.append("services_start")
        started = asyncio.ensure_future(asyncio.sleep(3600))  # stands for the background tasks
        log.services = started  # type: ignore[attr-defined]
        return [started]

    async def web_start(self):
        log.append("web_start")

    async def web_stop(self):
        log.append("web_stop")

    from bananabot.admin.web.service import WebAdminService

    monkeypatch.setattr(bootstrap, "_start_services", start_services)
    monkeypatch.setattr(WebAdminService, "start", web_start)
    monkeypatch.setattr(WebAdminService, "stop", web_stop)
    monkeypatch.setattr(engine, "create_client", create_client)
    monkeypatch.setattr(engine, "close_client", close_client)
    monkeypatch.setattr(mcp_config, "init_mcp", init_mcp)
    monkeypatch.setattr(mcp_client.mcp_manager, "shutdown", mcp_shutdown)
    monkeypatch.setattr(attachments, "close_session", close_session)
    monkeypatch.setattr(reminder_scheduler.scheduler, "start", lambda: log.append("scheduler_start"))
    monkeypatch.setattr(reminder_scheduler.scheduler, "stop", scheduler_stop)
    # Most tests below end the run by ending the adapter; that only works when
    # the admin page is not left serving (see `web_up`).
    from bananabot.admin import web_settings

    monkeypatch.setattr(web_settings, "is_enabled", lambda: False)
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
    assert log[:6] == [
        "create_client", "init_mcp", "services_start", "web_start", "scheduler_start", "start",
    ]
    services = log.services  # type: ignore[attr-defined]
    assert not services.done()

    task.cancel()  # what Ctrl-C does to the main task
    with pytest.raises(asyncio.CancelledError):
        await task
    assert services.cancelled()  # the background services end with the process
    assert log[6:] == [
        "web_stop", "scheduler_stop", "stop", "start returned", "close_client", "close_session", "mcp_shutdown",
    ]
    assert llm_client.llm_client() is None
    assert registry.adapter_for("fake") is None


async def test_one_adapter_exiting_does_not_stop_the_rest(life, web_up):
    log, _ = life
    quits = RunningAdapter(log, "quits")
    stays = RunningAdapter(log, "stays")
    quits.done.set()  # its client is already gone
    task = asyncio.ensure_future(bootstrap.run([quits, stays]))
    await asyncio.sleep(0.1)
    assert not task.done()  # the other platform (and the web admin) keep running
    assert registry.adapter_for("stays") is stays and registry.adapter_for("quits") is None
    state = registry.platform_state("quits")
    assert state is not None and state.kind == "stopped"
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert log.count("stop") == 2 and "scheduler_stop" in log and "close_client" in log
    assert registry.adapters() == []


async def test_a_platform_that_fails_to_start_leaves_the_others_and_the_web_admin_up(life, web_up):
    log, _ = life

    class Broken(RunningAdapter):
        async def start(self):
            raise AdapterStartError("bad token")

    class NeedsSetup(RunningAdapter):
        async def start(self):
            raise AdapterNeedsSetup("No token configured")

    fine = RunningAdapter(log, "fine")
    task = asyncio.ensure_future(bootstrap.run([Broken(log, "broken"), NeedsSetup(log, "needs"), fine]))
    await asyncio.sleep(0.1)
    assert not task.done()
    assert registry.platform_state("broken") == ("failed", "bad token")
    assert registry.platform_state("needs") == ("needs_setup", "No token configured")
    assert registry.adapter_for("fine") is fine
    assert "web_stop" not in log
    fine.done.set()  # the last platform ends; the page stays up on its own
    await asyncio.sleep(0.1)
    assert not task.done()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert log[-3:] == ["close_client", "close_session", "mcp_shutdown"]


async def test_a_missing_token_keeps_the_web_admin_up_and_exits_cleanly_on_a_signal(life, web_up, monkeypatch):
    log, _ = life
    from bananabot.platform.discord.adapter import DiscordAdapter

    class Client:
        async def start(self, token): raise AssertionError("must not connect")
        async def close(self): ...
        def is_closed(self): return True

    task = asyncio.ensure_future(bootstrap.run([DiscordAdapter(Client())]))  # type: ignore[arg-type]
    await asyncio.sleep(0.1)
    assert not task.done() and "web_start" in log and "web_stop" not in log
    state = registry.platform_state("discord")
    assert state.kind == "needs_setup" and "Social page" in state.reason
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task


async def test_all_platforms_failed_and_no_web_admin_exits_with_the_error(life, monkeypatch):
    from bananabot.admin import web_settings

    log, _ = life
    monkeypatch.setattr(web_settings, "is_enabled", lambda: False)

    class Broken(RunningAdapter):
        async def start(self):
            raise AdapterStartError("bad token")

    with pytest.raises(AdapterStartError, match="bad token"):
        await asyncio.wait_for(bootstrap.run([Broken(log, "a"), Broken(log, "b")]), 5)
    assert log[-3:] == ["close_client", "close_session", "mcp_shutdown"]
    assert llm_client.llm_client() is None


async def test_all_platforms_failed_and_web_admin_failed_to_start_exits(life, monkeypatch):
    from bananabot.admin.web.service import WebAdminService

    log, _ = life

    async def web_fail(self):
        raise OSError("port in use")

    monkeypatch.setattr(WebAdminService, "start", web_fail)

    class Broken(RunningAdapter):
        async def start(self):
            raise AdapterStartError("bad token")

    with pytest.raises(AdapterStartError):
        await asyncio.wait_for(bootstrap.run([Broken(log)]), 5)


def test_unknown_platform_names_raise_a_clear_error():
    with pytest.raises(ValueError, match="unknown platform.*'nope'.*known: discord"):
        bootstrap.build_adapters(["discord", "nope"])


def test_run_adapters_builds_from_the_factory_table(monkeypatch, life):
    log, _ = life
    adapter = RunningAdapter(log)
    adapter.done.set()
    from bananabot.platform import catalog

    monkeypatch.setitem(
        catalog.specs(), "fake", PlatformSpec("fake", "Fake", lambda: adapter)
    )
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
    from bananabot.mcp_servers import mcp_config

    log, client = life

    async def boom():
        raise RuntimeError("mcp down")

    monkeypatch.setattr(mcp_config, "init_mcp", boom)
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
    fine = RunningAdapter(log, "fine")
    task = asyncio.ensure_future(bootstrap.run([stuck, fine]))
    await asyncio.sleep(0.05)
    stuck.done.set()
    fine.done.set()  # every platform ended: with no page to keep up, the run ends
    await asyncio.wait_for(task, 5)
    assert log.count("stop") == 2  # the second adapter was still stopped
    assert log.closed == [client] and "mcp_shutdown" in log
    assert registry.adapters() == []


async def test_a_hung_mcp_shutdown_does_not_hang_shutdown(life, monkeypatch):
    from bananabot.mcp_servers import mcp_client

    log, _ = life
    monkeypatch.setattr(bootstrap, "SHUTDOWN_BUDGET_SECONDS", 0.3)

    async def stuck(timeout=None):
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
    from bananabot.mcp_servers import mcp_client

    log, _ = life
    monkeypatch.setattr(bootstrap, "SHUTDOWN_BUDGET_SECONDS", 0.5)

    async def stuck(timeout=None):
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
    stuck_adapters[1].done.set()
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

    from bananabot.mcp_servers import mcp_client, mcp_config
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

    async def shutdown(timeout=None):
        await stack.aclose()
        log.append("mcp_shutdown")

    monkeypatch.setattr(mcp_config, "init_mcp", init_mcp)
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


# ── process-wide services, commands, and the adapter stop cap ─────────────────

async def test_services_start_with_the_client_and_stop_without_discord(life, monkeypatch):
    """The capability report and catalog warm-up are bootstrap's: started with
    the process's client, cancelled at shutdown, and no Discord bot involved."""
    from bananabot.engines import engine
    from bananabot.models.model_cache import model_cache

    log, client = life
    seen: dict = {}
    gate = asyncio.Event()

    async def refresh(c):
        seen["refresh"] = c
        await gate.wait()  # still running when shutdown arrives

    async def prewarm(c):
        seen["prewarm"] = c

    monkeypatch.setattr(engine, "refresh_model_capabilities", refresh)
    monkeypatch.setattr(model_cache, "prewarm", prewarm)
    monkeypatch.setattr(bootstrap, "_start_services", _real_start_services)  # the fixture stubs it
    adapter = RunningAdapter(log)
    task = asyncio.ensure_future(bootstrap.run([adapter]))
    for _ in range(50):
        await asyncio.sleep(0)
        if "prewarm" in seen:
            break
    assert seen == {"refresh": client, "prewarm": client}  # read from llm_client() when they ran
    adapter.done.set()
    await asyncio.wait_for(task, 5)
    leftovers = [t for t in asyncio.all_tasks() if t.get_name() in ("model-capabilities", "model-prewarm")]
    assert all(t.done() for t in leftovers)


async def test_a_commands_adapter_is_told_the_commands_at_registration(life):
    from bananabot.commands.spec import registered

    log, _ = life

    class Commanded(RunningAdapter):
        async def register_commands(self, specs):
            self.log.append("register_commands")
            self.offered = [s.name for s in specs]
            return {"ftg"}

    adapter = Commanded(log)
    task = asyncio.ensure_future(bootstrap.run([adapter]))
    for _ in range(50):
        await asyncio.sleep(0.02)
        if "register_commands" in log:
            break
    assert log.count("register_commands") == 1
    assert set(adapter.offered) == {s.name for s in registered()}
    assert registry.native_commands(adapter) == frozenset({"ftg"})
    adapter.done.set()
    await asyncio.wait_for(task, 5)
    assert registry.native_commands(adapter) is None  # forgotten with the adapter


async def test_a_commands_adapter_whose_registration_fails_stays_failed_closed(life):
    log, _ = life

    class Broken(RunningAdapter):
        async def register_commands(self, specs):
            raise RuntimeError("no")

    adapter = Broken(log)
    task = asyncio.ensure_future(bootstrap.run([adapter]))
    await asyncio.sleep(0.2)
    assert registry.native_commands(adapter) is None
    adapter.done.set()
    await asyncio.wait_for(task, 5)


async def test_adapter_stop_is_capped_so_mcp_and_the_record_keep_their_time(life, monkeypatch):
    log, _ = life
    monkeypatch.setattr(bootstrap, "ADAPTER_STOP_SECONDS", 0.2)

    class Stuck(RunningAdapter):
        async def stop(self):
            await asyncio.sleep(60)

    stuck = Stuck(log)
    stuck.done.set()
    loop = asyncio.get_running_loop()
    start = loop.time()
    await asyncio.wait_for(bootstrap.run([stuck]), 5)
    assert loop.time() - start < 2.0  # not the whole 8 s budget
    assert "close_client" in log and "mcp_shutdown" in log
    for t in asyncio.all_tasks():
        if t is not asyncio.current_task() and "Stuck.stop" in repr(t):
            t.cancel()


async def test_an_unexpected_start_error_exits_even_with_the_web_admin_up(life, web_up):
    """A transient failure (a network error at login) must end the process so
    the restart policy retries; only errors an operator fixes keep it up."""
    log, _ = life

    class Flaky(RunningAdapter):
        async def start(self):
            raise OSError("connection refused")

    with pytest.raises(OSError, match="connection refused"):
        await asyncio.wait_for(bootstrap.run([Flaky(log)]), 5)
    assert registry.platform_state("fake").kind == "failed"
    assert log[-3:] == ["close_client", "close_session", "mcp_shutdown"]


async def test_an_operator_error_keeps_the_process_up_until_a_signal(life, web_up):
    log, _ = life

    class Rejected(RunningAdapter):
        async def start(self):
            raise AdapterStartError("rejected")

    task = asyncio.ensure_future(bootstrap.run([Rejected(log)]))
    await asyncio.sleep(0.1)
    assert not task.done()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task


async def test_a_transient_failure_among_operator_errors_still_exits(life, web_up):
    log, _ = life

    class Rejected(RunningAdapter):
        async def start(self):
            raise AdapterStartError("rejected")

    class Flaky(RunningAdapter):
        async def start(self):
            raise OSError("down")

    with pytest.raises(OSError):
        await asyncio.wait_for(bootstrap.run([Rejected(log, "a"), Flaky(log, "b")]), 5)


def test_a_factory_that_raises_does_not_stop_the_other_platforms(monkeypatch):
    from bananabot.platform import catalog

    good = object()

    def boom():
        raise RuntimeError("cannot build")

    monkeypatch.setitem(catalog.specs(), "bad", PlatformSpec("bad", "Bad", boom))
    monkeypatch.setitem(catalog.specs(), "good", PlatformSpec("good", "Good", lambda: good))
    assert bootstrap.build_adapters(["bad", "good"]) == [good]
    state = registry.platform_state("bad")
    assert state.kind == "failed" and "cannot build" in state.reason


async def test_with_no_adapter_built_the_web_admin_stays_up_or_the_run_fails(life, web_up, monkeypatch):
    from bananabot.admin import web_settings

    log, _ = life
    registry.set_state("bad", "failed", "cannot build")
    task = asyncio.ensure_future(bootstrap.run([]))
    await asyncio.sleep(0.1)
    assert not task.done()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    monkeypatch.setattr(web_settings, "is_enabled", lambda: False)
    with pytest.raises(AdapterStartError):
        await asyncio.wait_for(bootstrap.run([]), 5)
