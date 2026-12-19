"""
bootstrap.py — own the process's one asyncio loop and run the enabled platforms on it.

`run` is everything that is not specific to a chat platform, in order: create
the inference client and connect MCP, start the process-wide services (the
model catalog warm-up, the web admin page, the reminder clock), then register
and start every adapter concurrently; once registered, a
`Commands` adapter is told the neutral commands (`register_commands`) and
answers with the names it serves natively. When a signal arrives, or any
adapter's `start` returns or fails, it winds everything down in reverse: the
web admin, the clock, the adapters, the inference client, the attachment
session, MCP, the message record.

Platforms are named in `ENABLED_ADAPTERS` and built by `ADAPTER_FACTORIES`;
a new platform adds one line there (a callable returning its
`PlatformAdapter`, imported lazily so a platform nobody enabled is never
loaded). Its adapter's `start` runs the platform's client on this loop until it
stops, and its `stop` makes that return.
"""
from __future__ import annotations

import asyncio
import signal
import sys
from typing import Callable, Sequence

from bananabot.log import get_logger
from bananabot.platform import registry
from bananabot.platform.adapter import AdapterStartError, PlatformAdapter

log = get_logger(__name__)

ENABLED_ADAPTERS: tuple[str, ...] = ("discord",)

# The whole cleanup has to fit in Docker's default 10 s stop timeout before
# SIGKILL, so every shutdown step shares one deadline this long (`_Deadline`);
# a step that comes late still gets a small floor to make a try.
SHUTDOWN_BUDGET_SECONDS = 8.0
SHUTDOWN_FLOOR_SECONDS = 0.1

# An adapter's stop, and the wait for its `start` to return, get at most this
# long, so MCP and the message record still have time left in the budget.
ADAPTER_STOP_SECONDS = 4.0

# How often old messages are deleted from the message record even when nothing
# new is recorded.
RECORD_SWEEP_SECONDS = 3600.0



class _Deadline:
    """The time left of the shutdown budget."""

    def __init__(self) -> None:
        self._end = asyncio.get_running_loop().time() + SHUTDOWN_BUDGET_SECONDS

    def left(self) -> float:
        return max(SHUTDOWN_FLOOR_SECONDS, self._end - asyncio.get_running_loop().time())


def _discord() -> PlatformAdapter:
    from bananabot.main import create_discord_adapter

    return create_discord_adapter()


# Platform name -> builder of its adapter. A new platform adds one line.
ADAPTER_FACTORIES: dict[str, Callable[[], PlatformAdapter]] = {
    "discord": _discord,
}


def build_adapters(names: Sequence[str]) -> list[PlatformAdapter]:
    unknown = [n for n in names if n not in ADAPTER_FACTORIES]
    if unknown:
        raise ValueError(
            f"unknown platform(s) {', '.join(map(repr, unknown))}; "
            f"known: {', '.join(sorted(ADAPTER_FACTORIES))}"
        )
    return [ADAPTER_FACTORIES[name]() for name in names]


async def _quietly(what: str, awaitable, *, timeout: float | None = None) -> None:
    """Await one shutdown step, logging instead of raising. With `timeout` a
    step that hangs is cancelled so the rest of the shutdown still runs. It
    runs in *this* task (`asyncio.timeout`, not `wait_for`, which on 3.11 would
    run it in a new one): MCP's anyio cancel scopes must be exited by the task
    that entered them."""
    try:
        async with asyncio.timeout(timeout):
            await awaitable
    except asyncio.CancelledError:
        raise
    except TimeoutError:
        log.error(f"Shutdown: {what} did not finish in {timeout:g} s; abandoned.")
    except Exception as exc:
        log.error(f"Shutdown: {what} failed: {exc}")


async def _abandon_after(what: str, awaitable, timeout: float) -> None:
    """Await one shutdown step for at most `timeout`, but never cancel it: some
    steps (discord.py's `Client.close` awaits a shared closing task) are left
    broken by a cancel. A step that is still running is left to finish on its
    own."""
    task = asyncio.ensure_future(awaitable)
    await asyncio.wait({task}, timeout=timeout)
    if not task.done():
        log.error(f"Shutdown: {what} did not finish in {timeout:g} s; leaving it running.")
        task.add_done_callback(lambda t: t.cancelled() or t.exception())  # mark retrieved
    elif not task.cancelled() and task.exception() is not None:
        log.error(f"Shutdown: {what} failed: {task.exception()}")


async def _sweep_record() -> None:
    """Delete messages past retention, now and then. Runs with recording off
    too: turning it off must not keep what was stored past its retention."""
    from bananabot.platform import record

    while True:
        try:
            removed = await record.sweep()
            if removed:
                log.info(f"Message record: removed {removed} message(s) past retention.")
        except Exception as exc:
            log.debug(f"Message record sweep failed: {exc}")
        await asyncio.sleep(RECORD_SWEEP_SECONDS)


async def _announce_commands(adapter: PlatformAdapter) -> None:
    """Hand a registered `Commands` adapter the neutral commands and record
    which ones it serves natively (the rest stay `!name` text commands). On
    failure nothing is recorded, so the core keeps failing closed."""
    from bananabot.commands import builtin  # noqa: F401 — registers the neutral commands
    from bananabot.commands.spec import registered
    from bananabot.platform.capabilities import Commands

    if not isinstance(adapter, Commands):
        return
    try:
        served = await adapter.register_commands(registered())
        registry.set_native_commands(adapter.name, set(served))
    except Exception as exc:
        log.error(f"Platform {adapter.name}: registering commands failed: {exc}")


async def _start_services(client=None) -> list[asyncio.Task]:
    """The process-wide background work that needs the inference client but no
    platform: the vision-capability report and the model catalog warm-up. They
    use the client current when they run, not the one startup created."""
    from bananabot.engines import engine
    from bananabot.llm_client import llm_client
    from bananabot.model_cache import model_cache

    async def capabilities() -> None:
        await engine.refresh_model_capabilities(llm_client())

    async def prewarm() -> None:
        await model_cache.prewarm(llm_client())

    loop = asyncio.get_running_loop()
    return [
        loop.create_task(capabilities(), name="model-capabilities"),
        loop.create_task(prewarm(), name="model-prewarm"),
    ]


async def run(adapters: Sequence[PlatformAdapter]) -> None:
    """Run `adapters` until a signal, or until any of them stops."""
    from bananabot.engines import engine
    from bananabot.llm_client import llm_client, set_llm_client
    from bananabot.mcp_client import init_mcp
    from bananabot.reminder_scheduler import scheduler

    stop_requested = asyncio.Event()
    loop = asyncio.get_running_loop()
    installed: list[signal.Signals] = []
    runners: dict[asyncio.Task, PlatformAdapter] = {}
    waiter: asyncio.Future | None = None
    failure: BaseException | None = None
    sweeper: asyncio.Task | None = None
    services: list[asyncio.Task] = []
    announcers: list[asyncio.Task] = []
    web_admin = None
    try:
        try:
            loop.add_signal_handler(signal.SIGTERM, stop_requested.set)
            installed.append(signal.SIGTERM)
        except (NotImplementedError, RuntimeError, ValueError):
            pass  # not the main thread / no signal support: Ctrl-C still works
        waiter = asyncio.ensure_future(stop_requested.wait())
        # One long-lived client for the active inference engine (connection
        # pooling). Which engine it is stays inside `engine`.
        client = await engine.create_client()
        set_llm_client(client)
        log.info(f"Initialized inference client: {engine.describe()}")
        await init_mcp()
        services = await _start_services()

        from bananabot.admin.web.host import AdminHost
        from bananabot.admin.web.service import WebAdminService

        web_admin = WebAdminService(AdminHost())
        try:
            await web_admin.start()
        except Exception as exc:  # the page is optional; the bot runs without it
            log.error(f"Web admin failed to start: {exc}")

        # The reminder clock is platform-neutral: it delivers to whichever
        # registered platforms are connected.
        scheduler.start()
        sweeper = asyncio.ensure_future(_sweep_record())

        for adapter in adapters:
            registry.register(adapter)
        for adapter in adapters:
            runners[asyncio.ensure_future(adapter.start())] = adapter
            announcers.append(asyncio.ensure_future(_announce_commands(adapter)))
        if runners:
            done, _ = await asyncio.wait(
                [*runners, waiter], return_when=asyncio.FIRST_COMPLETED
            )
            for task in done:
                if task in runners and not task.cancelled() and task.exception():
                    failure = failure or task.exception()
                elif task in runners:
                    log.info(f"Platform {runners[task].name} stopped.")
    finally:
        if waiter is not None:
            waiter.cancel()
        for sig in installed:
            loop.remove_signal_handler(sig)
        log.info("Shutting down… Cancelling active streams.")
        from bananabot.platform import record
        from bananabot.platform.reply import drain_recordings

        deadline = _Deadline()
        if sweeper is not None:
            sweeper.cancel()
            await asyncio.gather(sweeper, return_exceptions=True)
        for task in (*announcers, *services):
            task.cancel()
        await asyncio.gather(*announcers, *services, return_exceptions=True)
        if web_admin is not None:
            await _quietly("web admin", web_admin.stop(), timeout=deadline.left())
        await _quietly("reminder clock", scheduler.stop(), timeout=deadline.left())
        await _quietly("active streams", _cancel_streams(), timeout=deadline.left())
        # Edits of a streamed reply are written to the record after a delay;
        # write them now, and once more below for anything late.
        await _quietly("pending record writes", drain_recordings(), timeout=deadline.left())
        # One allowance for stopping every adapter and waiting for its start
        # to return, so MCP and the record keep time in the budget.
        adapter_end = asyncio.get_running_loop().time() + min(deadline.left(), ADAPTER_STOP_SECONDS)

        def adapter_left() -> float:
            return max(SHUTDOWN_FLOOR_SECONDS, adapter_end - asyncio.get_running_loop().time())

        for adapter in adapters:
            await _abandon_after(f"stopping {adapter.name}", adapter.stop(), adapter_left())
            registry.unregister(adapter.name)
        if runners:
            # `stop` should make each `start` return; cancel what does not.
            _, hung = await asyncio.wait(runners, timeout=adapter_left())
            for task in hung:
                log.warning(f"Platform {runners[task].name} did not stop; cancelling it.")
                task.cancel()
            for outcome in await asyncio.gather(*runners, return_exceptions=True):
                if isinstance(outcome, Exception) and outcome is not failure:
                    log.error(f"Platform task ended with an error: {outcome!r}")
        # The *current* client: a chat-engine switch replaces it (and closes
        # the old one itself).
        current = llm_client()
        if current is not None:
            await _quietly(
                "inference client", engine.close_client(current), timeout=deadline.left()
            )
            log.info("Closed inference client.")
        set_llm_client(None)
        # The attachment downloader's shared session, closed here rather than
        # left to garbage collection so aiohttp doesn't warn about an
        # unclosed connector on every shutdown.
        from bananabot.attachments import close_session
        from bananabot.mcp_client import mcp_manager

        await _quietly("attachment session", close_session(), timeout=deadline.left())
        left = deadline.left()
        await _quietly("MCP", mcp_manager.shutdown(timeout=left), timeout=left + 0.5)
        # The message record is shared by every platform, so it is closed here
        # and not by any one platform's cog: last, after the final writes, and
        # for good (later writes are dropped, not reopened).
        await _quietly("pending record writes", drain_recordings(), timeout=deadline.left())
        await _quietly("message record", asyncio.to_thread(record.shutdown), timeout=deadline.left())
    if failure is not None:
        raise failure


async def _cancel_streams() -> None:
    from bananabot.generation import active_ops

    for op in list(active_ops.values()):
        if op.stream:
            try:
                await op.stream.cancel()
            except Exception:
                pass


def run_adapters(names: Sequence[str] = ENABLED_ADAPTERS) -> None:
    """Build the named platforms and run them (blocks). An unknown name
    raises `ValueError` before anything starts."""
    adapters = build_adapters(names)
    try:
        asyncio.run(run(adapters))
    except AdapterStartError as exc:
        log.error(str(exc))
        sys.exit(1)
    except KeyboardInterrupt:
        pass


def main() -> None:
    # The overlays of persisted settings and model bindings apply on import.
    from bananabot import model_targets, runtime_settings  # noqa: F401
    from bananabot.engines import engine

    engine.configure()
    run_adapters()
