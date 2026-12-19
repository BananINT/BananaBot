"""
bootstrap.py — own the process's one asyncio loop and run the enabled platforms on it.

`run` is everything that is not specific to a chat platform, in order: create
the inference client and connect MCP, start the reminder clock, then register
and start every adapter concurrently. When a signal arrives, or any adapter's
`start` returns or fails, it winds everything down in reverse: the clock,
the adapters, the inference client, the attachment session, MCP.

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

# How long an adapter gets to return from `start` after `stop`. The whole
# cleanup has to fit in Docker's default 10 s stop timeout before SIGKILL.
SHUTDOWN_GRACE_SECONDS = 5.0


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


async def _quietly(what: str, awaitable) -> None:
    try:
        await awaitable
    except asyncio.CancelledError:
        raise
    except Exception as exc:
        log.error(f"Shutdown: {what} failed: {exc}")


async def run(adapters: Sequence[PlatformAdapter]) -> None:
    """Run `adapters` until a signal, or until any of them stops."""
    from bananabot.engines import engine
    from bananabot.llm_client import llm_client, set_llm_client
    from bananabot.mcp_client import init_mcp
    from bananabot.reminder_scheduler import scheduler

    stop_requested = asyncio.Event()
    loop = asyncio.get_running_loop()
    installed: list[signal.Signals] = []
    try:
        loop.add_signal_handler(signal.SIGTERM, stop_requested.set)
        installed.append(signal.SIGTERM)
    except (NotImplementedError, RuntimeError, ValueError):
        pass  # not the main thread / no signal support: Ctrl-C still works

    runners: dict[asyncio.Task, PlatformAdapter] = {}
    waiter = asyncio.ensure_future(stop_requested.wait())
    failure: BaseException | None = None
    # One long-lived client for the active inference engine (connection
    # pooling). Which engine it is stays inside `engine`.
    client = await engine.create_client()
    try:
        set_llm_client(client)
        log.info(f"Initialized inference client: {engine.describe()}")
        await init_mcp()

        # The reminder clock is platform-neutral: it delivers to whichever
        # registered platforms are connected.
        scheduler.start()

        for adapter in adapters:
            registry.register(adapter)
        for adapter in adapters:
            runners[asyncio.ensure_future(adapter.start())] = adapter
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
        waiter.cancel()
        for sig in installed:
            loop.remove_signal_handler(sig)
        log.info("Shutting down… Cancelling active streams.")
        await _quietly("reminder clock", scheduler.stop())
        await _quietly("active streams", _cancel_streams())
        for adapter in adapters:
            await _quietly(f"stopping {adapter.name}", adapter.stop())
            registry.unregister(adapter.name)
        if runners:
            # `stop` should make each `start` return; cancel what does not.
            _, hung = await asyncio.wait(runners, timeout=SHUTDOWN_GRACE_SECONDS)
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
            await _quietly("inference client", engine.close_client(current))
            log.info("Closed inference client.")
        set_llm_client(None)
        # The attachment downloader's shared session, closed here rather than
        # left to garbage collection so aiohttp doesn't warn about an
        # unclosed connector on every shutdown.
        from bananabot.attachments import close_session
        from bananabot.mcp_client import mcp_manager

        await _quietly("attachment session", close_session())
        await _quietly("MCP", mcp_manager.shutdown())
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
