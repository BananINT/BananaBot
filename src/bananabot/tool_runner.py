"""
tool_runner.py — the one place a model's tool call actually gets executed.

Tools reach us in three shapes and every one of them has to behave the same
way from the caller's point of view:

  - **async functions** (`fetch_webpage`, the knowledge tools) — awaited.
  - **sync functions** (`web_search`, `calculate`, the funny tools) — run in
    a worker thread. `web_search` in particular does blocking network I/O;
    calling it inline would freeze the entire bot for its duration — the
    Discord heartbeat, every other channel's generation, and all live
    message edits — because there is only one event loop.
  - **MCP tools** (`mcp_client.wrap_mcp_tool`) — async wrappers over a
    session, so they take the async path.

And three things must hold regardless of shape:

  - **Cancellation propagates.** `/ftg` cancels the generation task; that
    has to abort the tool it's currently waiting on, not be swallowed into
    an error string the model then reasons about. `asyncio.CancelledError`
    is a BaseException, so a bare `except Exception` already lets it
    through — this module keeps it that way deliberately.
  - **A hung tool cannot hang the generation.** Nothing else bounds tool
    execution: the engine's idle timeout only covers reading from the model,
    so without a budget here a tool that never returns holds the channel
    lock forever.
  - **A failing tool is not a failing generation.** Exceptions come back as
    text for the model to read and react to.
"""
from __future__ import annotations

import asyncio
import time
from typing import Any, Callable

from bananabot.config import config
from bananabot.log import get_logger

log = get_logger(__name__)


async def run_tool(
    tool: Callable | None,
    name: str,
    args: dict[str, Any],
    *,
    timeout: float | None = None,
) -> str:
    """Execute one tool call and return its result as a string.

    Raises only `asyncio.CancelledError`; every other failure is reported
    back to the model as text.

    Note on cancelling a *sync* tool: Python cannot kill a running thread,
    so cancellation and timeouts stop us **waiting** for it — the thread
    itself runs to completion in the background. That still frees the event
    loop and lets /ftg finish promptly, which is the part that matters.
    """
    if tool is None:
        return f"Tool {name} not found."

    # TOOL_TIMEOUT_SECONDS is sized for a web fetch, which is what nearly
    # every tool is. A tool that is honestly slower says so by carrying
    # `__tool_timeout__` (generate_image: a diffusion render is minutes, not
    # seconds), and raising the global budget to suit it would leave every
    # hung web request holding its channel for just as long.
    if timeout is None:
        timeout = getattr(tool, "__tool_timeout__", None)
    budget = float(config.tool_timeout_seconds if timeout is None else timeout)
    started = time.monotonic()

    try:
        if asyncio.iscoroutinefunction(tool):
            call = tool(**args)
        else:
            call = asyncio.to_thread(tool, **args)

        result = await asyncio.wait_for(call, timeout=budget)
        log.debug(f"Tool {name} completed in {time.monotonic() - started:.1f}s")
        return str(result)

    except asyncio.CancelledError:
        log.info(f"Tool {name} cancelled after {time.monotonic() - started:.1f}s")
        raise
    except asyncio.TimeoutError:
        log.warning(f"Tool {name} exceeded its {budget:.0f}s budget; abandoning it.")
        return (
            f"Error: tool {name} timed out after {budget:.0f}s and was abandoned. "
            "Continue without its result, or try a different approach."
        )
    except Exception as exc:
        log.warning(f"Tool {name} failed after {time.monotonic() - started:.1f}s: {exc}")
        return f"Error executing tool {name}: {exc}"
