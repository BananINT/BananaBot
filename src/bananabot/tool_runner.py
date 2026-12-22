"""
tool_runner.py — the one place a model's tool call actually gets executed.

Tools reach us in three shapes and every one of them has to behave the same
way from the caller's point of view:

  - **async functions** (`WebSearch`, `WebFetch`, the knowledge tools) — awaited.
  - **sync functions** (`calculate`, the funny tools) — run in
    a worker thread. Sync tools doing blocking work run off the event loop
    so they never freeze Discord heartbeats or live message streaming.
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
import re
import time
from typing import Any, Callable, Iterable

from bananabot.config import config
from bananabot.log import get_logger
from bananabot.tool_calls import repair_args, unknown_tool

log = get_logger(__name__)


MAX_RESULT_CHARS = 30_000


def result_limit() -> int:
    """The most characters one tool result may hold: a quarter of the context
    window when its size is known (about 4 characters a token), so one long
    file or log can't push the conversation out of a small model's window."""
    from bananabot.model_profiles import context_length

    window = context_length()
    return min(MAX_RESULT_CHARS, max(2_000, window)) if window else MAX_RESULT_CHARS


def clip(text: str, limit: int) -> str:
    """`text` within `limit`, keeping its start and its end (where a log says
    what went wrong and a page says how to continue)."""
    if len(text) <= limit:
        return text
    tail = limit // 3
    head = limit - tail
    return (
        f"{text[:head]}\n[… {len(text) - limit:,} characters left out here: too long to show whole. "
        f"Ask for a smaller part …]\n{text[-tail:]}"
    )


def format_tool_error(name: str, exc: Exception) -> str:
    """Format an exception into an actionable, guidance-rich message for the LLM.

    Rather than dumping bare tracebacks or status codes that induce hallucinations
    or stubborn retry loops, classify the failure mode and provide explicit directives
    on how to proceed without the tool.
    """
    msg = str(exc)
    exc_type = type(exc).__name__
    lower_msg = msg.lower()

    # 1. Connection / Unreachable / Network down
    is_connection = (
        "connection" in exc_type.lower()
        or "connect" in lower_msg
        or "refused" in lower_msg
        or "unreachable" in lower_msg
        or "name or service not known" in lower_msg
        or "getaddrinfo" in lower_msg
        or "nodename nor servname provided" in lower_msg
    )
    if is_connection:
        return (
            f"Tool '{name}' unavailable: The external service is unreachable ({exc}). "
            f"Do NOT retry '{name}' in this turn. Proceed using your existing knowledge, "
            "or explain to the user that the service is temporarily offline."
        )

    # 2. HTTP Status Errors
    status_code = getattr(exc, "status_code", None)
    if status_code is None and hasattr(exc, "response"):
        status_code = getattr(exc.response, "status_code", None)

    if status_code in (401, 403) or "forbidden" in lower_msg or "unauthorized" in lower_msg:
        return (
            f"Tool '{name}' failed: Authentication or permission denied ({exc}). "
            f"Do NOT retry '{name}' with the same arguments. Continue your answer without this tool."
        )

    if status_code == 404 or "not found" in lower_msg:
        return (
            f"Tool '{name}' failed: Target resource not found ({exc}). "
            "Verify your input parameters, or continue without this resource."
        )

    if status_code == 429 or "rate limit" in lower_msg or "too many requests" in lower_msg:
        return (
            f"Tool '{name}' failed: Rate limit exceeded ({exc}). "
            f"Do NOT retry '{name}' in this turn. Complete your response using the context already available."
        )

    if (status_code and status_code >= 500) or "bad gateway" in lower_msg or "internal server error" in lower_msg:
        return (
            f"Tool '{name}' failed: Upstream service error ({exc}). "
            f"Do NOT retry '{name}' in this turn. Continue your answer with available knowledge."
        )

    # 3. Fallback generic failure
    return (
        f"Tool '{name}' encountered an error: {exc}. "
        "Continue formulating your response using the available information."
    )


_EXIT_CODE_NONZERO = re.compile(r"Exit Code:\s*(?!0\b)-?\d+", re.IGNORECASE)


def is_tool_failure(tool_name: str, result: str) -> bool:
    """Determine whether a tool output indicates a failure/error.

    Detects:
    1. Harness-level errors (timeouts, missing tools, unhandled exceptions)
    2. Generic tool error prefixes ('Error:', '[Error]', 'Failed:', '[Failed]')
    3. Sandbox execution failures (non-zero exit codes, [TIMED OUT], unauthorized host attempts)
    """
    if not result:
        return False

    res_stripped = result.strip()
    res_lower = res_stripped.lower()

    # 1. Harness errors: Tool 'name' failed / timed out / not found / error / unavailable
    if (res_stripped.startswith(f"Tool '{tool_name}'") or res_stripped.startswith(f"Tool {tool_name}")) and any(
        ind in res_lower for ind in ("failed", "unavailable", "timed out", "error", "not found")
    ):
        return True

    # 2. Generic error returns
    if res_stripped.startswith(("Error:", "[Error]", "Failed:", "[Failed]")) or re.match(
        r"^(?:error\b[^:\n]{0,100}:|⚠️?\s*MCP Tool Error:)", res_stripped, re.IGNORECASE
    ):
        return True

    # 3. Sandbox failures
    if tool_name in ("Bash", "install_packages") or res_stripped.startswith("[Workspace:"):
        if "[timed out]" in res_lower:
            return True
        if "not authorized" in res_lower:
            return True
        if _EXIT_CODE_NONZERO.search(res_stripped):
            return True

    return False


def is_shell_exit_failure(result: str) -> bool:
    """A sandbox result whose only problem is a non-zero exit status."""
    lowered = result.lower()
    return (
        "[workspace:" in lowered
        and "[timed out]" not in lowered
        and "not authorized" not in lowered
        and _EXIT_CODE_NONZERO.search(result) is not None
    )


async def run_tool(
    tool: Callable | None,
    name: str,
    args: dict[str, Any],
    *,
    timeout: float | None = None,
    offered: Iterable[str] = (),
) -> str:
    """Execute one tool call and return its result as a string, no longer than
    `result_limit`. Arguments that nearly fit are made to (tool_calls.py);
    `offered` names the tools there are, for a call to one there isn't.

    Raises only `asyncio.CancelledError`; every other failure is reported
    back to the model as text.

    Note on cancelling a *sync* tool: Python cannot kill a running thread,
    so cancellation and timeouts stop us **waiting** for it — the thread
    itself runs to completion in the background. That still frees the event
    loop and lets /ftg finish promptly, which is the part that matters.
    """
    if tool is None:
        return unknown_tool(name, offered)

    # TOOL_TIMEOUT_SECONDS is sized for a web fetch, which is what nearly
    # every tool is. A tool that is honestly slower says so by carrying
    # `__tool_timeout__` (generate_image: a diffusion render is minutes, not
    # seconds), and raising the global budget to suit it would leave every
    # hung web request holding its channel for just as long.
    if timeout is None:
        timeout = getattr(tool, "__tool_timeout__", None)
        # A callable reads an admin setting at call time, so a change in
        # the panel applies to the next call without a restart.
        if callable(timeout):
            timeout = timeout()
    budget = float(config.tool_timeout_seconds if timeout is None else timeout)
    started = time.monotonic()

    try:
        args, note, problem = repair_args(tool, args)
        if problem:
            return problem
        if asyncio.iscoroutinefunction(tool):
            call = tool(**args)
        else:
            call = asyncio.to_thread(tool, **args)

        # Its own task, so a tool's context variables stay its own. Not
        # wait_for: on Python 3.11 that drops a cancellation arriving just as
        # the call finishes, and /ftg would then do nothing.
        task = asyncio.ensure_future(call)
        async with asyncio.timeout(budget):
            result = await task
        log.debug(f"Tool {name} completed in {time.monotonic() - started:.1f}s")
        text = clip(str(result), result_limit())
        return f"{text}\n{note}" if note else text

    except asyncio.CancelledError:
        log.info(f"Tool {name} cancelled after {time.monotonic() - started:.1f}s")
        raise
    except asyncio.TimeoutError:
        log.warning(f"Tool {name} exceeded its {budget:.0f}s budget; abandoning it.")
        return (
            f"Tool '{name}' timed out after {budget:.0f}s and was abandoned. "
            f"Do NOT retry '{name}' in this turn. Continue formulating your response without its result."
        )
    except Exception as exc:
        log.warning(f"Tool {name} failed after {time.monotonic() - started:.1f}s: {exc}")
        return format_tool_error(name, exc)
