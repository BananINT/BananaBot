"""Per-generation circuit breakers for failing or repetitive tools.

Only the offending tool is disabled — except for the request-wide budget
(config.max_tool_calls), which catches a model that rotates between tools
without converging: past it, every tool answers with a notice to reply now,
and the engines withdraw tools for the next round. Successful writes invalidate earlier
observations so, for example, compiling again after an edit remains possible.
Unknown tools are treated as potentially mutating: identical *outputs* alone
are evidence of a loop only for known read-only tools.
"""
from __future__ import annotations

from collections import defaultdict, deque
import hashlib
import inspect
import json
import re
from typing import Any, Callable

from bananabot.config import config
from bananabot.tool_runner import is_shell_exit_failure, is_tool_failure


_ALIASES = dict.fromkeys(
    ("reload_image", "read_file", "reload_file", "read_attachment"),
    "recall_attachment",
)
_READ_ONLY = frozenset({
    "recall", "recall_attachment", "recall_history", "search_discord", "read_message",
    "catch_up", "list_reminders",
    "find_member", "find_channel", "find_role", "list_knowledge_collections",
    "web_search", "fetch_webpage", "watch_video", "calculate", "list_music_tracks",
    "sandbox_read_file", "sandbox_list_files", "sandbox_list_workspaces",
})


def canonical_tool_name(name: str) -> str:
    return _ALIASES.get(name, name)


def _fingerprint(value: Any) -> str:
    encoded = json.dumps(value, sort_keys=True, ensure_ascii=False, default=str)
    return hashlib.sha256(encoded.encode()).hexdigest()


class ToolGuard:
    """Request-local state shared by all tools and rounds of one generation."""

    def __init__(self) -> None:
        self.disabled: dict[str, str] = {}
        self._failures: dict[str, int] = defaultdict(int)
        self._failed_call: dict[str, str] = {}
        self._history: dict[str, deque[tuple[str, str]]] = defaultdict(
            lambda: deque(maxlen=9)
        )
        self._last_mutation: tuple[str, str] | None = None
        self.calls = 0
        self.max_calls = max(1, int(config.max_tool_calls))

    @property
    def exhausted(self) -> bool:
        """The request has used its whole tool budget."""
        return self.calls >= self.max_calls

    def notice(self, name: str) -> str | None:
        if self.exhausted:
            return (
                f"[Tool budget for this reply used up ({self.max_calls} calls). No more "
                "tools will run. Write your reply now with what you already have, and say "
                "briefly what you couldn't finish.]"
            )
        reason = self.disabled.get(canonical_tool_name(name))
        if reason is None:
            return None
        return (
            f"[Tool '{name}' {reason} and is disabled for the remainder of this request. "
            "Do not call it again. Continue with another useful approach, "
            "or explain the blocker using the information already available.]"
        )

    def observe(
        self, name: str, args: dict[str, Any], result: str,
        tool: Callable | None = None,
    ) -> str:
        """Record a completed call and append a notice if it trips its breaker."""
        requested_name = name
        name = canonical_tool_name(name)
        if (notice := self.notice(name)) is not None:
            return notice
        self.calls += 1

        # Omitted defaults and JSON key order do not make a new invocation.
        normalized = args
        if tool is not None:
            try:
                bound = inspect.signature(tool).bind(**args)
                bound.apply_defaults()
                normalized = dict(bound.arguments)
            except (TypeError, ValueError):
                pass
        arguments = _fingerprint(normalized)

        if is_tool_failure(requested_name, result) or is_tool_failure(name, result):
            # A non-zero exit is ordinary shell feedback (missing helper, empty
            # grep, wrong path); only the same command failing again is stuck.
            if (
                name == "sandbox_run_bash" and is_shell_exit_failure(result)
                and self._failed_call.get(name) != arguments
            ):
                self._failures[name] = 0
            self._failed_call[name] = arguments
            self._failures[name] += 1
            if self._failures[name] >= 2:
                self.disabled[name] = "has failed twice"
                return f"{result}\n{self.notice(name)}"
            return result
        self._failures[name] = 0

        read_only = name in _READ_ONLY or getattr(tool, "__tool_read_only__", False) is True
        if not read_only:
            mutation = (name, arguments)
            if mutation != self._last_mutation:
                self._history.clear()
                self._failures.clear()
            self._last_mutation = mutation

        # Sandbox envelopes contain timing noise even for identical results.
        content = result
        if name == "sandbox_run_bash":
            content = re.sub(r"Duration: [\d.]+s", "Duration: <elapsed>", content)
        history = self._history[name]
        history.append((arguments, _fingerprint(content)))
        observations = list(history)
        repeated_result = (
            read_only and len(observations) >= 3
            and len({output for _, output in observations[-3:]}) == 1
        )
        cycle = any(
            len(observations) >= period * 3
            and observations[-period:] == observations[-period * 2:-period]
            == observations[-period * 3:-period * 2]
            for period in (1, 2, 3)
        )
        if repeated_result or cycle:
            self.disabled[name] = "has repeated calls or results without progress"
            return f"{result}\n{self.notice(name)}"
        if self.exhausted:
            return f"{result}\n{self.notice(name)}"
        return result
