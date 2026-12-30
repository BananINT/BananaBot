"""
details_card.py — the details card of one reply, as labelled lines.

Discord's "Reply details" menu (platform/discord/cogs/details.py) and the `!info` text command
both show these, so the two say the same thing. What nobody told us is left
out, never shown as 0, and `~` marks our own estimates. Model, persona and tool
names come from backends and people, so they are stripped of anything that
would break the layout or ping someone.
"""
from __future__ import annotations

import re

from bananabot.rendering.helpers import clean_tool_name
from bananabot.interfaces.engine import ReplyDetails

TITLE = "Reply details"
# The most Discord takes in one embed field.
_VALUE_CHARS = 1024
_NAME_CHARS = 200
_TOOLS_SHOWN = 10

# Backends spell these differently; anything not listed is shown as it is.
_STOP_REASONS = {
    reason: words
    for words, reasons in (
        ("finished normally", ("stop", "end_turn", "stop_sequence", "eosfound", "stopstringfound", "completed")),
        ("cut off at the output limit", ("length", "max_tokens", "maxpredictedtokensreached")),
        ("stopped at a tool call", ("tool_calls", "tool_use", "toolcalls", "function_call")),
        ("stopped by the user", ("userstopped",)),
        ("the context window was full", ("contextlengthreached", "model_context_window_exceeded")),
        ("declined or filtered", ("refusal", "content_filter")),
    )
    for reason in reasons
}


def _clean(value: object) -> str:
    text = re.sub(r"[\s`*~|<>\[\]\x00-\x1f]+", " ", str(value or "")).strip()
    if len(text) > _NAME_CHARS:
        text = text[:_NAME_CHARS] + "…"
    return text.replace("@", "@\u200b")


def _count(value: int, estimated: bool = False) -> str:
    return f"{'~' if estimated else ''}{value:,}"


def _seconds(value: float) -> str:
    if value < 0.1:
        return "<0.1s"
    if value < 10:
        return f"{value:.1f}s"
    if round(value) < 60:
        return f"{round(value)}s"
    minutes, rest = divmod(round(value), 60)
    return f"{minutes}m {rest:02}s"


def _model(d: ReplyDetails) -> str:
    asked, served = _clean(d.requested_model), _clean(d.served_model)
    if asked and served and asked != served:
        name = f"asked for {asked}, answered by {served}"
    else:
        name = asked or served
    return " · ".join(filter(None, [name, _clean(d.backend)]))


def _tokens(d: ReplyDetails) -> str:
    parts = []
    if d.output_tokens is not None:
        out = f"{_count(d.output_tokens, d.output_estimated)} out"
        if d.thinking_tokens:
            estimated = d.thinking_estimated or d.output_estimated
            answer = max(d.output_tokens - d.thinking_tokens, 0)
            out += (
                f" = {_count(d.thinking_tokens, d.thinking_estimated)} thinking"
                f" + {_count(answer, estimated)} answer"
            )
        parts.append(out)
    elif d.thinking_tokens:
        parts.append(f"{_count(d.thinking_tokens, d.thinking_estimated)} thinking")
    if d.input_tokens is not None:
        # Each round re-sends the conversation; only the last one is kept.
        prompt = f"{_count(d.input_tokens)} in"
        if (d.rounds or 0) > 1:
            prompt += ", last round"
        if d.cached_tokens is not None:
            prompt += f" ({_count(d.cached_tokens)} cached)"
        parts.append(prompt)
    return " · ".join(parts)


def _speed(d: ReplyDetails) -> str:
    rate = d.tokens_per_second
    if rate is None:
        return ""
    number = f"{rate:.1f}" if rate < 10 else f"{rate:.0f}"
    if d.reported_tps is not None:
        # The backend measured it its own way: claim nothing about what it counts.
        return f"{number} tok/s, as reported by the backend"
    text = f"{'~' if d.output_estimated else ''}{number} tok/s"
    if d.reasoned:
        text += ", thinking included"
    return f"{text}, tools and waiting excluded"


def _time(d: ReplyDetails) -> str:
    # Listed, not added up: over several rounds the first token and the
    # generating overlap the tools.
    tool_seconds = [t["seconds"] for t in d.tools if t.get("seconds") is not None]
    parts = [
        f"{label} {_seconds(value)}"
        for label, value in (
            ("queue", d.queue_seconds),
            ("first token", d.first_token_seconds),
            ("generating", d.generation_seconds),
            ("tools", sum(tool_seconds) if tool_seconds else None),
        )
        if value is not None
    ]
    if d.total_seconds is not None:
        total = f"{_seconds(d.total_seconds)} total"
        return f"{total}; {', '.join(parts)}" if parts else total
    return ", ".join(parts)


def _tools(d: ReplyDetails) -> str:
    """One line per distinct tool, in order of first use."""
    calls: dict[str, list[dict]] = {}
    for tool in d.tools:
        calls.setdefault(clean_tool_name(tool.get("name")), []).append(tool)
    lines = []
    for name, made in list(calls.items())[:_TOOLS_SHOWN]:
        line = f"{name} ×{len(made)}" if len(made) > 1 else name
        seconds = [t["seconds"] for t in made if t.get("seconds") is not None]
        if seconds:
            line += f", {_seconds(sum(seconds))}"
        if failed := sum(1 for t in made if t.get("failed")):
            line += f", {failed} failed"
        lines.append(line)
    if len(calls) > _TOOLS_SHOWN:
        rest = list(calls.values())[_TOOLS_SHOWN:]
        lines.append(f"…and {len(rest)} more tools ({sum(map(len, rest))} calls) not shown.")
    return "\n".join(lines)


def _context(d: ReplyDetails) -> str:
    parts = []
    if d.context_limit:
        parts.append(f"limit {_count(d.context_limit)} tokens")
    if d.dropped_messages:
        plural = "" if d.dropped_messages == 1 else "s"
        parts.append(f"{d.dropped_messages} older message{plural} left out to fit")
    return " · ".join(parts)


def _run(d: ReplyDetails) -> str:
    parts = []
    if d.rounds:
        parts.append(f"{d.rounds} round{'' if d.rounds == 1 else 's'}")
    if d.stop_reason:
        parts.append(_STOP_REASONS.get(d.stop_reason.lower(), f"stopped: {_clean(d.stop_reason)}"))
    parts.append(
        {True: "thinking on", False: "thinking off", None: "thinking: model default"}[d.thinking_enabled]
    )
    if d.temperature is not None:
        parts.append(f"temperature {d.temperature:g}")
    if d.used_vision:
        parts.append("used vision")
    return " · ".join(parts)


def card_lines(d: ReplyDetails) -> list[tuple[str, str]]:
    """(label, value) pairs; a value may run over several lines."""
    persona = _clean(d.persona)
    if persona and d.persona_is_default:
        persona += " (default)"
    lines = (
        ("Model", _model(d)),
        ("Persona", persona),
        ("Note", _clean(d.note)),
        ("Tokens", _tokens(d)),
        ("Speed", _speed(d)),
        ("Time", _time(d)),
        ("Tools", _tools(d)),
        ("Context", _context(d)),
        ("Run", _run(d)),
    )
    return [(label, value[:_VALUE_CHARS]) for label, value in lines if value]


def card_text(d: ReplyDetails) -> str:
    """The card as plain text."""
    lines = [f"ℹ️ {TITLE}"]
    for label, value in card_lines(d):
        lines.append(f"{label}:\n{value}" if "\n" in value else f"{label}: {value}")
    return "\n".join(lines)
