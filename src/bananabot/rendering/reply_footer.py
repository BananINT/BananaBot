from __future__ import annotations

import re
from typing import TYPE_CHECKING

from bananabot.interfaces.reply_metadata import ReplyDetails
from bananabot.pipeline.reply_details import tools_from_events
from bananabot.settings.flags import is_footer_enabled

if TYPE_CHECKING:
    from bananabot.knowledge.persona_manager import Persona


def capability_badges(
    used_vision: bool = False,
    reasoning: str = "",
    tool_events: list | None = None,
) -> str:
    """Emoji badges for capabilities actually engaged by this response; empty
    when there were none."""
    badges = []
    if used_vision:
        badges.append("👁️")
    if reasoning and reasoning.strip():
        badges.append("💭")
    if any(e.get("type") == "call" for e in tool_events or []):
        badges.append("🧰")
    return "".join(badges)


_FOOTER_TOOLS = 3
_FOOTER_TOOL_NAME_CHARS = 30
# A served name that only adds one of these to the requested one is the same
# model: a release date, "latest", a quantisation, a file type.
_VARIANT_SUFFIX = re.compile(
    r"(?:[-@:.](?:\d{4}-\d{2}-\d{2}|\d{4}|\d{6}|\d{8}|latest|i?q\d\w*|gguf))+$", re.IGNORECASE
)


def short_model_name(model: str) -> str:
    """A model id without its provider path or `-GGUF`."""
    name = re.split(r"[/\\]", model.rstrip("/\\"))[-1]
    return re.sub(r"[-.]gguf$", "", name, flags=re.IGNORECASE) or model


def _footer_model(requested: str, served: str | None) -> str:
    if served:
        same = [_VARIANT_SUFFIX.sub("", short_model_name(m)).lower() for m in (requested, served)]
        if same[0] != same[1]:
            return short_model_name(served)
    return short_model_name(requested)


def clean_tool_name(name: object) -> str:
    """A name is whatever the model wrote: keep it from breaking the line, its
    markdown, or pinging anyone."""
    name = re.sub(r"[\s`*~|<>@\[\]\x00-\x1f]+", " ", str(name or "")).strip()
    return name[:_FOOTER_TOOL_NAME_CHARS].rstrip() or "unknown"


def _footer_tools(tools: list[dict]) -> str:
    """`🧰 WebSearch ×3, Bash +1 (1 failed)`: names in order of first use."""
    counts: dict[str, int] = {}
    for tool in tools:
        name = clean_tool_name(tool.get("name"))
        counts[name] = counts.get(name, 0) + 1
    if not counts:
        return ""
    shown = ", ".join(
        f"{name} ×{n}" if n > 1 else name for name, n in list(counts.items())[:_FOOTER_TOOLS]
    )
    if len(counts) > _FOOTER_TOOLS:
        shown += f" +{len(counts) - _FOOTER_TOOLS}"
    failed = sum(1 for tool in tools if tool.get("failed"))
    return f"🧰 {shown} ({failed} failed)" if failed else f"🧰 {shown}"


def is_default_persona(persona: Persona) -> bool:
    from bananabot.knowledge.persona_manager import resolve_persona

    return persona.id == resolve_persona().id


def get_footer_text(
    model: str,
    used_vision: bool = False,
    extra_info: str = "",
    tokens: int | None = None,
    reasoning: str = "",
    tool_events: list | None = None,
    persona: Persona | str | None = None,
    *,
    details: "ReplyDetails | None" = None,
) -> str:
    """One line: model, persona, tools, tokens. Everything else is in the
    details card. `details`, when known, adds what the other arguments can't."""
    if not is_footer_enabled():
        return ""

    thinking = None
    thinking_mark = output_mark = ""
    served = None
    if details is not None:
        served = details.served_model
        tokens = details.output_tokens
        output_mark = "~" if details.output_estimated else ""
        thinking = details.thinking_tokens
        thinking_mark = "~" if details.thinking_estimated else ""
        if details.reasoned:
            reasoning = reasoning or "yes"
    tools = (details.tools if details is not None else []) or tools_from_events(tool_events)

    badges = capability_badges(used_vision, reasoning)
    if not badges and not tools:
        badges = "💬"

    parts = [f"{badges} {_footer_model(model, served)}".lstrip()]
    if persona:
        persona_label = persona.strip() if isinstance(persona, str) else persona.display_label
        if persona_label:
            parts.append(persona_label)
    if tools:
        parts.append(_footer_tools(tools))
    if tokens:
        count = f"{output_mark}{tokens} tok"
        if thinking:
            count += f" (💭 {thinking_mark}{thinking})"
        parts.append(count)
    if extra_info:
        parts.append(extra_info)

    return " • ".join(parts)


FOOTER_DELIMITER = "\u200b\u2060\u200d\u200b"


def get_message_footer(
    model: str,
    used_vision: bool = False,
    extra_info: str = "",
    tokens: int | None = None,
    reasoning: str = "",
    tool_events: list | None = None,
    persona: Persona | str | None = None,
    *,
    details: "ReplyDetails | None" = None,
) -> str:
    text = get_footer_text(
        model, used_vision, extra_info, tokens, reasoning, tool_events, persona, details=details
    )
    return f"\n-# {FOOTER_DELIMITER}{text}" if text else ""
