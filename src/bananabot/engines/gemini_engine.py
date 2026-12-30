"""
Gemini's OpenAI-compatibility endpoint.

A thin subclass of OpenAIEngine: Gemini speaks the OpenAI chat-completions
wire format closely enough that nothing here needs its own client, streaming
loop — see openai_engine.py for all of that. The one real
difference is `thought_signature`.

Gemini 2.5/3 thinking models sign every function-call part with an opaque
`extra_content.google.thought_signature` — not part of the OpenAI schema, so
the base class never looks for it — and reject the *next* turn's replayed
tool call if that signature isn't echoed back unchanged:
https://ai.google.dev/gemini-api/docs/thinking#signatures

The hooks this overrides (`_capture_tool_call_extra`, `_decorate_tool_call`,
`_GeminiPayload._build_tool_call`) exist on the base class for exactly this:
a backend that piggybacks non-standard data on a tool call captures it once
per stream and replays it once per round, without OpenAIEngine's own
reassembly/replay logic needing to know that data exists.
"""
from __future__ import annotations

from typing import Any

from bananabot.engines.openai_engine import OpenAIEngine, _Payload
from bananabot.interfaces.engine import ChatClient


class _GeminiPayload(_Payload):
    def _build_tool_call(self, call: dict[str, Any]) -> dict[str, Any]:
        built = super()._build_tool_call(call)
        extra_content = call.get("extra_content")
        if extra_content:
            built["extra_content"] = extra_content
        return built


class GeminiEngine(OpenAIEngine):
    """Gemini via its OpenAI-compat endpoint.

    The host is `https://generativelanguage.googleapis.com/v1beta/openai`;
    `Endpoint.base_url` appends `/v1` to it, and
    Google's gateway routes the result (`…/v1beta/openai/v1`) the same as the
    documented `/v1beta/openai` path, extra segment and all — confirmed
    against the live endpoint when this engine was added.
    """

    display_name = "Gemini"

    payload_cls = _GeminiPayload

    async def _suggest_specific_engine(self) -> None:
        return

    def _capture_tool_call_extra(self, entry: dict[str, Any], tc: Any) -> None:
        extra_content = getattr(tc, "extra_content", None)
        if isinstance(extra_content, dict):
            entry["extra_content"] = extra_content

    def _decorate_tool_call(self, call: dict[str, Any], entry: dict[str, Any]) -> None:
        extra_content = entry.get("extra_content")
        if extra_content:
            call["extra_content"] = extra_content

    def describe(self) -> str:
        from bananabot.settings.config import config

        return f"Gemini API ({config.chat.base_url})"

    async def discover_model_vision(self, client: ChatClient) -> dict[str, bool]:
        # Every Gemini model takes images; the OpenAI-compat model list just
        # doesn't say so.
        from bananabot.engines.openai_engine import list_openai_models
        return dict.fromkeys(await list_openai_models(client), True)
