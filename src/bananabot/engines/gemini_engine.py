"""
gemini_engine.py — Gemini's OpenAI-compatibility endpoint.

A thin subclass of OpenAIEngine: Gemini speaks the OpenAI chat-completions
wire format closely enough that nothing here needs its own client, streaming
loop, or degrade ladder — see openai_engine.py for all of that. The one real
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


class _GeminiPayload(_Payload):
    def _build_tool_call(self, call: dict[str, Any]) -> dict[str, Any]:
        built = super()._build_tool_call(call)
        extra_content = call.get("extra_content")
        if extra_content:
            built["extra_content"] = extra_content
        return built


class GeminiEngine(OpenAIEngine):
    """Gemini via its OpenAI-compat endpoint.

    No default host — set `INFERENCE_HOST=https://generativelanguage.googleapis.com/v1beta/openai`
    yourself. `Endpoint.base_url` appends `/v1` to whatever `INFERENCE_HOST` is;
    Google's gateway routes the result (`…/v1beta/openai/v1`) the same as the
    documented `/v1beta/openai` path, extra segment and all — confirmed
    against the live endpoint when this engine was added.
    """

    payload_cls = _GeminiPayload

    def _capture_tool_call_extra(self, entry: dict[str, Any], tc: Any) -> None:
        extra_content = getattr(tc, "extra_content", None)
        if isinstance(extra_content, dict):
            entry["extra_content"] = extra_content

    def _decorate_tool_call(self, call: dict[str, Any], entry: dict[str, Any]) -> None:
        extra_content = entry.get("extra_content")
        if extra_content:
            call["extra_content"] = extra_content

    def describe(self) -> str:
        from bananabot.config import config

        return f"Gemini API ({config.chat.base_url})"

    async def discover_vision_models(self, client: Any) -> set[str]:
        from bananabot.engines.openai_engine import list_openai_models
        models = await list_openai_models(client)
        if not models:
            from bananabot.config import config
            if config.model:
                return {config.model}
            return {"gemini-2.0-flash", "gemini-1.5-pro", "gemini-1.5-flash"}
        return set(models)
