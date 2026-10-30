"""
model_state.py — which models the active backend can see images with.

Refreshed at startup by whichever inference engine is configured (see
engines.InferenceEngine.refresh_model_capabilities) and read from anywhere
that renders a model list, so callers don't need to know which engine
populated it.

Which model is *loaded* is deliberately not here. That used to be a module
global beside this one, until the image slot needed the same thing and there
was nowhere to put it; it now lives on the slot that owns it
(engines.ModelSlot.active), one per position, reachable as
`engine.slots["chat"].active`.
"""
from __future__ import annotations


_vision_capable_models: set[str] = set()


def get_vision_capable_models() -> set[str]:
    return _vision_capable_models


def set_vision_capable_models(models: set[str]) -> None:
    global _vision_capable_models
    _vision_capable_models = models


def model_supports_vision(model_id: str | None = None) -> bool:
    """Whether the active (or given) chat model can see image pixels.

    Yes when the engine discovered it as vision-capable, when its id looks
    like a vision family (_looks_like_vision), or when the engine is natively
    multimodal (Gemini, Anthropic). Anything else is treated as text-only.

    Erring towards "blind" is deliberate. A vision model wrongly judged blind
    still gets the image's OCR text and can answer; a text-only model wrongly
    judged sighted gets base64 it can't read — the endpoint errors or the
    model invents a description of a picture it never saw.
    """
    from bananabot.config import config
    from bananabot.engines import engine
    from bananabot.engines.openai_engine import _looks_like_vision

    target = model_id or engine.slots["chat"].active or config.model
    if target and (target in _vision_capable_models or _looks_like_vision(target)):
        return True

    engine_name = engine.__class__.__name__.lower()
    return "gemini" in engine_name or "anthropic" in engine_name
