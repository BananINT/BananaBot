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
    """Determine whether the active inference configuration supports vision.

    Checks:
    1. Direct match in discovered vision-capable models (get_vision_capable_models()).
    2. Substring / pattern heuristic (_looks_like_vision) on the given or active model id.
    3. Engine-level native multimodal capability (GeminiEngine, AnthropicEngine).
    4. Explicit check against a populated vision set: if models are known and target is absent, returns False.
    5. Defaults to True for modern inference backends.
    """
    from bananabot.config import config
    from bananabot.engines import engine
    from bananabot.engines.openai_engine import _looks_like_vision

    target = model_id or engine.slots["chat"].active or config.model
    if target:
        if target in _vision_capable_models or _looks_like_vision(target):
            return True

    engine_name = engine.__class__.__name__.lower()
    if "gemini" in engine_name or "anthropic" in engine_name:
        return True

    # If the engine populated a known vision catalog and target is explicitly not in it, it's text-only.
    if _vision_capable_models and target and target not in _vision_capable_models:
        return False

    return True

