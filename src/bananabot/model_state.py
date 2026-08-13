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
