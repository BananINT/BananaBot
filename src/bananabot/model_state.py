"""
model_state.py — Runtime tracking of the currently active model.

No model is loaded automatically on startup. It stays None until the admin
runs /admin load, and every generation request is gated on this being set.

Also tracks which models are known to support vision, refreshed by whichever
inference engine is active (see engines.py) — kept here rather than on an
engine module so callers don't need to know which engine populated it.
"""
from __future__ import annotations

from typing import Optional

_active_model: Optional[str] = None
_vision_capable_models: set[str] = set()


def get_active_model() -> Optional[str]:
    return _active_model


def set_active_model(model_id: Optional[str]) -> None:
    global _active_model
    _active_model = model_id


def get_vision_capable_models() -> set[str]:
    return _vision_capable_models


def set_vision_capable_models(models: set[str]) -> None:
    global _vision_capable_models
    _vision_capable_models = models
