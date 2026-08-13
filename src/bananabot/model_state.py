"""
model_state.py — Runtime tracking of the currently active model.

Nothing is loaded on startup, so this starts as None. `/admin load` sets it,
and generation.resolve_model fills it in from whatever the backend already had
loaded when the bot came up. Nothing else nominates a model.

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
