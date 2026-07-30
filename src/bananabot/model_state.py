"""
model_state.py — Runtime tracking of the currently active model.

No model is loaded automatically on startup. It stays None until the admin
runs /admin load, and every generation request is gated on this being set.
"""
from __future__ import annotations

from typing import Optional

_active_model: Optional[str] = None


def get_active_model() -> Optional[str]:
    return _active_model


def set_active_model(model_id: Optional[str]) -> None:
    global _active_model
    _active_model = model_id
