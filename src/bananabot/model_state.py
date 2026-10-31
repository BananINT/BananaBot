"""
model_state.py — which models the active backend can see images with.

Refreshed at startup by whichever inference engine is configured (see
engines.InferenceEngine.refresh_model_capabilities) and read from anywhere
that renders a model list, so callers don't need to know which engine
populated it.

Two sources, in order of authority:

- what the backend *refused*: a model whose image request was rejected
  (`mark_text_only`, from openai_engine's fallback). Learned the hard way,
  so it outranks anything the backend claimed.
- what the backend *reported*: per-model capability metadata
  (`set_model_vision`). Absent for a model means the backend didn't say.

Nothing is guessed from a model's name. A model nobody reported on gets
`engine.vision_when_unknown`: True where the engine can fall back to OCR
text when the backend refuses pixels (OpenAI-compatible), False where it
can't.

Which model is *loaded* is deliberately not here. That used to be a module
global beside this one, until the image slot needed the same thing and there
was nowhere to put it; it now lives on the slot that owns it
(engines.ModelSlot.active), one per position, reachable as
`engine.slots["chat"].active`.
"""
from __future__ import annotations


_reported_vision: dict[str, bool] = {}
_refused_images: set[str] = set()


def set_model_vision(report: dict[str, bool]) -> None:
    """Replace what the backend reported, and forget what it refused.

    A refresh is a new backend, or the same one after an admin changed it
    (a projector added to llama.cpp, say), so an old refusal is stale.
    """
    global _reported_vision
    _reported_vision = dict(report)
    _refused_images.clear()


def mark_text_only(model_id: str) -> None:
    """Record that the backend refused images for this model."""
    _refused_images.add(model_id)


def known_vision(model_id: str) -> bool | None:
    """True/False when the backend said or showed it; None when nobody knows."""
    if model_id in _refused_images:
        return False
    return _reported_vision.get(model_id)


def get_vision_capable_models() -> set[str]:
    """Models known to see images: reported as such and never refused."""
    return {m for m, sees in _reported_vision.items() if sees and m not in _refused_images}


def model_supports_vision(model_id: str | None = None) -> bool:
    """Whether to hand the active (or given) chat model image pixels.

    Known answers win. For a model the backend said nothing about, the
    engine decides: one that can recover from a refusal sends the pixels
    and learns, one that can't keeps to OCR text.
    """
    from bananabot.config import config
    from bananabot.engines import engine

    target = model_id or engine.slots["chat"].active or config.model
    if target and (known := known_vision(target)) is not None:
        return known
    return bool(getattr(engine, "vision_when_unknown", False))
