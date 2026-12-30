"""
A backend is built for one target *on that target's own endpoint*. That is
the whole point: the image slot used to borrow the chat engine's methods, so
picking a separate image provider changed an address that nothing listing or
loading image models ever read, and a chat engine that couldn't draw meant no
image slot at all, whatever the image provider was. Here every target gets a
backend from its own provider's engine family (`backend_for`), and nothing in
it reaches for another target's config.

Backends are stateless about *which* model is active — that is the target's
(model_targets.Target). They only know how to talk to the server, and what
it says each of its models is for (model_kinds): a target lists only the
models of its kind, and `load` refuses one the server says is another kind
before anything is loaded.
"""
from __future__ import annotations

from typing import Optional

from bananabot.interfaces.engine import InferenceEngine
from bananabot.interfaces.model_backend import ModelBackend
from bananabot.models.catalog_backend import HINTS, CatalogBackend
from bananabot.models.chat_backend import ChatBackend
from bananabot.models.image_backend import OpenAIImageBackend
from bananabot.models.model_kinds import can_serve
from bananabot.models.music_backend import MusicBackend
from bananabot.models.unsloth_image_backend import UnslothImageBackend
from bananabot.settings.config import Endpoint

def backend_for(
    kind: str,
    endpoint: Endpoint,
    model: Optional[str],
    *,
    chat_engine: Optional[InferenceEngine] = None,
    shares_chat: bool = False,
) -> Optional[ModelBackend]:
    """The backend for `kind` on `endpoint`, or None when that engine family
    can't serve this kind at all (image generation on Anthropic)."""
    engine_name = (endpoint.engine or "openai").lower()
    if kind == "chat":
        return ChatBackend(chat_engine)
    if kind not in ("image", *HINTS):
        raise ValueError(f"Unknown model target '{kind}'.")
    if not can_serve(engine_name, kind):
        return None
    if kind == "image":
        cls = UnslothImageBackend if engine_name == "unsloth" else OpenAIImageBackend
        return cls(endpoint, model, shares_chat=shares_chat)
    if kind == "music":
        return MusicBackend(endpoint, model)
    return CatalogBackend(kind, endpoint, model, probe=kind == "embedding")
