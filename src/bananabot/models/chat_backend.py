from __future__ import annotations

from typing import Optional

from bananabot.interfaces.engine import ChatClient, InferenceEngine
from bananabot.interfaces.model_backend import ModelBackend

class ChatBackend(ModelBackend):
    """The LLM position: the active inference engine's own model methods,
    which is where the per-backend knowledge already lives."""

    def __init__(self, engine: InferenceEngine) -> None:
        self._engine = engine

    @property
    def reports_loaded(self) -> bool:
        return self._engine.reports_loaded_status()

    @property
    def is_router(self) -> bool:
        return self._engine.is_router()

    async def list_available(self, client: ChatClient = None) -> list[str]:
        return await self._engine.list_available_models(client)

    async def list_loaded(self, client: ChatClient = None) -> list[str]:
        return await self._engine.list_loaded_models(client)

    async def load(self, model: str, client: ChatClient = None) -> None:
        await self._engine.load_model(client, model)

    async def unload(self, model: str, client: ChatClient = None) -> Optional[str]:
        return await self._engine.unload_model(client, model)
