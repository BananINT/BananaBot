from __future__ import annotations

from typing import Optional

from bananabot.interfaces.engine import ChatClient
from bananabot.interfaces.model_backend import ModelBackend
from bananabot.settings.config import Endpoint

class NamedModelBackend(ModelBackend):
    """A model that is only a name sent with each request: nothing to load
    or free."""

    reports_loaded = False
    is_router = False

    def __init__(self, endpoint: Endpoint, model: Optional[str]) -> None:
        self.endpoint = endpoint
        self.model = model

    async def list_loaded(self, client: ChatClient = None) -> list[str]:
        return [self.model] if self.model else []

    async def unload(self, model: str, client: ChatClient = None) -> Optional[str]:
        return None
