"""What a model target needs from the server behind it."""
from __future__ import annotations

from typing import Optional, Protocol

from bananabot.interfaces.engine import ChatClient


class ModelBackend(Protocol):
    """What a target needs from the server behind it.

    `client` is the bot's long-lived chat client. Only the chat backend uses
    it; it may be None (autocomplete, the panel), and every backend copes.
    """

    # Whether `list_loaded` is a real answer (models resident in VRAM) rather
    # than the catalog again.
    reports_loaded: bool
    # Whether the models listed are routes on a gateway rather than models.
    is_router: bool

    async def list_available(self, client: ChatClient = None) -> list[str]: ...

    async def list_loaded(self, client: ChatClient = None) -> list[str]: ...

    async def load(self, model: str, client: ChatClient = None) -> None: ...

    async def unload(self, model: str, client: ChatClient = None) -> Optional[str]:
        """Free the model. Returns a warning when it couldn't really be freed."""
