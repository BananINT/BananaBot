"""
gateway_engine.py — Shared base class for OpenAI-compatible AI gateway and proxy backends.
"""
from __future__ import annotations

import sys
from typing import Any, Optional
from urllib.parse import urlparse

from bananabot.config import config
from bananabot.engines.openai_engine import (
    OpenAIEngine,
    _looks_like_vision,
    list_openai_models,
)
from bananabot.log import get_logger

log = get_logger(__name__)


class BaseGatewayEngine(OpenAIEngine):
    """Base class for proxy gateways (OmniRoute, 9Router, etc.)."""

    gateway_name: str = "Gateway"
    default_port: int = 20128
    default_ui_port: int = 20129
    dashboard_path: str = ""

    def _get_config(self) -> Any:
        mod = sys.modules.get(self.__module__)
        return getattr(mod, "config", config)

    @property
    def dashboard_url(self) -> str:
        """Direct URL to the gateway web dashboard."""
        cfg = self._get_config()
        parsed = urlparse(cfg.chat.root_url)
        host = parsed.hostname or "localhost"
        if host in (self.gateway_name.lower(), "omniroute", "9router", "127.0.0.1"):
            host = "localhost"
        port = (
            self.default_ui_port
            if parsed.port in (self.default_port, None)
            else parsed.port
        )
        scheme = parsed.scheme or "http"
        path = f"/{self.dashboard_path.lstrip('/')}" if self.dashboard_path else ""
        return f"{scheme}://{host}:{port}{path}"

    def describe(self) -> str:
        cfg = self._get_config()
        return f"{self.gateway_name} Gateway ({cfg.chat.base_url})"

    def connection_error_hint(self) -> str:
        cfg = self._get_config()
        return (
            f"⚠️ Can't reach {self.gateway_name} gateway at `{cfg.chat.base_url}`.\n"
            f"• Ensure {self.gateway_name} is running (`{self.gateway_name.lower()}` command or Docker container).\n"
            f"• Access the dashboard at: {self.dashboard_url}\n"
            f"• Check `INFERENCE_HOST` in `.env` (default: `http://localhost:{self.default_port}`)."
        )

    async def load_model(self, client: Any, model: str) -> None:
        """Set the active model route on the gateway without issuing dummy completion tokens."""
        available = await self.list_available_models(client)
        if available and model not in available:
            log.warning(
                f"Model '{model}' was not found in {self.gateway_name}'s model catalog "
                f"({len(available)} models found). Check your {self.gateway_name} dashboard "
                f"({self.dashboard_url}) to verify connected providers."
            )
        log.info(f"Set active {self.gateway_name} route to '{model}'.")

    async def unload_model(self, client: Any, model: str) -> Optional[str]:
        """Clear the active model route in BananaBot."""
        return (
            f"Cleared `{model}` as the active route in BananaBot. "
            f"Upstream providers and quotas remain managed in your {self.gateway_name} dashboard."
        )

    async def discover_vision_models(self, client: Any) -> set[str]:
        """Discover vision-capable models from the gateway's model list."""
        mod = sys.modules.get(self.__module__)
        lister = getattr(mod, "list_openai_models", list_openai_models)
        models = await lister(client)
        return {m for m in models if _looks_like_vision(m)}
