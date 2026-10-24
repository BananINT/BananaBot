"""
ninerouter_engine.py — 9Router AI gateway and proxy backend (http://localhost:20128).

9Router (https://github.com/decolua/9router) is an open-source, local AI gateway
and reverse proxy designed to connect AI tools to 40+ providers (Anthropic Claude,
OpenAI, Google Gemini, DeepSeek, Groq, Ollama, Kiro, OpenCode, etc.) through a
single OpenAI-compatible endpoint.

Features leveraged:
  - Smart 3-tier fallback across subscriptions, low-cost models, and free tiers
  - RTK (Router Token Keeper) tool output token compression (-20% to -40%)
  - Multi-account round-robin and combo routing
  - Web dashboard (http://localhost:20129/dashboard) for live traffic and quota tracking

Because 9Router proxies requests to upstream cloud and local providers:
  - Models are not loaded into local GPU VRAM; `load_model` sets the active
    route without burning dummy completion tokens on cloud APIs.
  - All models reported by 9Router's `/v1/models` are available for routing.
"""
from __future__ import annotations

from typing import Any, Optional
from urllib.parse import urlparse

from bananabot.config import config
from bananabot.log import get_logger
from bananabot.engines.openai_engine import OpenAIEngine, _looks_like_vision, list_openai_models

log = get_logger(__name__)

DEFAULT_9ROUTER_PORT = 20128
DEFAULT_9ROUTER_UI_PORT = 20129


class NineRouterEngine(OpenAIEngine):
    """9Router AI gateway backend."""

    gateway_name: str = "9Router"

    @property
    def dashboard_url(self) -> str:
        """Direct URL to the 9Router web dashboard."""
        parsed = urlparse(config.chat.root_url)
        host = parsed.hostname or "localhost"
        if host in ("9router", "127.0.0.1"):
            host = "localhost"
        port = DEFAULT_9ROUTER_UI_PORT if parsed.port in (DEFAULT_9ROUTER_PORT, None) else parsed.port
        scheme = parsed.scheme or "http"
        return f"{scheme}://{host}:{port}/dashboard"

    # ── Presentation ──────────────────────────────────────────────────────

    def describe(self) -> str:
        return f"9Router Gateway ({config.chat.base_url})"

    def connection_error_hint(self) -> str:
        return (
            f"⚠️ Can't reach 9Router gateway at `{config.chat.base_url}`.\n"
            "• Ensure 9Router is running (`9router` command or Docker container).\n"
            f"• Access the dashboard at: {self.dashboard_url}\n"
            f"• Check `INFERENCE_HOST` in `.env` (default: `http://localhost:{DEFAULT_9ROUTER_PORT}`)."
        )

    # ── Model Slot Lifecycle ──────────────────────────────────────────────

    async def load_model(self, client: Any, model: str) -> None:
        """Set the active model route on 9Router.

        Unlike local engines where loading initializes model weights in VRAM,
        9Router routes requests dynamically across upstream providers. We verify
        the model exists in 9Router's model catalog without issuing a dummy
        1-token completion (which would consume paid API quotas or trigger rate
        limits on upstream providers).
        """
        available = await self.list_available_models(client)
        if available and model not in available:
            log.warning(
                f"Model '{model}' was not found in 9Router's model catalog "
                f"({len(available)} models found). Check your 9Router dashboard "
                f"({self.dashboard_url}) to verify connected providers."
            )
        log.info(f"Set active 9Router route to '{model}'.")

    async def unload_model(self, client: Any, model: str) -> Optional[str]:
        """Clear the active model route in BananaBot."""
        return (
            f"Cleared `{model}` as the active route in BananaBot. "
            "Upstream providers and quotas remain managed in your 9Router dashboard."
        )

    # ── Vision Model Discovery ────────────────────────────────────────────

    async def discover_vision_models(self, client: Any) -> set[str]:
        """Discover vision-capable models from 9Router's model list.

        Extends OpenAIEngine's heuristic to handle provider-prefixed IDs common
        in gateways (e.g. 'anthropic/claude-3-7-sonnet', 'openai/gpt-4o').
        """
        models = await list_openai_models(client)
        return {m for m in models if _looks_like_vision(m)}
