"""
omniroute_engine.py — OmniRoute AI gateway and proxy backend (http://localhost:20128).

OmniRoute (https://github.com/diegosouzapw/OmniRoute) is an open-source AI gateway
that connects AI tools to 100+ AI providers through a unified OpenAI-compatible endpoint.

Features leveraged:
  - Smart multi-tier fallback across subscriptions, low-cost models, and free tiers
  - RTK and Caveman prompt/tool token compression (-20% to -40% or higher)
  - Multi-account round-robin and combo routing
  - Web dashboard (http://localhost:20129) for live traffic, providers, and quota tracking

Because OmniRoute proxies requests to upstream cloud and local providers:
  - Models are not loaded into local GPU VRAM; `load_model` sets the active
    route without burning dummy completion tokens on cloud APIs.
  - All models reported by OmniRoute's `/v1/models` are available for routing.
"""
from __future__ import annotations

from typing import Any, Optional
from urllib.parse import urlparse

from bananabot.config import config
from bananabot.log import get_logger
from bananabot.engines.openai_engine import OpenAIEngine, _looks_like_vision, list_openai_models

log = get_logger(__name__)

DEFAULT_OMNIROUTE_PORT = 20128
DEFAULT_OMNIROUTE_UI_PORT = 20129


class OmniRouteEngine(OpenAIEngine):
    """OmniRoute AI gateway backend."""

    gateway_name: str = "OmniRoute"

    @property
    def dashboard_url(self) -> str:
        """Direct URL to the OmniRoute web dashboard."""
        parsed = urlparse(config.chat.root_url)
        host = parsed.hostname or "localhost"
        if host in ("omniroute", "9router", "127.0.0.1"):
            host = "localhost"
        port = (
            DEFAULT_OMNIROUTE_UI_PORT
            if parsed.port in (DEFAULT_OMNIROUTE_PORT, None)
            else parsed.port
        )
        scheme = parsed.scheme or "http"
        return f"{scheme}://{host}:{port}"

    # ── Presentation ──────────────────────────────────────────────────────

    def describe(self) -> str:
        return f"OmniRoute Gateway ({config.chat.base_url})"

    def connection_error_hint(self) -> str:
        return (
            f"⚠️ Can't reach OmniRoute gateway at `{config.chat.base_url}`.\n"
            "• Ensure OmniRoute is running (`omniroute` command or Docker container).\n"
            f"• Access the dashboard at: {self.dashboard_url}\n"
            f"• Check `INFERENCE_HOST` in `.env` (default: `http://localhost:{DEFAULT_OMNIROUTE_PORT}`)."
        )

    # ── Model Slot Lifecycle ──────────────────────────────────────────────

    async def load_model(self, client: Any, model: str) -> None:
        """Set the active model route on OmniRoute.

        Unlike local engines where loading initializes model weights in VRAM,
        OmniRoute routes requests dynamically across upstream providers. We verify
        the model exists in OmniRoute's model catalog without issuing a dummy
        1-token completion (which would consume paid API quotas or trigger rate
        limits on upstream providers).
        """
        available = await self.list_available_models(client)
        if available and model not in available:
            log.warning(
                f"Model '{model}' was not found in OmniRoute's model catalog "
                f"({len(available)} models found). Check your OmniRoute dashboard "
                f"({self.dashboard_url}) to verify connected providers."
            )
        log.info(f"Set active OmniRoute route to '{model}'.")

    async def unload_model(self, client: Any, model: str) -> Optional[str]:
        """Clear the active model route in BananaBot."""
        return (
            f"Cleared `{model}` as the active route in BananaBot. "
            "Upstream providers and quotas remain managed in your OmniRoute dashboard."
        )

    # ── Vision Model Discovery ────────────────────────────────────────────

    async def discover_vision_models(self, client: Any) -> set[str]:
        """Discover vision-capable models from OmniRoute's model list.

        Extends OpenAIEngine's heuristic to handle provider-prefixed IDs common
        in gateways (e.g. 'anthropic/claude-3-7-sonnet', 'openai/gpt-4o').
        """
        models = await list_openai_models(client)
        return {m for m in models if _looks_like_vision(m)}

    async def refresh_model_capabilities(self, client: Any) -> None:
        """Refresh model capabilities, auto-registering g4f in OmniRoute if available."""
        try:
            await auto_setup_g4f_provider()
        except Exception as exc:
            log.debug(f"Could not auto-setup g4f provider in OmniRoute: {exc}")
        await super().refresh_model_capabilities(client)


async def auto_setup_g4f_provider(
    omniroute_url: str | None = None,
    g4f_url: str | None = None,
    password: str | None = None,
) -> bool:
    """Auto-register g4f as an OpenAI-compatible provider in OmniRoute if reachable and not yet configured.

    1. Checks if the g4f endpoint is reachable.
    2. Authenticates with OmniRoute via POST /api/auth/login.
    3. Queries GET /api/providers to check if g4f is already registered.
    4. If absent, registers g4f via POST /api/providers.
    """
    import os
    import httpx

    root_url = omniroute_url or config.chat.root_url
    parsed = urlparse(root_url)
    host = parsed.hostname or "localhost"
    port = parsed.port or DEFAULT_OMNIROUTE_PORT
    scheme = parsed.scheme or "http"
    base_api = f"{scheme}://{host}:{port}"

    # Target g4f base URL
    target_g4f = g4f_url or os.getenv("G4F_HOST") or os.getenv("G4F_URL")
    if not target_g4f:
        if host in ("omniroute", "9router"):
            target_g4f = "http://g4f:8080/v1"
        else:
            target_g4f = "http://localhost:1337/v1"
    elif not target_g4f.endswith("/v1"):
        target_g4f = f"{target_g4f.rstrip('/')}/v1"

    # 1. Quick connectivity probe: check if g4f is online
    try:
        async with httpx.AsyncClient(timeout=2.0) as http_client:
            resp = await http_client.get(f"{target_g4f}/models")
            if resp.status_code not in (200, 401, 403):
                # Try root URL of g4f
                base_g4f = target_g4f.rsplit("/v1", 1)[0]
                resp_root = await http_client.get(base_g4f or target_g4f)
                if resp_root.status_code >= 500:
                    return False
    except Exception:
        # g4f is not running or unreachable
        return False

    # 2. Authenticate with OmniRoute management API
    admin_password = password or os.getenv("ROUTER_ADMIN_PASSWORD", "bananabot")
    auth_headers: dict[str, str] = {}
    auth_cookies: dict[str, str] = {}

    try:
        async with httpx.AsyncClient(timeout=4.0) as http_client:
            login_resp = await http_client.post(
                f"{base_api}/api/auth/login",
                json={"password": admin_password},
            )
            if login_resp.status_code == 200:
                try:
                    data = login_resp.json()
                    token = data.get("token") or data.get("auth_token") or data.get("jwt")
                    if token:
                        auth_headers["Authorization"] = f"Bearer {token}"
                except Exception:
                    pass
                try:
                    auth_cookies = dict(login_resp.cookies)
                except Exception:
                    pass
            else:
                api_key = config.chat.api_key or os.getenv("INFERENCE_API_KEY", "omniroute")
                if api_key:
                    auth_headers["Authorization"] = f"Bearer {api_key}"

            # 3. Check existing providers in OmniRoute
            prov_resp = await http_client.get(
                f"{base_api}/api/providers",
                headers=auth_headers,
                cookies=auth_cookies,
            )
            if prov_resp.status_code == 200:
                try:
                    prov_data = prov_resp.json()
                    providers_list = (
                        prov_data
                        if isinstance(prov_data, list)
                        else prov_data.get("providers", prov_data.get("entries", []))
                    )
                    for p in providers_list:
                        if isinstance(p, dict):
                            p_name = p.get("name", "").lower()
                            p_url = p.get("baseUrl", p.get("base_url", "")).lower()
                            p_id = p.get("id")
                            if "g4f" in p_name or "g4f" in p_url or "1337" in p_url or "8080" in p_url:
                                if p_url == target_g4f.lower() or p_url == target_g4f.lower().rstrip("/"):
                                    log.debug(f"g4f provider already registered in OmniRoute as '{p.get('name')}'.")
                                    return True
                                # If registered with outdated/wrong URL (e.g. port 1337 instead of 8080), delete to recreate
                                if p_id:
                                    try:
                                        await http_client.delete(
                                            f"{base_api}/api/providers/{p_id}",
                                            headers=auth_headers,
                                            cookies=auth_cookies,
                                        )
                                        log.info(f"Re-registering g4f provider with updated URL ({p_url} -> {target_g4f}).")
                                    except Exception:
                                        pass
                except Exception:
                    pass

            # 4. Register g4f provider
            create_resp = await http_client.post(
                f"{base_api}/api/providers",
                headers=auth_headers,
                cookies=auth_cookies,
                json={
                    "provider": "openai",
                    "name": "g4f",
                    "apiKey": "g4f",
                    "baseUrl": target_g4f,
                },
            )
            if create_resp.status_code in (200, 201):
                log.info(f"✨ Auto-registered g4f provider in OmniRoute ({target_g4f}).")
                return True
            else:
                log.warning(
                    f"Failed to auto-register g4f provider in OmniRoute (HTTP {create_resp.status_code}): {create_resp.text[:200]}"
                )
    except Exception as exc:
        log.debug(f"OmniRoute g4f auto-setup check skipped: {exc}")
        return False

    return False
