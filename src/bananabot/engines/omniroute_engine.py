"""
omniroute_engine.py — OmniRoute AI gateway and proxy backend (http://localhost:20128).
"""
from __future__ import annotations

import os
from typing import Any
from urllib.parse import urlparse

import httpx

from bananabot.config import config
from bananabot.engines.gateway_engine import BaseGatewayEngine
from bananabot.engines.openai_engine import list_openai_models
from bananabot.log import get_logger

log = get_logger(__name__)

DEFAULT_OMNIROUTE_PORT = 20128
DEFAULT_OMNIROUTE_UI_PORT = 20129


class OmniRouteEngine(BaseGatewayEngine):
    """OmniRoute AI gateway backend."""

    gateway_name: str = "OmniRoute"
    default_port: int = DEFAULT_OMNIROUTE_PORT
    default_ui_port: int = DEFAULT_OMNIROUTE_UI_PORT
    dashboard_path: str = ""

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


__all__ = [
    "DEFAULT_OMNIROUTE_PORT",
    "DEFAULT_OMNIROUTE_UI_PORT",
    "OmniRouteEngine",
    "auto_setup_g4f_provider",
    "config",
    "list_openai_models",
]
