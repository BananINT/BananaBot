"""
omniroute_engine.py — OmniRoute AI gateway and proxy backend (http://localhost:20128).
"""
from __future__ import annotations

from bananabot.settings.config import config
from bananabot.engines.gateway_engine import BaseGatewayEngine
from bananabot.engines.openai_engine import list_openai_models

DEFAULT_OMNIROUTE_PORT = 20128
DEFAULT_OMNIROUTE_UI_PORT = 20128


class OmniRouteEngine(BaseGatewayEngine):
    """OmniRoute AI gateway backend."""

    display_name = "OmniRoute"

    gateway_name: str = "OmniRoute"
    default_port: int = DEFAULT_OMNIROUTE_PORT
    default_ui_port: int = DEFAULT_OMNIROUTE_UI_PORT
    dashboard_path: str = ""


__all__ = [
    "DEFAULT_OMNIROUTE_PORT",
    "DEFAULT_OMNIROUTE_UI_PORT",
    "OmniRouteEngine",
    "config",
    "list_openai_models",
]
