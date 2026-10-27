"""
ninerouter_engine.py — 9Router AI gateway and proxy backend (http://localhost:20128).
"""
from __future__ import annotations

from bananabot.config import config
from bananabot.engines.gateway_engine import BaseGatewayEngine
from bananabot.engines.openai_engine import list_openai_models

DEFAULT_9ROUTER_PORT = 20128
DEFAULT_9ROUTER_UI_PORT = 20129


class NineRouterEngine(BaseGatewayEngine):
    """9Router AI gateway backend."""

    gateway_name: str = "9Router"
    default_port: int = DEFAULT_9ROUTER_PORT
    default_ui_port: int = DEFAULT_9ROUTER_UI_PORT
    dashboard_path: str = "dashboard"


__all__ = [
    "DEFAULT_9ROUTER_PORT",
    "DEFAULT_9ROUTER_UI_PORT",
    "NineRouterEngine",
    "config",
    "list_openai_models",
]
