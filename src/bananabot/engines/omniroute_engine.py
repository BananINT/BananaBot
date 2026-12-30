from __future__ import annotations

from bananabot.engines.gateway_engine import BaseGatewayEngine

DEFAULT_OMNIROUTE_PORT = 20128
DEFAULT_OMNIROUTE_UI_PORT = 20128


class OmniRouteEngine(BaseGatewayEngine):
    """OmniRoute AI gateway backend."""

    display_name = "OmniRoute"

    gateway_name: str = "OmniRoute"
    default_port: int = DEFAULT_OMNIROUTE_PORT
    default_ui_port: int = DEFAULT_OMNIROUTE_UI_PORT
    dashboard_path: str = ""
