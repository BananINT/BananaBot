"""app.py — assembles the aiohttp application from every page's routes."""
from __future__ import annotations

from typing import Any

from aiohttp import web

from bananabot.admin.web import account, accounts, auth, models, overview, personas, settings, social, static, tools, voice
from bananabot.admin.web.host import AdminHost
from bananabot.admin.web.auth import (
    APP_HOST, APP_SESSIONS, APP_THROTTLE, MAX_BODY_BYTES, LoginThrottle, SessionStore, _apply_headers,
    _security_middleware,
)

# One list per module; a new page (or a platform's section) adds its module here.
_PAGES = (static, auth, account, overview, social, accounts, settings, tools, personas, models, voice)


def create_app(
    host: Any = None,
    *,
    sessions: SessionStore | None = None,
    throttle: LoginThrottle | None = None,
) -> web.Application:
    app = web.Application(middlewares=[_security_middleware], client_max_size=MAX_BODY_BYTES)
    app[APP_HOST] = host if host is not None else AdminHost()
    app[APP_SESSIONS] = sessions or SessionStore()
    app[APP_THROTTLE] = throttle or LoginThrottle()
    app.on_response_prepare.append(_apply_headers)
    app.add_routes([route for page in _PAGES for route in page.ROUTES])
    return app

