"""
admin.web — the web admin page: server-rendered HTML over aiohttp, one module per page.

It edits state through public functions (admin.registry and the state modules),
never config.json directly.

Threat model: the page is published on the local network over plain HTTP, so
any device on it can reach the port. Everything therefore hinges on the admin's
password (bananabot/account.py), on nobody else creating the account (/setup asks
for the setup code that `python -m bananabot.admin` prints), and on not leaking them:
  - a credential is only ever accepted in a POSTed form body and compared in
    constant time (the password through a salted scrypt hash), and failed
    attempts are throttled per client address and globally;
  - a successful login gets a random server-side session whose cookie is
    HttpOnly + SameSite=Strict (it cannot be Secure over plain HTTP);
  - every state change is a POST carrying a per-session CSRF token, and an
    Origin/Referer, when the browser sends one, must match the Host;
  - the only script is the served /static/admin.js (a module, no inline script
    at all); Roboto from Google Fonts is the one outside resource the CSP allows.
    Icons are inline SVG (admin.icons) and every control is native, so every page
    works without the script or the font, and a LAN with no internet still gets
    a usable page. A strict CSP, no-store caching and
    anti-framing headers go on every response;
  - everything rendered is HTML-escaped; GETs never change anything.
The password and setup code are never rendered, logged or placed in a URL.

Layout: layout.py (page shell, HTML helpers), auth.py (setup, login, sessions,
CSRF, request guards), static.py (the two assets), one module per page (overview,
account, social, models, voice, tools, personas, settings), app.py (create_app) and server.py
(WebAdminServer). Every page module exposes ROUTES and app.py lists the
modules, so adding a page or a platform's section touches no other page.
"""
from __future__ import annotations

# The private names re-exported here (_icon, _NAV, ...) are for read access only.
# To monkeypatch one, patch the submodule that defines and uses it (layout, ...):
# rebinding the name on this package changes nothing in the pages.
from bananabot.admin.web.app import create_app
from bananabot.admin.web.auth import (
    APP_HOST, APP_SESSIONS, APP_THROTTLE, COOKIE_NAME, MAX_BODY_BYTES, REQ_SESSION, REQ_SID, SECURITY_HEADERS,
    SESSION_IDLE_SECONDS, THROTTLE_GLOBAL, THROTTLE_PER_CLIENT, THROTTLE_WINDOW_SECONDS, LoginThrottle, Session,
    SessionStore,
)
from bananabot.admin.web.layout import _KIND_ICONS, _NAV, _SWITCH_ICONS, _icon, _plain, e
from bananabot.admin.web.server import WebAdminServer

__all__ = [
    "APP_HOST", "APP_SESSIONS", "APP_THROTTLE", "COOKIE_NAME", "LoginThrottle", "MAX_BODY_BYTES", "REQ_SESSION",
    "REQ_SID", "SECURITY_HEADERS", "SESSION_IDLE_SECONDS", "Session", "SessionStore", "THROTTLE_GLOBAL",
    "THROTTLE_PER_CLIENT", "THROTTLE_WINDOW_SECONDS", "WebAdminServer", "_KIND_ICONS", "_NAV", "_SWITCH_ICONS",
    "_icon", "_plain", "create_app", "e",
]
