"""auth.py — login, sessions, CSRF and the request guards.

Threat model (see the package docstring): any device on the LAN can reach the
port, so everything hinges on the credentials and on not leaking them.
"""
from __future__ import annotations

import asyncio
import hashlib
import hmac
import secrets
import time
from collections import deque
from typing import Awaitable, Callable
from urllib.parse import urlsplit

from aiohttp import web

from bananabot.admin import web_settings
from bananabot.admin.web.layout import _button, _document, _field, _html, _icon, _redirect, e
from bananabot.admin.web.static import _STATIC_FILES
from bananabot.log import get_logger

log = get_logger(__name__)

COOKIE_NAME = "bananabot_session"
SESSION_IDLE_SECONDS = 12 * 3600
MAX_BODY_BYTES = 256 * 1024

# Failed logins: 5 per client address per 10 minutes, 50 overall. The global
# cap bounds a distributed guesser at the price of letting one noisy device
# lock everyone (including the admin) out for a while.
THROTTLE_WINDOW_SECONDS = 600
THROTTLE_PER_CLIENT = 5
THROTTLE_GLOBAL = 50

# Typed keys for aiohttp's application and request storage.
APP_HOST = web.AppKey("host", object)
APP_SESSIONS = web.AppKey("sessions", object)
APP_THROTTLE = web.AppKey("throttle", object)
REQ_SESSION = web.RequestKey("session", object)
REQ_SID = web.RequestKey("sid", object)

SECURITY_HEADERS = {
    "Content-Security-Policy": (
        "default-src 'none'; script-src 'self'; "
        "style-src 'self' 'unsafe-inline' https://fonts.googleapis.com; font-src https://fonts.gstatic.com; "
        "img-src 'self' data:; form-action 'self'; frame-ancestors 'none'; base-uri 'none'; object-src 'none'"
    ),
    "X-Frame-Options": "DENY",
    # Not "no-referrer": under it browsers send `Origin: null` on the page's own
    # form posts, which the Origin check (rightly) refuses. "same-origin" keeps
    # the real origin on our requests and still sends nothing to other sites.
    "Referrer-Policy": "same-origin",
    "X-Content-Type-Options": "nosniff",
    "Cache-Control": "no-store",
}


# ── Login throttle & sessions ─────────────────────────────────────────────────

class LoginThrottle:
    """Sliding-window limiter over failed logins."""

    def __init__(self, clock: Callable[[], float] = time.monotonic) -> None:
        self._clock = clock
        self._per_client: dict[str, deque[float]] = {}
        self._overall: deque[float] = deque()

    def _prune(self, now: float) -> None:
        cutoff = now - THROTTLE_WINDOW_SECONDS
        while self._overall and self._overall[0] <= cutoff:
            self._overall.popleft()
        for client in list(self._per_client):
            window = self._per_client[client]
            while window and window[0] <= cutoff:
                window.popleft()
            if not window:
                del self._per_client[client]

    def retry_after(self, client: str) -> int:
        """Seconds until `client` may try again; 0 when it may try now."""
        now = self._clock()
        self._prune(now)
        waits = []
        window = self._per_client.get(client)
        if window and len(window) >= THROTTLE_PER_CLIENT:
            waits.append(window[0] + THROTTLE_WINDOW_SECONDS - now)
        if len(self._overall) >= THROTTLE_GLOBAL:
            waits.append(self._overall[0] + THROTTLE_WINDOW_SECONDS - now)
        return int(max(waits)) + 1 if waits else 0

    def record_failure(self, client: str) -> None:
        now = self._clock()
        self._per_client.setdefault(client, deque()).append(now)
        self._overall.append(now)


class Session:
    __slots__ = ("csrf", "last_seen", "fingerprint", "flashes")

    def __init__(self, fingerprint: str, now: float) -> None:
        self.csrf = secrets.token_urlsafe(32)
        self.last_seen = now
        self.fingerprint = fingerprint
        self.flashes: list[tuple[str, str]] = []  # (kind, text) shown once


def _fingerprint(token: str) -> str:
    # Ties a session to the token and password it was created under, so a
    # regenerated token or a changed password kills old sessions even if
    # nobody remembered to clear the store (e.g. a reset from the CLI).
    material = token + "\0" + web_settings.password_hash()
    return hashlib.sha256(material.encode()).hexdigest()


class SessionStore:
    def __init__(self, clock: Callable[[], float] = time.monotonic) -> None:
        self._clock = clock
        self._sessions: dict[str, Session] = {}

    def create(self) -> tuple[str, Session]:
        now = self._clock()
        self._sweep(now)
        sid = secrets.token_urlsafe(32)
        session = Session(_fingerprint(web_settings.get_token()), now)
        self._sessions[sid] = session
        return sid, session

    def get(self, sid: str | None) -> Session | None:
        if not sid:
            return None
        session = self._sessions.get(sid)
        if session is None:
            return None
        now = self._clock()
        if now - session.last_seen > SESSION_IDLE_SECONDS or not hmac.compare_digest(
            session.fingerprint, _fingerprint(web_settings.get_token())
        ):
            del self._sessions[sid]
            return None
        session.last_seen = now
        return session

    def drop(self, sid: str | None) -> None:
        if sid:
            self._sessions.pop(sid, None)

    def clear(self) -> None:
        self._sessions.clear()

    def _sweep(self, now: float) -> None:
        for sid in [s for s, v in self._sessions.items() if now - v.last_seen > SESSION_IDLE_SECONDS]:
            del self._sessions[sid]

    def __len__(self) -> int:
        return len(self._sessions)


# ── Request guards ────────────────────────────────────────────────────────────

def _origin_ok(request: web.Request) -> bool:
    """A browser-sent Origin/Referer must name this very host. Absent headers
    pass (non-browser clients, privacy settings): the CSRF token and the
    SameSite cookie still stand in the way of a cross-site request."""
    host = request.headers.get("Host", "").lower()
    for header in ("Origin", "Referer"):
        value = request.headers.get(header)
        if value is None:
            continue
        if urlsplit(value).netloc.lower() != host:
            return False
    return True


def _client_id(request: web.Request) -> str:
    # The socket peer only: X-Forwarded-For is attacker-controlled here.
    return request.remote or "unknown"


_PUBLIC_PATHS = {"/login"}


@web.middleware
async def _security_middleware(
    request: web.Request, handler: Callable[[web.Request], Awaitable[web.StreamResponse]]
) -> web.StreamResponse:
    sessions: SessionStore = request.app[APP_SESSIONS]
    sid = request.cookies.get(COOKIE_NAME)
    session = sessions.get(sid)
    request[REQ_SESSION] = session
    request[REQ_SID] = sid

    if request.path.startswith("/static/"):
        # Public, so the login page can be styled, but only the two known files:
        # anything else under /static/ is a plain 404, never a redirect or a file.
        if request.path not in _STATIC_FILES:
            raise web.HTTPNotFound()
        return await handler(request)

    if request.method == "POST":
        if not _origin_ok(request):
            raise web.HTTPForbidden(text="Cross-site request refused.")
    if request.path not in _PUBLIC_PATHS:
        if session is None:
            raise _redirect("/login")
        if request.method == "POST":
            data = await request.post()
            submitted = _field(data, "csrf")
            if not hmac.compare_digest(submitted.encode(), session.csrf.encode()):
                raise web.HTTPForbidden(text="Missing or wrong CSRF token.")
    return await handler(request)


async def _apply_headers(request: web.Request, response: web.StreamResponse) -> None:
    for name, value in SECURITY_HEADERS.items():
        response.headers[name] = value



def _login_page(message: str = "", status: int = 200, retry_after: int = 0) -> web.Response:
    notice = ""
    if message:
        notice = f'<div class="banner err" role=alert>{e(message)}</div>'
    body = (
        f'<div class=login><main id=main><section class=card><h1 class=brand>{_icon("smart_toy")}BananaBot admin</h1>'
        f"{notice}"
        '<form method=post action="/login">'
        '<div class=field><label for=token>Login token or password</label>'
        '<input type=password id=token name=token autocomplete="current-password" required autofocus></div>'
        f'{_button("Sign in", "filled")}</form>'
        '<p class=hint>The token is in the Discord admin panel: Diagnostics, then Web admin. '
        'Or run <code>docker compose exec -u bananabot bananabot python -m bananabot.admin</code>.</p>'
        "</section></main></div>"
    )
    response = _html(_document("Sign in", body), status=status)
    if retry_after:
        response.headers["Retry-After"] = str(retry_after)
    return response


async def login_get(request: web.Request) -> web.Response:
    if request[REQ_SESSION] is not None:
        raise _redirect("/")
    return _login_page()


async def login_post(request: web.Request) -> web.Response:
    throttle: LoginThrottle = request.app[APP_THROTTLE]
    client = _client_id(request)
    wait = throttle.retry_after(client)
    if wait:
        return _login_page("Too many failed attempts. Try again later.", status=429, retry_after=wait)

    data = await request.post()
    raw = _field(data, "token")
    # The token never has whitespace, so a pasted one may be stripped; the
    # password is checked exactly as typed, the way set_password stored it.
    submitted = raw.strip()
    expected = web_settings.get_token()
    ok = hmac.compare_digest(submitted.encode(), expected.encode())
    if not ok and raw and web_settings.has_password():
        # scrypt is slow on purpose; keep it off the shared event loop.
        ok = await asyncio.to_thread(web_settings.verify_password, raw)
    if not ok:
        throttle.record_failure(client)
        # The submitted value is deliberately not logged: it may be a typo of
        # the real token or password.
        log.warning(f"Web admin: failed login from {client}.")
        return _login_page("Wrong token or password.", status=401)

    sessions: SessionStore = request.app[APP_SESSIONS]
    sessions.drop(request[REQ_SID])
    new_sid, _ = sessions.create()
    log.info(f"Web admin: login from {client}.")
    response = _redirect("/")
    response.set_cookie(COOKIE_NAME, new_sid, httponly=True, samesite="Strict", path="/")
    raise response


async def logout_post(request: web.Request) -> web.Response:
    request.app[APP_SESSIONS].drop(request[REQ_SID])
    response = _redirect("/login")
    response.del_cookie(COOKIE_NAME, path="/")
    raise response


def _flash(request: web.Request, kind: str, text: str) -> None:
    request[REQ_SESSION].flashes.append((kind, text))



ROUTES = [
    web.get("/login", login_get),
    web.post("/login", login_post),
    web.post("/logout", logout_post),
]
