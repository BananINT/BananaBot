"""Account setup, login, sessions, CSRF and the request guards.

Threat model (see the package docstring): any device on the LAN can reach the
port, so everything hinges on the credentials and on not leaking them.
"""
from __future__ import annotations

import asyncio
import hmac
import secrets
import time
from collections import deque
from typing import Any, Awaitable, Callable, Mapping
from urllib.parse import urlsplit

from aiohttp import web

from bananabot.access import account
from bananabot.admin.web.layout import (
    _NO_DRAFT, Draft, _button, _document, _field, _html, _icon, _password_input, _redirect, _text_input, e,
)
from bananabot.admin.web.static import _STATIC_FILES
from bananabot.interfaces.admin import AdminProcess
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
APP_HOST = web.AppKey("host", AdminProcess)
APP_SESSIONS = web.AppKey("sessions", object)
APP_THROTTLE = web.AppKey("throttle", object)
REQ_SESSION = web.RequestKey("session", object)
REQ_SID = web.RequestKey("sid", object)

SECURITY_HEADERS = {
    "Content-Security-Policy": (
        "default-src 'none'; script-src 'self'; "
        "connect-src 'self'; style-src 'self' 'unsafe-inline'; "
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
    __slots__ = ("csrf", "last_seen", "fingerprint", "flashes", "draft")

    def __init__(self, fingerprint: str, now: float) -> None:
        self.csrf = secrets.token_urlsafe(32)
        self.last_seen = now
        self.fingerprint = fingerprint
        self.flashes: list[tuple[str, str]] = []  # (kind, text) shown once
        self.draft: tuple[str, Draft] | None = None  # (path, a refused form), shown once


class SessionStore:
    def __init__(self, clock: Callable[[], float] = time.monotonic) -> None:
        self._clock = clock
        self._sessions: dict[str, Session] = {}

    def create(self) -> tuple[str, Session]:
        now = self._clock()
        self._sweep(now)
        sid = secrets.token_urlsafe(32)
        session = Session(account.fingerprint(), now)
        self._sessions[sid] = session
        return sid, session

    def get(self, sid: str | None, *, touch: bool = True) -> Session | None:
        if not sid:
            return None
        session = self._sessions.get(sid)
        if session is None:
            return None
        now = self._clock()
        if now - session.last_seen > SESSION_IDLE_SECONDS or not hmac.compare_digest(
            session.fingerprint, account.fingerprint()
        ):
            del self._sessions[sid]
            return None
        if touch:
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


# Where an MCP server's sign-in page sends the browser back: coming from another
# site, it arrives without the SameSite session cookie.
MCP_CALLBACK_PATH = "/tools/mcp/callback"
_PUBLIC_PATHS = {"/login", "/setup", MCP_CALLBACK_PATH}
# Asked for every few seconds by an open page: must not keep a session alive.
_LIVE_PATH = "/live"


@web.middleware
async def _security_middleware(
    request: web.Request, handler: Callable[[web.Request], Awaitable[web.StreamResponse]]
) -> web.StreamResponse:
    sessions: SessionStore = request.app[APP_SESSIONS]
    sid = request.cookies.get(COOKIE_NAME)
    session = sessions.get(sid, touch=request.path != _LIVE_PATH)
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
            raise _redirect("/login" if account.exists() else "/setup")
        if request.method == "POST":
            data = await request.post()
            submitted = _field(data, "csrf")
            if not hmac.compare_digest(submitted.encode(), session.csrf.encode()):
                raise web.HTTPForbidden(text="Missing or wrong CSRF token.")
    return await handler(request)


async def _apply_headers(request: web.Request, response: web.StreamResponse) -> None:
    for name, value in SECURITY_HEADERS.items():
        response.headers[name] = value



def _sign_in_shell(title: str, inner: str, message: str, status: int) -> web.Response:
    notice = f'<div class="banner err" role=alert>{e(message)}</div>' if message else ""
    return _html(_document(
        title,
        f'<div class=login><main id=main><section class=card><h1 class=brand>{_icon("smart_toy")}{e(title)}</h1>'
        f"{notice}{inner}</section></main></div>",
    ), status=status)


_COMMAND = "docker compose exec -u bananabot bananabot python -m bananabot.admin"


def _login_page(message: str = "", status: int = 200, name: str = "") -> web.Response:
    return _sign_in_shell("Sign in", (
        '<form method=post action="/login">'
        + _text_input("name", "Name", name, extra=_NAME_ATTRS + ("" if name else " autofocus"))
        + _password_input("password", "Password", "current-password")
        + f'{_button("Sign in", "filled")}</form>'
        f"<p class=hint>Forgot the password? Run <code>{_COMMAND} --reset</code>, which lets you create the account again.</p>"
    ), message, status)


_NAME_ATTRS = 'required maxlength=40 autocomplete=username autocapitalize=none autocorrect=off spellcheck=false'


def _setup_page(message: str = "", status: int = 200, name: str = "") -> web.Response:
    return _sign_in_shell("Set up BananaBot", (
        "<p>Create the admin account. It is yours on every platform: you link your chats to it afterwards.</p>"
        '<form method=post action="/setup">'
        + _text_input(
            "code", "Setup code", hint=f"Printed by: {_COMMAND}",
            extra="required autofocus autocomplete=off autocapitalize=none autocorrect=off spellcheck=false",
        )
        + _text_input("name", "Name", name, extra=_NAME_ATTRS)
        + _password_input("password", "Password", "new-password")
        + f'{_button("Create account", "filled")}</form>'
    ), message, status)


def _too_many(page: Callable[..., web.Response], wait: int) -> web.Response:
    response = page("Too many failed attempts. Try again later.", status=429)
    response.headers["Retry-After"] = str(wait)
    return response


# Never sent back to a page, not even to the one that typed them.
_NOT_KEPT = frozenset({"csrf", "password", "new_password", "api_key", "secret"})


def _refuse(request: web.Request, location: str, data: Mapping[str, Any], errors: dict[str, str]) -> web.HTTPSeeOther:
    """Back to the form at `location` with what was typed and, beside each wrong
    field, why. An error with no field ("") is shown at the top."""
    session: Session = request[REQ_SESSION]
    values = {k: v for k, v in data.items() if isinstance(v, str) and k not in _NOT_KEPT}
    general = errors.get("")
    fields = {k: v for k, v in errors.items() if k}
    session.draft = (urlsplit(location).path, Draft(values, fields))
    _flash(request, "error", general or "Not saved. Check the marked field" + ("s." if len(fields) > 1 else "."))
    return _redirect(location)


def _draft(request: web.Request) -> Draft:
    """The refused form this page has to show again, once; else an empty draft."""
    session: Session = request[REQ_SESSION]
    kept, session.draft = session.draft, None
    return kept[1] if kept is not None and kept[0] == request.path else _NO_DRAFT


def _start_session(request: web.Request, location: str, message: str = "") -> web.HTTPSeeOther:
    """Sign this browser in (dropping the session it had) and send it on."""
    sessions: SessionStore = request.app[APP_SESSIONS]
    sessions.drop(request[REQ_SID])
    sid, session = sessions.create()
    if message:
        session.flashes.append(("ok", message))
    response = _redirect(location)
    response.set_cookie(COOKIE_NAME, sid, httponly=True, samesite="Strict", path="/")
    return response


async def setup_get(request: web.Request) -> web.Response:
    if account.exists():
        raise _redirect("/login")
    return _setup_page()


async def setup_post(request: web.Request) -> web.Response:
    if account.exists():
        raise _redirect("/login")
    throttle: LoginThrottle = request.app[APP_THROTTLE]
    client = _client_id(request)
    if wait := throttle.retry_after(client):
        return _too_many(_setup_page, wait)
    data = await request.post()
    name = _field(data, "name")
    if not account.check_setup_code(_field(data, "code")):
        throttle.record_failure(client)
        log.warning(f"Web admin: wrong setup code from {client}.")
        return _setup_page("That is not the setup code.", status=401, name=name)
    try:
        # scrypt is slow on purpose; keep it off the shared event loop.
        await asyncio.to_thread(account.create, name, _field(data, "password"))
    except ValueError as exc:
        return _setup_page(str(exc), status=400, name=name)
    raise _start_session(request, "/")


async def login_get(request: web.Request) -> web.Response:
    if request[REQ_SESSION] is not None:
        raise _redirect("/")
    if not account.exists():
        raise _redirect("/setup")
    return _login_page()


async def login_post(request: web.Request) -> web.Response:
    throttle: LoginThrottle = request.app[APP_THROTTLE]
    client = _client_id(request)
    if wait := throttle.retry_after(client):
        return _too_many(_login_page, wait)
    data = await request.post()
    name = _field(data, "name")
    if not await asyncio.to_thread(account.verify, name, _field(data, "password")):
        throttle.record_failure(client)
        # What was submitted is deliberately not logged: it may be a typo of
        # the real password.
        log.warning(f"Web admin: failed login from {client}.")
        return _login_page("Wrong name or password.", status=401, name=name)
    log.info(f"Web admin: login from {client}.")
    raise _start_session(request, "/")


async def logout_post(request: web.Request) -> web.Response:
    request.app[APP_SESSIONS].drop(request[REQ_SID])
    response = _redirect("/login")
    response.del_cookie(COOKIE_NAME, path="/")
    raise response


def _flash(request: web.Request, kind: str, text: str) -> None:
    request[REQ_SESSION].flashes.append((kind, text))



ROUTES = [
    web.get("/setup", setup_get),
    web.post("/setup", setup_post),
    web.get("/login", login_get),
    web.post("/login", login_post),
    web.post("/logout", logout_post),
]
