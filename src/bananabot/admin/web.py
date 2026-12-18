"""
web.py — the web admin page: server-rendered HTML over aiohttp.

It edits the same state as the Discord admin panel, through the same public
functions (admin.registry and the state modules), never config.json directly.

Threat model: the page is published on the local network over plain HTTP, so
any device on it can reach the port. Everything therefore hinges on the login
credentials (the token, or the optional password set with
`python -m bananabot.admin --set-password`) and on not leaking them:
  - a credential is only ever accepted in a POSTed form body, compared in
    constant time (the password through a salted scrypt hash), and failed attempts are throttled per client address and
    globally;
  - a successful login gets a random server-side session whose cookie is
    HttpOnly + SameSite=Strict (it cannot be Secure over plain HTTP);
  - every state change is a POST carrying a per-session CSRF token, and an
    Origin/Referer, when the browser sends one, must match the Host;
  - the only script is the served /static/admin.js (a module) plus an inline
    importmap pinned by hash in the CSP; the Material Web library, its fonts and
    their CSS load from esm.run / jsDelivr / Google Fonts, and nothing else is
    allowed. Every page works without any of it (see admin.js), so a LAN with no
    internet still gets a usable page. A strict CSP, no-store caching and
    anti-framing headers go on every response;
  - everything rendered is HTML-escaped; GETs never change anything.
The token and password are never rendered, logged or placed in a URL.
"""
from __future__ import annotations

import asyncio
import base64
import hashlib
import hmac
import html
import secrets
import time
from collections import deque
from pathlib import Path
from typing import Any, Awaitable, Callable
from urllib.parse import urlsplit

from aiohttp import web

from bananabot import runtime_settings
from bananabot.admin import registry, web_settings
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
APP_BOT = web.AppKey("bot", object)
APP_SESSIONS = web.AppKey("sessions", object)
APP_THROTTLE = web.AppKey("throttle", object)
REQ_SESSION = web.RequestKey("session", object)
REQ_SID = web.RequestKey("sid", object)

# Material Web, pinned exactly (the project is in maintenance mode, so a floating
# version could change under us). esm.run redirects to jsDelivr, whose bundles
# import Lit from jsDelivr too, hence both hosts in script-src. No SRI: these
# are dynamically built bundles (and Google Fonts CSS varies per browser).
# The importmap is the page's one inline script; the CSP allows exactly it by
# hash, so the string below is hashed byte for byte as it is served.
IMPORTMAP = '{"imports":{"@material/web/":"https://esm.run/@material/web@2.5.0/"}}'
IMPORTMAP_HASH = "sha256-" + base64.b64encode(hashlib.sha256(IMPORTMAP.encode()).digest()).decode()

SECURITY_HEADERS = {
    "Content-Security-Policy": (
        f"default-src 'none'; script-src 'self' https://esm.run https://cdn.jsdelivr.net '{IMPORTMAP_HASH}'; "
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

MAX_PERSONA_PROMPT = 20_000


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


# ── HTML helpers ──────────────────────────────────────────────────────────────

_STATIC_DIR = Path(__file__).resolve().parent / "static"
# Exactly these two files are served under /static/. Read from a path next to
# this module (the Docker image installs with --no-install-project, so there is
# no package-data lookup); no directory listing, no other paths.
_STATIC_FILES = {
    "/static/admin.js": ("admin.js", "text/javascript; charset=utf-8"),
    "/static/admin.css": ("admin.css", "text/css; charset=utf-8"),
}

_FONT_LINKS = (
    "<link rel=preconnect href=https://fonts.googleapis.com>"
    "<link rel=preconnect href=https://fonts.gstatic.com crossorigin>"
    "<link rel=stylesheet href=\"https://fonts.googleapis.com/css2?family=Roboto:wght@400;500;700&amp;display=swap\">"
    "<link rel=stylesheet href=\"https://fonts.googleapis.com/css2?family=Material+Symbols+Outlined:opsz,wght,FILL,GRAD@24,400,0,0&amp;display=block\">"
)

# (path, label, Material Symbols icon)
_NAV = (
    ("/", "Overview", "dashboard"),
    ("/settings", "Settings", "tune"),
    ("/tools", "Tools & MCP", "build"),
    ("/personas", "Personas", "theater_comedy"),
    ("/models", "Models", "psychology"),
    ("/providers", "Providers", "hub"),
)

_SWITCH_ICONS = {
    "footer": "dock_to_bottom", "mermaid": "account_tree", "math": "function", "table": "table_chart",
    "show_thinking": "psychology_alt", "show_artifacts": "inventory_2", "show_tools": "construction",
    "banter": "chat_bubble", "bot_replies": "smart_toy", "auto_memory": "memory",
    "external_web_fallback": "travel_explore", "external_chart_fallback": "bar_chart",
    "transcription": "mic", "voice_replies": "record_voice_over", "live_transcript": "closed_caption",
}


def e(value: Any) -> str:
    """Escape for HTML text and attribute values. Everything dynamic goes
    through this: persona prompts, MCP and model names are admin-controlled
    but may come from third parties (a model's own name, an MCP server)."""
    return html.escape("" if value is None else str(value), quote=True)


def _document(title: str, body: str) -> str:
    # The page is fully usable from this markup alone. admin.css only styles it;
    # admin.js (the one external script) upgrades it when Material Web loads.
    return (
        "<!doctype html><html lang=en><head><meta charset=utf-8>"
        '<meta name=viewport content="width=device-width,initial-scale=1">'
        '<meta name=color-scheme content="light dark">'
        f"<title>{e(title)} · BananaBot admin</title>"
        f"{_FONT_LINKS}"
        '<link rel=stylesheet href="/static/admin.css">'
        f"<script type=importmap>{IMPORTMAP}</script>"
        '<script type=module src="/static/admin.js"></script>'
        f"</head><body>{body}</body></html>"
    )


def _html(markup: str, status: int = 200) -> web.Response:
    return web.Response(text=markup, status=status, content_type="text/html", charset="utf-8")


def _csrf(session: Session) -> str:
    return f'<input type=hidden name=csrf value="{e(session.csrf)}">'


def _post_form(session: Session, action: str, inner: str, *, cls: str = "", confirm: str = "") -> str:
    attrs = (f" class={cls}" if cls else "") + (f' data-confirm="{e(confirm)}"' if confirm else "")
    return f'<form method=post action="{e(action)}"{attrs}>{_csrf(session)}{inner}</form>'


def _icon(name: str) -> str:
    return f'<span class="icon material-symbols-outlined" aria-hidden="true">{e(name)}</span>'


def _button(text: str, kind: str = "tonal", *, name: str = "", value: str = "", cls: str = "", extra: str = "") -> str:
    """A native submit button. `kind` (filled/tonal/outlined/text) picks the
    look in admin.css and the Material component admin.js may swap in."""
    attrs = f' name={name} value={value}' if name else ""
    return f'<button class="btn {kind}{f" {cls}" if cls else ""}" data-md={kind}{attrs}{extra}>{e(text)}</button>'


def _chip(text: str, cls: str = "") -> str:
    return f'<span class="chip{f" {cls}" if cls else ""}">{e(text)}</span>'


def _row(
    label: str, support: str = "", control: str = "", *, icon: str = "", emoji: str = "",
    label_for: str = "", tags: str = "", filter_text: str = "",
) -> str:
    """One list row: leading icon, label with supporting text, control(s).
    `support`, `control` and `tags` are markup the caller has already escaped."""
    lead = _icon(icon) if icon else (f'<span class=emoji aria-hidden="true">{e(emoji)}</span>' if emoji else "")
    tag = "label" if label_for else "span"
    target = f' for="{e(label_for)}"' if label_for else ""
    data = f' data-filter="{e(filter_text.lower())}"' if filter_text else ""
    return (
        f'<div class=row{data}>{lead}<div class=grow><{tag} class=label{target}>{e(label)}</{tag}>{tags}'
        f'{f"<p class=support>{support}</p>" if support else ""}</div>'
        f'{f"<div class=control>{control}</div>" if control else ""}</div>'
    )


def _card(title: str, inner: str, *, cls: str = "", attrs: str = "") -> str:
    return f'<section class="card{f" {cls}" if cls else ""}"{attrs}><h2>{e(title)}</h2>{inner}</section>'


def _field(data: Any, name: str) -> str:
    """A form value as a string ('' if absent or an uploaded file)."""
    value = data.get(name, "")
    return value if isinstance(value, str) else ""


def _text_input(
    name: str, label: str, value: str = "", *, hint: str = "", type: str = "text", extra: str = "", md: bool = True,
) -> str:
    """A labelled outlined field: <label for> above a native input. `label`,
    `value` and `hint` are escaped here; `extra` is code-controlled attributes."""
    hint_id = f"f-{name}-hint"
    hint_html = f'<p class=hint id="{hint_id}">{e(hint)}</p>' if hint else ""
    described = f' aria-describedby="{hint_id}"' if hint else ""
    return (
        f'<div class=field><label for="f-{name}">{e(label)}</label>'
        f'<input type={type} id="f-{name}" name={name} value="{e(value)}"{" data-md=text" if md else ""}{described} {extra}>'
        f"{hint_html}</div>"
    )


def _confirm_dialog(dialog_id: str, title: str, body: str, confirm_label: str) -> str:
    """A closed native modal dialog; admin.js opens it for forms whose
    data-confirm names it. Without JS the guarded form simply posts directly."""
    return (
        f'<dialog id="{e(dialog_id)}" aria-labelledby="{e(dialog_id)}-title">'
        f'<h1 id="{e(dialog_id)}-title">{e(title)}</h1><p>{e(body)}</p>'
        '<form method=dialog>'
        '<button class="btn text" value=cancel autofocus>Cancel</button>'
        f'<button class="btn filled danger" value=confirm>{e(confirm_label)}</button>'
        "</form></dialog>"
    )


def _page(session: Session, title: str, content: str, *, current: str = "/") -> web.Response:
    nav = "".join(
        f'<a href="{href}"{" aria-current=page" if href == current else ""}>'
        f'<span class=pill>{_icon(icon)}</span><span class=label>{e(label)}</span></a>'
        for href, label, icon in _NAV
    )
    flashes = "".join(
        f'<div class="banner err" role=alert>{e(text)}</div>' if kind == "error"
        else f'<div class="banner ok" role=status>{e(text)}</div>'
        for kind, text in session.flashes
    )
    session.flashes.clear()
    status = _chip("Lockdown", "error dot") if registry.is_locked() else _chip("Online", "tonal dot")
    logout = _post_form(session, "/logout", _button("Sign out", "text"))
    return _html(_document(
        title,
        '<a class=skip href="#main">Skip to content</a>'
        f'<header class=app-bar><span class=brand>🍌 BananaBot</span>{status}<span class=spacer></span>{logout}</header>'
        f'<div class=shell><nav class=nav aria-label="Sections">{nav}</nav>'
        f'<main id=main><h1>{e(title)}</h1><div class=banners>{flashes}</div>{content}</main></div>',
    ))


def _redirect(location: str) -> web.HTTPSeeOther:
    return web.HTTPSeeOther(location=location)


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


# ── Handlers ──────────────────────────────────────────────────────────────────

def _login_page(message: str = "", status: int = 200, retry_after: int = 0) -> web.Response:
    notice = ""
    if message:
        notice = f'<div class="banner err" role=alert>{e(message)}</div>'
    body = (
        '<div class=login><main id=main><section class=card><h1>🍌 BananaBot admin</h1>'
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
    submitted = _field(data, "token").strip()
    expected = web_settings.get_token()
    ok = hmac.compare_digest(submitted.encode(), expected.encode())
    if not ok and submitted and web_settings.has_password():
        # scrypt is slow on purpose; keep it off the shared event loop.
        ok = await asyncio.to_thread(web_settings.verify_password, submitted)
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


def _toggle_form(
    session: Session, action: str, hidden: dict[str, str], on: bool, cid: str, *, confirm: str = ""
) -> str:
    """A switch as a native form: a role=switch button that posts the *next*
    state in the hidden `value`. admin.js may swap the button for an <md-switch>."""
    fields = "".join(f'<input type=hidden name="{e(k)}" value="{e(v)}">' for k, v in hidden.items())
    nxt = "off" if on else "on"
    button = (
        f'<button type=submit class=toggle id="{e(cid)}" role=switch aria-checked={"true" if on else "false"} '
        f'data-md=switch><span class=thumb></span><span class=sr-only>Turn {nxt}</span></button>'
    )
    return _post_form(session, action, f"{fields}<input type=hidden name=value value={nxt}>{button}", confirm=confirm)


async def overview(request: web.Request) -> web.Response:
    session: Session = request[REQ_SESSION]
    parts: list[str] = []
    for group, title in registry.SWITCH_GROUP_TITLES.items():
        rows = []
        for sw in registry.switches(group):
            on = bool(sw.getter())
            cid = f"sw-{sw.key}"
            rows.append(_row(
                sw.label, e(sw.description),
                _toggle_form(session, "/switch", {"key": sw.key, "group": group}, on, cid),
                icon=_SWITCH_ICONS.get(sw.key, "toggle_on"), label_for=cid,
            ))
        parts.append(_card(title, "".join(rows)))
    locked = registry.is_locked()
    # Lockdown cancels work in flight, so turning it on asks first (with JS).
    parts.append(_card("Lockdown", _row(
        "Lockdown", "Refuses every new request and cancels the ones in flight.",
        _toggle_form(session, "/lockdown", {}, locked, "sw-lockdown", confirm="" if locked else "confirm-lockdown"),
        icon="lock", label_for="sw-lockdown",
    ), cls="danger"))
    mode = registry.thinking_mode()
    options = "".join(
        f'<option value="{m}"{" selected" if m == mode else ""}>{m}</option>' for m in registry.THINKING_MODES
    )
    parts.append(_card("Thinking", _row(
        "Thinking mode", "auto defers to the model; on and off force it.",
        _post_form(
            session, "/thinking",
            f'<label class=sr-only for=thinking-mode>Thinking mode</label>'
            f"<select id=thinking-mode name=mode data-md=select>{options}</select>{_button('Apply', 'tonal')}",
        ),
        icon="psychology",
    )))
    if not locked:
        parts.append(_confirm_dialog(
            "confirm-lockdown", "Engage lockdown?",
            "Every new request will be refused and the ones in flight will be cancelled until you lift it.",
            "Engage lockdown",
        ))
    return _page(session, "Overview", "".join(parts), current="/")


async def switch_post(request: web.Request) -> web.Response:
    data = await request.post()
    key, value = _field(data, "key"), _field(data, "value")
    for group in registry.SWITCH_GROUP_TITLES:
        for sw in registry.switches(group):
            if sw.key == key:
                sw.setter(value == "on")
                _flash(request, "ok", f"{sw.label.split(' ', 1)[-1]} turned {'on' if value == 'on' else 'off'}.")
                raise _redirect("/")
    _flash(request, "error", "Unknown switch.")
    raise _redirect("/")


async def lockdown_post(request: web.Request) -> web.Response:
    data = await request.post()
    if _field(data, "value") == "on":
        cancelled = await registry.engage_lockdown(0, "the web admin page")
        log.info(f"Web admin engaged lockdown, cancelling {cancelled} operation(s).")
        _flash(request, "ok", f"Lockdown engaged; {cancelled} operation(s) cancelled.")
    else:
        registry.lift_lockdown()
        log.info("Web admin lifted lockdown.")
        _flash(request, "ok", "Lockdown lifted.")
    raise _redirect("/")


async def thinking_post(request: web.Request) -> web.Response:
    data = await request.post()
    try:
        registry.set_thinking_mode(_field(data, "mode"))
        _flash(request, "ok", "Thinking mode updated.")
    except ValueError as exc:
        _flash(request, "error", str(exc))
    raise _redirect("/")


def _show(value: Any) -> str:
    return "unset" if value is None else str(value)


async def settings_page(request: web.Request) -> web.Response:
    session: Session = request[REQ_SESSION]
    # Rendered hidden: admin.js unhides it and filters the rows client-side.
    parts = [
        '<search class=search data-filter-box hidden><label for=settings-filter>Filter settings</label>'
        '<input type=search id=settings-filter autocomplete=off autocapitalize=none spellcheck=false enterkeyhint=search></search>',
        '<p class=hint id=filter-empty role=status hidden>No settings match that filter.</p>',
        '<p class=support>Type a value and press Set, or Clear to restore the default.</p>',
    ]
    for section in registry.SETTINGS_SECTIONS:
        rows = []
        for key in section.keys:
            v = registry.describe_setting(key)
            numeric = runtime_settings.SETTINGS[key].kind
            mode = "numeric" if numeric is int else "decimal" if numeric is float else "text"
            cid = f"setting-{key}"
            rows.append(_row(
                v.label,
                f'now <code>{e(_show(v.current))}</code> · default <code>{e(_show(v.default))}</code>'
                f' · range {e(v.minimum)} to {e(v.maximum)}',
                _post_form(
                    session, "/settings",
                    f'<input type=hidden name=key value="{e(key)}">'
                    f'<input type=text id="{e(cid)}" name=value value="{e("" if v.current is None else v.current)}" '
                    f'class=num inputmode={mode} autocomplete=off autocapitalize=none spellcheck=false '
                    f'data-md=text data-label-visible>'
                    + _button("Set", "filled", name="action", value="set")
                    + _button("Clear", "text", name="action", value="clear"),
                ),
                label_for=cid, filter_text=f"{v.label} {key} {section.label}",
            ))
        parts.append(_card(section.label, "".join(rows), attrs=" data-filter-card"))
    return _page(session, "Runtime settings", "".join(parts), current="/settings")


async def settings_post(request: web.Request) -> web.Response:
    data = await request.post()
    key = _field(data, "key")
    allowed = {k for s in registry.SETTINGS_SECTIONS for k in s.keys}
    if key not in allowed:
        _flash(request, "error", "Unknown setting.")
        raise _redirect("/settings")
    if _field(data, "action") == "clear":
        registry.clear_setting(key)
        _flash(request, "ok", f"{registry.describe_setting(key).label} reset to its default.")
    elif err := registry.set_setting(key, _field(data, "value")):
        _flash(request, "error", err)
    else:
        _flash(request, "ok", f"{registry.describe_setting(key).label} updated.")
    raise _redirect("/settings")


async def tools_page(request: web.Request) -> web.Response:
    from bananabot.mcp_client import list_mcp_servers
    from bananabot.tools import TOOL_FAMILIES
    from bananabot.tools.families import list_families

    session: Session = request[REQ_SESSION]
    rows = []
    for fam in list_families(TOOL_FAMILIES):
        note = f" · {e(fam.status_note)}" if fam.status_note else ""
        cid = f"fam-{fam.name}"
        rows.append(_row(
            fam.name, f"{fam.tool_count} tools{note}",
            _toggle_form(session, "/tools/family", {"name": fam.name}, fam.enabled, cid),
            icon="build", label_for=cid,
        ))
    parts = [_card("Built-in tool families", "".join(rows))]
    servers = list_mcp_servers()
    if not servers:
        mcp_inner = "<p class=support>No MCP servers configured.</p>"
    else:
        mcp_rows = []
        for srv in servers:
            admin = " · admin-only" if srv.admin_only else ""
            cid = f"mcp-{srv.name}"
            mcp_rows.append(_row(
                srv.name, f"{srv.tool_count} tools{admin}",
                _toggle_form(session, "/tools/mcp", {"name": srv.name}, srv.enabled, cid),
                icon="dns", label_for=cid,
            ))
        mcp_inner = "".join(mcp_rows)
    parts.append(_card("MCP servers", mcp_inner))
    return _page(session, "Tools & MCP", "".join(parts), current="/tools")


async def family_post(request: web.Request) -> web.Response:
    from bananabot.tools import TOOL_FAMILIES
    from bananabot.tools.families import set_family_enabled

    data = await request.post()
    name = _field(data, "name")
    if name not in TOOL_FAMILIES:
        _flash(request, "error", "Unknown tool family.")
    else:
        set_family_enabled(name, _field(data, "value") == "on")
        _flash(request, "ok", f"{name} updated.")
    raise _redirect("/tools")


async def mcp_post(request: web.Request) -> web.Response:
    from bananabot.mcp_client import list_mcp_servers, set_mcp_server_enabled

    data = await request.post()
    name = _field(data, "name")
    if name not in {s.name for s in list_mcp_servers()}:
        _flash(request, "error", "Unknown MCP server.")
    else:
        set_mcp_server_enabled(name, _field(data, "value") == "on")
        _flash(request, "ok", f"{name} updated.")
    raise _redirect("/tools")


# Personas ---------------------------------------------------------------------

async def personas_page(request: web.Request) -> web.Response:
    from bananabot import persona_manager as pm

    session: Session = request[REQ_SESSION]
    default_id = pm.get_global_default_persona_id()
    voice_id = pm.get_voice_persona_id()
    parts = ['<div class=actions><a class="btn filled" href="/personas/edit">+ New persona</a></div>']
    rows = []
    for p in pm.list_personas():
        tags = []
        if p.id == default_id:
            tags.append(_chip("default", "tonal"))
        if p.id == voice_id:
            tags.append(_chip("voice", "tonal"))
        if p.is_builtin:
            tags.append(_chip("built-in"))
        controls = [
            _post_form(session, "/personas/default", f'<input type=hidden name=id value="{e(p.id)}">{_button("Make default", "outlined")}'),
            _post_form(session, "/personas/voice", f'<input type=hidden name=id value="{e(p.id)}">{_button("Use for voice", "outlined")}'),
        ]
        if not p.is_builtin:
            controls.append(f'<a class="btn text" href="/personas/edit?id={e(p.id)}">Edit</a>')
        rows.append(_row(
            p.display_label, e(p.description), "".join(controls), emoji=p.icon or "🎭",
            tags=f'<span class=tags>{"".join(tags)}</span>' if tags else "",
        ))
    parts.append(_card("Personas", "".join(rows)))
    if voice_id:
        parts.append(_post_form(
            session, "/personas/voice",
            f'<input type=hidden name=id value="">{_button("Voice follows the default again", "outlined")}',
        ))
    return _page(session, "Personas", "".join(parts), current="/personas")


async def persona_edit(request: web.Request) -> web.Response:
    from bananabot import persona_manager as pm

    session: Session = request[REQ_SESSION]
    pid = request.query.get("id", "")
    persona = pm.get_persona(pid) if pid else None
    if pid and (persona is None or persona.is_builtin):
        _flash(request, "error", "That persona can't be edited.")
        raise _redirect("/personas")
    if persona:
        id_input = (
            f'<div class=field><span class=label>ID</span><input type=hidden name=id value="{e(persona.id)}">'
            f"<code>{e(persona.id)}</code></div>"
        )
    else:
        id_input = _text_input(
            "id", "ID", hint="Letters, digits, - and _ only.",
            extra='required maxlength=64 pattern="[A-Za-z0-9_\\-]+" autocapitalize=none spellcheck=false',
        )
    form = (
        id_input
        + _text_input("name", "Name", persona.name if persona else "", extra="required maxlength=80")
        + _text_input("icon", "Icon", persona.icon if persona else "🎭", extra="maxlength=16")
        + _text_input("description", "Description", persona.description if persona else "", extra="maxlength=300")
        + '<div class=field><label for=f-system_prompt>System prompt</label>'
        f'<textarea id=f-system_prompt name=system_prompt required maxlength={MAX_PERSONA_PROMPT}>'
        f'{e(persona.system_prompt if persona else "")}</textarea></div>'
        + f'<div class=actions>{_button("Save", "filled")}<a class="btn text" href="/personas">Cancel</a></div>'
    )
    content = _card("Persona" if persona else "New persona", _post_form(session, "/personas/save", form))
    if persona:
        content += _post_form(
            session, "/personas/delete",
            f'<input type=hidden name=id value="{e(persona.id)}">{_button("Delete this persona", "outlined", cls="danger")}',
            confirm="confirm-delete",
        )
        # Without JS the form posts directly; with it, this dialog asks first.
        content += _confirm_dialog(
            "confirm-delete", "Delete this persona?",
            f"{persona.display_label} will be removed permanently. This cannot be undone.", "Delete",
        )
    return _page(session, "Edit persona" if persona else "New persona", content, current="/personas")


async def persona_save(request: web.Request) -> web.Response:
    from bananabot import persona_manager as pm

    data = await request.post()
    prompt = _field(data, "system_prompt")
    if len(prompt) > MAX_PERSONA_PROMPT:
        _flash(request, "error", f"The system prompt is limited to {MAX_PERSONA_PROMPT} characters.")
        raise _redirect("/personas")
    if not _field(data, "id").strip() or not _field(data, "name").strip() or not prompt.strip():
        _flash(request, "error", "ID, name and system prompt are required.")
        raise _redirect("/personas")
    try:
        saved = pm.save_custom_persona(
            _field(data, "id"), _field(data, "name"), _field(data, "description"), prompt, _field(data, "icon")
        )
    except (ValueError, OSError) as exc:
        _flash(request, "error", str(exc))
    else:
        _flash(request, "ok", f"Saved persona {saved.name}.")
    raise _redirect("/personas")


async def persona_delete(request: web.Request) -> web.Response:
    from bananabot import persona_manager as pm

    data = await request.post()
    try:
        deleted = pm.delete_custom_persona(_field(data, "id"))
        _flash(request, "ok" if deleted else "error", "Persona deleted." if deleted else "No such persona.")
    except (ValueError, OSError) as exc:
        _flash(request, "error", str(exc))
    raise _redirect("/personas")


async def persona_default(request: web.Request) -> web.Response:
    from bananabot import persona_manager as pm

    data = await request.post()
    try:
        pm.set_global_default_persona(_field(data, "id"))
        _flash(request, "ok", "Default persona updated.")
    except ValueError as exc:
        _flash(request, "error", str(exc))
    raise _redirect("/personas")


async def persona_voice(request: web.Request) -> web.Response:
    from bananabot import persona_manager as pm

    data = await request.post()
    try:
        pm.set_voice_persona(_field(data, "id") or None)
        _flash(request, "ok", "Voice persona updated.")
    except ValueError as exc:
        _flash(request, "error", str(exc))
    raise _redirect("/personas")


# Model targets ----------------------------------------------------------------

def _bot_client(request: web.Request) -> Any:
    return getattr(request.app[APP_BOT], "client", None)


async def models_page(request: web.Request) -> web.Response:
    from bananabot.model_cache import model_cache
    from bananabot.model_targets import TARGET_KINDS, targets

    session: Session = request[REQ_SESSION]
    client = _bot_client(request)
    parts = ['<p class=support>The catalog fills in the background; reload after Refresh. You can also type a model name.</p>']
    for kind in TARGET_KINDS:
        try:
            info = targets.info(kind)
            catalog = model_cache.get_cached_available_sync(kind, client)
        except Exception as exc:
            parts.append(_card(kind, f'<p class=support>unavailable: {e(exc)}</p>'))
            continue
        listing = f"models-{kind}"
        options = "".join(f'<option value="{e(m)}">' for m in catalog[:500])
        hidden = f'<input type=hidden name=kind value="{e(kind)}">'
        load = (
            f'<div class=field><label for="model-{e(kind)}">Model name</label>'
            f'<input type=text id="model-{e(kind)}" name=model list="{listing}" placeholder="model name" '
            f'autocomplete=off autocapitalize=none spellcheck=false>'
            f"<datalist id=\"{listing}\">{options}</datalist></div>"
            f'{_button("Load", "filled")}'
        )
        parts.append(_card(info.title, (
            f'<p class="support intro">{e(info.provider.display_label)} · {e(info.describe)}</p>'
            f'<p>Current model: <code>{e(info.model or "none")}</code></p>'
            + _post_form(session, "/models/select", hidden + load, cls="inline-form")
            + '<div class=actions>'
            + _post_form(session, "/models/clear", hidden + _button("Clear", "outlined", cls="danger"))
            + _post_form(session, "/models/refresh", hidden + _button("Refresh catalog", "text"))
            + "</div>"
        )))
    return _page(session, "Model targets", "".join(parts), current="/models")


def _valid_kind(request_data: Any) -> str | None:
    from bananabot.model_targets import TARGET_KINDS

    kind = _field(request_data, "kind")
    return kind if kind in TARGET_KINDS else None


async def models_select(request: web.Request) -> web.Response:
    from bananabot.model_targets import targets

    data = await request.post()
    kind = _valid_kind(data)
    if kind is None:
        _flash(request, "error", "Unknown model target.")
    else:
        ok, message = await targets.select_model(kind, _field(data, "model"), client=_bot_client(request))
        _flash(request, "ok" if ok else "error", message)
    raise _redirect("/models")


async def models_clear(request: web.Request) -> web.Response:
    from bananabot.model_targets import targets

    data = await request.post()
    kind = _valid_kind(data)
    if kind is None:
        _flash(request, "error", "Unknown model target.")
    else:
        ok, message = await targets.clear_model(kind, client=_bot_client(request))
        _flash(request, "ok" if ok else "error", message)
    raise _redirect("/models")


async def models_refresh(request: web.Request) -> web.Response:
    from bananabot.model_cache import model_cache

    data = await request.post()
    kind = _valid_kind(data)
    if kind is None:
        _flash(request, "error", "Unknown model target.")
    else:
        try:
            found = await model_cache.get_available_models(kind, _bot_client(request), force_refresh=True)
            _flash(request, "ok", f"{len(found)} model(s) found for {kind}.")
        except Exception as exc:
            _flash(request, "error", f"Could not refresh the catalog: {exc}")
    raise _redirect("/models")


# Providers --------------------------------------------------------------------

async def providers_page(request: web.Request) -> web.Response:
    from bananabot.provider_manager import list_providers

    session: Session = request[REQ_SESSION]
    parts = ['<div class=actions><a class="btn filled" href="/providers/edit">+ New provider</a></div>']
    rows = []
    for p in list_providers():
        has_key = bool(p.api_key)
        edit = "" if p.is_builtin else f'<a class="btn text" href="/providers/edit?id={e(p.id)}">Edit</a>'
        rows.append(_row(
            p.display_label,
            f'{e(p.engine)} · {e(p.root_url)} · API key: {"set" if has_key else "none"}',
            edit, icon="cloud",
            tags=f'<span class=tags>{_chip("built-in" if p.is_builtin else "custom", "" if p.is_builtin else "tonal")}</span>',
        ))
    parts.append(_card("Providers", "".join(rows)))
    return _page(session, "Providers", "".join(parts), current="/providers")


async def provider_edit(request: web.Request) -> web.Response:
    from bananabot.engines import _ENGINES
    from bananabot.provider_manager import get_provider

    session: Session = request[REQ_SESSION]
    pid = request.query.get("id", "")
    provider = get_provider(pid) if pid else None
    if pid and (provider is None or provider.is_builtin):
        _flash(request, "error", "That provider can't be edited.")
        raise _redirect("/providers")
    current_engine = provider.engine if provider else "openai"
    engines = "".join(
        f'<option value="{e(name)}"{" selected" if name == current_engine else ""}>{e(name)}</option>'
        for name in _ENGINES
    )
    if provider:
        id_input = (
            f'<div class=field><span class=label>ID</span><input type=hidden name=id value="{e(provider.id)}">'
            f"<code>{e(provider.id)}</code></div>"
        )
    else:
        id_input = _text_input(
            "id", "ID", hint="Letters, digits, - and _ only.",
            extra='required maxlength=64 pattern="[A-Za-z0-9_\\-]+" autocapitalize=none spellcheck=false',
        )
    # The stored key is never put back into the page: blank keeps it.
    key_hint = "A key is saved. Leave blank to keep it." if provider and provider.api_key else "No key saved."
    clear_box = (
        '<label><input type=checkbox name=clear_api_key value=1> remove the saved key</label>'
        if provider and provider.api_key
        else ""
    )
    form = (
        id_input
        + _text_input("name", "Name", provider.name if provider else "", extra="required maxlength=80")
        + _text_input("icon", "Icon", provider.icon if provider else "🔌", extra="maxlength=16")
        + f'<div class=field><label for=f-engine>Engine</label><select id=f-engine name=engine data-md=select>{engines}</select></div>'
        + _text_input(
            "host", "Address", provider.root_url if provider else "",
            extra='required maxlength=300 placeholder="http://host:1234" inputmode=url autocapitalize=none spellcheck=false',
        )
        # Write-only: a plain password field (never a Material one, so password
        # managers see it) that is never filled in from the stored key.
        + _text_input(
            "api_key", "API key (write-only)", hint=key_hint, type="password", md=False,
            extra="autocomplete=new-password",
        )
        + clear_box
        + f'<div class=actions>{_button("Save", "filled")}<a class="btn text" href="/providers">Cancel</a></div>'
    )
    content = _card("Provider" if provider else "New provider", _post_form(session, "/providers/save", form))
    if provider:
        content += _post_form(
            session, "/providers/delete",
            f'<input type=hidden name=id value="{e(provider.id)}">{_button("Delete this provider", "outlined", cls="danger")}',
            confirm="confirm-delete",
        )
        content += _confirm_dialog(
            "confirm-delete", "Delete this provider?",
            f"{provider.display_label} will be removed permanently. This cannot be undone.", "Delete",
        )
    return _page(session, "Edit provider" if provider else "New provider", content, current="/providers")


async def provider_save(request: web.Request) -> web.Response:
    from bananabot.engines import _ENGINES
    from bananabot.model_targets import targets
    from bananabot.provider_manager import get_provider, save_custom_provider

    data = await request.post()
    slug = _field(data, "id").strip()
    existing = get_provider(slug) if slug else None
    if existing is not None and existing.is_builtin:
        _flash(request, "error", f"'{slug}' is a built-in provider.")
        raise _redirect("/providers")
    engine = _field(data, "engine").strip().lower()
    if engine not in _ENGINES:
        engine = "openai"
    api_key = _field(data, "api_key").strip()
    if not api_key and existing is not None and not _field(data, "clear_api_key"):
        api_key = existing.api_key
    try:
        saved = save_custom_provider(
            id=slug, name=_field(data, "name"), engine=engine, host=_field(data, "host"),
            api_key=api_key, icon=_field(data, "icon"),
            default_model=existing.default_model if existing else None,
        )
        # Targets already on this provider pick up the edit, as in the Discord panel.
        await targets.on_provider_saved(saved.id, bot=request.app[APP_BOT])
    except Exception as exc:
        _flash(request, "error", f"Could not save the provider: {exc}")
    else:
        _flash(request, "ok", f"Saved provider {saved.name}.")
    raise _redirect("/providers")


async def provider_delete(request: web.Request) -> web.Response:
    from bananabot.model_targets import targets
    from bananabot.provider_manager import delete_custom_provider

    data = await request.post()
    pid = _field(data, "id")
    try:
        delete_custom_provider(pid)
        await targets.on_provider_deleted(pid, bot=request.app[APP_BOT])
        _flash(request, "ok", "Provider deleted.")
    except Exception as exc:
        _flash(request, "error", str(exc))
    raise _redirect("/providers")


# Static assets ----------------------------------------------------------------

async def static_file(request: web.Request) -> web.Response:
    name, content_type = _STATIC_FILES[request.path]
    try:
        body = (_STATIC_DIR / name).read_bytes()
    except OSError:
        raise web.HTTPNotFound()
    return web.Response(body=body, headers={"Content-Type": content_type})


# ── App & server ──────────────────────────────────────────────────────────────

def create_app(
    bot: Any,
    *,
    sessions: SessionStore | None = None,
    throttle: LoginThrottle | None = None,
) -> web.Application:
    app = web.Application(middlewares=[_security_middleware], client_max_size=MAX_BODY_BYTES)
    app[APP_BOT] = bot
    app[APP_SESSIONS] = sessions or SessionStore()
    app[APP_THROTTLE] = throttle or LoginThrottle()
    app.on_response_prepare.append(_apply_headers)
    app.add_routes([
        *(web.get(path, static_file) for path in _STATIC_FILES),
        web.get("/login", login_get), web.post("/login", login_post), web.post("/logout", logout_post),
        web.get("/", overview), web.post("/switch", switch_post),
        web.post("/lockdown", lockdown_post), web.post("/thinking", thinking_post),
        web.get("/settings", settings_page), web.post("/settings", settings_post),
        web.get("/tools", tools_page), web.post("/tools/family", family_post), web.post("/tools/mcp", mcp_post),
        web.get("/personas", personas_page), web.get("/personas/edit", persona_edit),
        web.post("/personas/save", persona_save), web.post("/personas/delete", persona_delete),
        web.post("/personas/default", persona_default), web.post("/personas/voice", persona_voice),
        web.get("/models", models_page), web.post("/models/select", models_select),
        web.post("/models/clear", models_clear), web.post("/models/refresh", models_refresh),
        web.get("/providers", providers_page), web.get("/providers/edit", provider_edit),
        web.post("/providers/save", provider_save), web.post("/providers/delete", provider_delete),
    ])
    return app


class WebAdminServer:
    """Owns the listening socket and keeps it matching the persisted settings."""

    def __init__(self, bot: Any) -> None:
        self.bot = bot
        self._runner: web.AppRunner | None = None
        self._bound: tuple[str, int] | None = None
        self._sessions = SessionStore()
        self._lock = asyncio.Lock()

    @property
    def running(self) -> bool:
        return self._runner is not None

    async def reconcile(self) -> None:
        """Start, stop or move the server to match enable flag and port.

        Sessions are cleared whenever the token changes (the fingerprint check
        in SessionStore) and on every stop, so a disabled page keeps nothing.
        """
        async with self._lock:
            wanted = (web_settings.bind_host(), web_settings.port()) if web_settings.is_enabled() else None
            if self._bound == wanted and (wanted is None) == (self._runner is None):
                return
            await self._stop_locked()
            if wanted is None:
                return
            host, port = wanted
            runner = web.AppRunner(create_app(self.bot, sessions=self._sessions), access_log=None)
            try:
                await runner.setup()
                await web.TCPSite(runner, host, port).start()
            except OSError as exc:
                log.error(f"Web admin could not listen on {host}:{port}: {exc}")
                await runner.cleanup()
                return
            self._runner, self._bound = runner, wanted
            log.info(f"Web admin listening on {host}:{port}.")

    async def stop(self) -> None:
        async with self._lock:
            await self._stop_locked()

    async def _stop_locked(self) -> None:
        if self._runner is not None:
            await self._runner.cleanup()
            log.info("Web admin stopped.")
        self._runner, self._bound = None, None
        self._sessions.clear()
