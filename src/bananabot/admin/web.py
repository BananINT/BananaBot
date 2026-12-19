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
  - the only script is the served /static/admin.js (a module, no inline script
    at all); Roboto from Google Fonts is the one outside resource the CSP allows.
    Icons are inline SVG (admin.icons) and every control is native, so every page
    works without the script or the font, and a LAN with no internet still gets
    a usable page. A strict CSP, no-store caching and
    anti-framing headers go on every response;
  - everything rendered is HTML-escaped; GETs never change anything.
The token and password are never rendered, logged or placed in a URL.
"""
from __future__ import annotations

import asyncio
import hashlib
import hmac
import html
import re
import secrets
import time
from collections import deque
from pathlib import Path
from typing import Any, Awaitable, Callable
from urllib.parse import quote, urlsplit

from aiohttp import web

from bananabot import runtime_settings
from bananabot.admin import registry, web_settings
from bananabot.admin.icons import DEFAULT_ICON, ICON, VIEW_BOX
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
)

# (path, label, Material Symbols icon)
_NAV = (
    ("/", "Overview", "dashboard"),
    ("/social", "Social", "forum"),
    ("/models", "Models", "psychology"),
    ("/tools", "Tools & MCP", "build"),
    ("/personas", "Personas", "theater_comedy"),
    ("/settings", "Settings", "tune"),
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


_KIND_ICONS = {
    "chat": "chat", "image": "image", "embedding": "database",
    "transcription": "hearing", "speech": "record_voice_over", "music": "music_note",
}

# Pages a form may send the admin back to after a POST. Fixed list, compared
# exactly: nothing from the request is ever used as a redirect target.
_RETURN_PATHS = frozenset({"/", "/settings", "/social"})


def _icon(name: str) -> str:
    """An inline Material Symbol; an unknown name draws the default icon."""
    path = ICON.get(name) or ICON[DEFAULT_ICON]
    return f'<svg class=icon viewBox="{VIEW_BOX}" aria-hidden=true focusable=false><path d="{e(path)}"/></svg>'


def _plain(label: str) -> str:
    """A registry label without its leading emoji/symbols ("📝 Footer" -> "Footer").
    The Discord panel keeps the emoji; the web page draws icons instead."""
    return re.sub(r"^[\W_]+", "", label).strip() or label


def _return_to(data: Any, default: str) -> str:
    target = _field(data, "return_to")
    return target if target in _RETURN_PATHS else default


def _return_field(path: str) -> str:
    return f'<input type=hidden name=return_to value="{e(path)}">' if path else ""


def _button(
    text: str, kind: str = "tonal", *, name: str = "", value: str = "", cls: str = "", extra: str = "", icon: str = "",
) -> str:
    """A native submit button. `kind` (filled/tonal/outlined/text) picks the look in admin.css."""
    attrs = f' name={name} value={value}' if name else ""
    return f'<button class="btn {kind}{f" {cls}" if cls else ""}"{attrs}{extra}>{_icon(icon) if icon else ""}{e(text)}</button>'


def _link_button(text: str, href: str, kind: str = "text", *, icon: str = "") -> str:
    return f'<a class="btn {kind}" href="{e(href)}">{_icon(icon) if icon else ""}{e(text)}</a>'


def _chip(text: str, cls: str = "", *, icon: str = "") -> str:
    return f'<span class="chip{f" {cls}" if cls else ""}">{_icon(icon) if icon else ""}{e(text)}</span>'


def _row(
    label: str, support: str = "", control: str = "", *, icon: str = "", avatar: bool = False,
    label_for: str = "", tags: str = "", filter_text: str = "",
) -> str:
    """One list row: leading icon, label with supporting text, control(s).
    `avatar` puts the icon in a round tonal badge (list entries). `support`,
    `control` and `tags` are markup the caller has already escaped."""
    lead = (f'<span class=avatar>{_icon(icon)}</span>' if avatar else _icon(icon)) if icon else ""
    tag = "label" if label_for else "span"
    target = f' for="{e(label_for)}"' if label_for else ""
    data = f' data-filter="{e(filter_text.lower())}"' if filter_text else ""
    return (
        f'<div class=row{data}>{lead}<div class=grow><{tag} class=label{target}>{e(label)}</{tag}>{tags}'
        f'{f"<p class=support>{support}</p>" if support else ""}</div>'
        f'{f"<div class=control>{control}</div>" if control else ""}</div>'
    )


def _card(title: str, inner: str, *, cls: str = "", attrs: str = "", icon: str = "") -> str:
    """A card; an empty `title` draws no heading (a page's only card must not
    repeat the page title, nor a one-row card its row's label)."""
    heading = f'<h2{" class=with-icon" if icon else ""}>{_icon(icon) if icon else ""}{e(title)}</h2>' if title else ""
    return f'<section class="card{f" {cls}" if cls else ""}"{attrs}>{heading}{inner}</section>'


def _field(data: Any, name: str) -> str:
    """A form value as a string ('' if absent or an uploaded file)."""
    value = data.get(name, "")
    return value if isinstance(value, str) else ""


def _text_input(
    name: str, label: str, value: str = "", *, hint: str = "", type: str = "text", extra: str = "",
) -> str:
    """A labelled outlined field: <label for> above a native input. `label`,
    `value` and `hint` are escaped here; `extra` is code-controlled attributes."""
    hint_id = f"f-{name}-hint"
    hint_html = f'<p class=hint id="{hint_id}">{e(hint)}</p>' if hint else ""
    described = f' aria-describedby="{hint_id}"' if hint else ""
    return (
        f'<div class=field><label for="f-{name}">{e(label)}</label>'
        f'<input type={type} id="f-{name}" name={name} value="{e(value)}"{described} {extra}>'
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
    status = _chip("Lockdown", "error", icon="lock") if registry.is_locked() else ""
    logout = _post_form(session, "/logout", _button("Sign out", "text"))
    return _html(_document(
        title,
        '<a class=skip href="#main">Skip to content</a>'
        f'<header class=app-bar><span class=brand>{_icon("smart_toy")}BananaBot</span>{status}<span class=spacer></span>{logout}</header>'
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


def _toggle_form(
    session: Session, action: str, hidden: dict[str, str], on: bool, cid: str, *, confirm: str = ""
) -> str:
    """A switch as a native form: a role=switch button that posts the *next*
    state in the hidden `value`. Native, drawn by admin.css."""
    fields = "".join(f'<input type=hidden name="{e(k)}" value="{e(v)}">' for k, v in hidden.items())
    nxt = "off" if on else "on"
    button = (
        f'<button type=submit class=toggle id="{e(cid)}" role=switch aria-checked={"true" if on else "false"}>'
        f'<span class=thumb></span><span class=sr-only>Turn {nxt}</span></button>'
    )
    return _post_form(session, action, f"{fields}<input type=hidden name=value value={nxt}>{button}", confirm=confirm)


def _switch_row(session: Session, sw: registry.Switch, group: str, *, return_to: str = "", card_title: str = "") -> str:
    on = bool(sw.getter())
    cid = f"sw-{sw.key}"
    label = _plain(sw.label)
    if label.casefold() == card_title.casefold():
        label = "Enabled"  # the card is already titled with the switch's name
    hidden = {"key": sw.key, "group": group}
    if return_to:
        hidden["return_to"] = return_to
    return _row(
        label, e(sw.description), _toggle_form(session, "/switch", hidden, on, cid),
        icon=_SWITCH_ICONS.get(sw.key, "toggle_on"), label_for=cid,
    )


async def overview(request: web.Request) -> web.Response:
    session: Session = request[REQ_SESSION]
    parts: list[str] = []
    for group, title in registry.SWITCH_GROUP_TITLES.items():
        # Platform-dependent switches live on the Social page.
        rows = [
            _switch_row(session, sw, group)
            for sw in registry.switches(group) if sw.key not in registry.SOCIAL_SWITCH_KEYS
        ]
        if rows:
            parts.append(_card(title, "".join(rows)))
    locked = registry.is_locked()
    mode = registry.thinking_mode()
    options = "".join(
        f'<option value="{m}"{" selected" if m == mode else ""}>{m}</option>' for m in registry.THINKING_MODES
    )
    # Lockdown cancels work in flight, so turning it on asks first (with JS).
    parts.insert(0, _card("Controls", _row(
        "Lockdown", "Refuses every new request and cancels the ones in flight.",
        _toggle_form(session, "/lockdown", {}, locked, "sw-lockdown", confirm="" if locked else "confirm-lockdown"),
        icon="lock", label_for="sw-lockdown",
    ) + _row(
        "Thinking mode", "auto defers to the model; on and off force it.",
        _post_form(
            session, "/thinking",
            f"<select id=thinking-mode name=mode>{options}</select>{_button('Apply', 'tonal')}",
        ),
        icon="psychology", label_for="thinking-mode",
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
    back = _return_to(data, "/")
    sw = registry.find_switch(key)
    if sw is None:
        _flash(request, "error", "Unknown switch.")
        raise _redirect(back)
    sw.setter(value == "on")
    _flash(request, "ok", f"{_plain(sw.label)} turned {'on' if value == 'on' else 'off'}.")
    raise _redirect(back)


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


def _setting_row(session: Session, key: str, *, return_to: str = "", filter_text: str = "") -> str:
    """One runtime setting with its Set / Clear form."""
    v = registry.describe_setting(key)
    numeric = runtime_settings.SETTINGS[key].kind
    mode = "numeric" if numeric is int else "decimal" if numeric is float else "text"
    cid = f"setting-{key}"
    return _row(
        v.label,
        f'now <code>{e(_show(v.current))}</code> · default <code>{e(_show(v.default))}</code>'
        f' · range {e(v.minimum)} to {e(v.maximum)}',
        _post_form(
            session, "/settings",
            f'<input type=hidden name=key value="{e(key)}">{_return_field(return_to)}'
            f'<input type=text id="{e(cid)}" name=value value="{e("" if v.current is None else v.current)}" '
            f'class=num inputmode={mode} autocomplete=off autocapitalize=none spellcheck=false>'
            + _button("Set", "filled", name="action", value="set")
            + _button("Clear", "text", name="action", value="clear"),
        ),
        label_for=cid, filter_text=filter_text,
    )


def _uptime(seconds: float) -> str:
    mins, secs = divmod(int(seconds), 60)
    hours, mins = divmod(mins, 60)
    days, hours = divmod(hours, 24)
    return (f"{days}d " if days else "") + (f"{hours}h " if hours or days else "") + f"{mins}m {secs}s"


REACHABILITY_BUDGET_SECONDS = 2.0


async def _worker_states() -> dict[str, bool | None]:
    """Whether each worker answers: checked in parallel, with 2 s in total.
    None means it did not answer in time."""
    from bananabot import services

    tasks = {key: asyncio.ensure_future(services.is_reachable(key)) for key in services.SERVICES}
    if tasks:
        await asyncio.wait(tasks.values(), timeout=REACHABILITY_BUDGET_SECONDS)
    states: dict[str, bool | None] = {}
    for key, task in tasks.items():
        if not task.done():
            task.cancel()
            states[key] = None
        else:
            states[key] = False if task.exception() else bool(task.result())
    return states


async def _diagnostics_card(session: Session, bot: Any) -> str:
    import math
    import time

    from bananabot import generation, services
    from bananabot.config import config

    started = getattr(bot, "start_time", None)
    uptime = _uptime(time.time() - started) if isinstance(started, (int, float)) else "unknown"
    latency = getattr(bot, "latency", None)
    ping = f"{latency * 1000:.0f} ms" if isinstance(latency, (int, float)) and math.isfinite(latency) else "not connected"
    ops = len(generation.active_ops)
    try:
        from bananabot.rag import embedding_status

        info = embedding_status()
        if info.get("exists"):
            rag = f"{info.get('total', 0)} chunks in {info.get('collections', 0)} collections"
            if info.get("stale", 0) > 0:
                rag += f", {info['stale']} stale"
        else:
            rag = "empty or not initialised"
    except Exception:
        rag = "unavailable"
    try:
        from bananabot.voice_player import sessions as voice_sessions

        voice = voice_sessions(bot)
    except Exception:
        voice = []
    voice_lines = "; ".join(
        f"{v.guild} / {v.channel}" + (f", playing {v.now_playing}" if v.now_playing else "") for v in voice[:8]
    )
    states = await _worker_states()

    facts = (
        _row("Uptime", e(uptime), icon="monitoring")
        + _row("WebSocket latency", e(ping), icon="cloud")
        + _row("Active operations", e(f"{ops} in flight" if ops else "idle"), icon="build")
        + _row("Knowledge base", e(rag), icon="database")
        + _row("Sandbox", f"<code>{e(_safe_url(config.sandbox_host) if config.sandbox_host else 'not configured')}</code>", icon="memory")
        + _row("Voice channels", e(f"{len(voice)}" + (f": {voice_lines}" if voice_lines else "")), icon="record_voice_over")
    )
    workers = ""
    for key, svc in services.SERVICES.items():
        state = states[key]
        chip = (
            _chip("reachable", "tonal") if state else _chip("no answer", "error") if state is None else _chip("unreachable", "error")
        )
        default = " (default)" if services.is_default(key) else ""
        workers += _row(svc.label, f"<code>{e(_safe_url(services.get_service_url(key)))}</code>{e(default)}", chip, icon="hub")
    abort = _post_form(session, "/settings/abort", _button("Abort all in-flight", "outlined", cls="danger", icon="dangerous"), confirm="confirm-abort")
    leave = _post_form(session, "/settings/leave_voice", _button("Leave all voice channels", "outlined", icon="volume_off"))
    return (
        _card("Diagnostics", facts + workers + f'<div class=actions>{abort}{leave}</div>', icon="monitoring")
        + _confirm_dialog(
            "confirm-abort", "Abort everything in flight?",
            "Every running generation is cancelled now. Users are told it was cancelled by an admin.", "Abort all",
        )
    )


def _workers_card(session: Session) -> str:
    from bananabot import services

    fields = "".join(
        _text_input(
            f"worker_{key}", svc.label, services.get_service_url(key), hint=f"Default: {svc.default}",
            extra=f'maxlength=300 inputmode=url autocapitalize=none spellcheck=false placeholder="{e(svc.default)}"',
        )
        for key, svc in services.SERVICES.items()
    )
    return _card("Worker addresses", _post_form(
        session, "/settings/workers",
        f'<p class=support>Blank restores the default.</p>{fields}<div class=actions>{_button("Save", "filled")}</div>',
    ), icon="hub")


async def abort_post(request: web.Request) -> web.Response:
    from bananabot import generation

    cancelled = 0
    for key in list(generation.active_ops):
        if await generation.cancel_active_op(key, "web-admin", "the web admin page"):
            cancelled += 1
    log.info(f"Web admin cancelled {cancelled} in-flight operation(s).")
    _flash(request, "ok", f"Cancelled {cancelled} operation(s).")
    raise _redirect("/settings")


async def leave_voice_post(request: web.Request) -> web.Response:
    from bananabot.voice_player import leave_all

    try:
        left = await leave_all(request.app[APP_BOT])
    except Exception as exc:
        _flash(request, "error", f"Could not leave voice: {exc}")
    else:
        log.info(f"Web admin left {left} voice channel(s).")
        _flash(request, "ok", f"Left {left} voice channel(s).")
    raise _redirect("/settings")


async def workers_post(request: web.Request) -> web.Response:
    from bananabot import services

    data = await request.post()
    errors = []
    for key in services.SERVICES:
        value = _field(data, f"worker_{key}").strip()
        if value == services.get_service_url(key):
            continue
        try:
            services.set_service_url(key, value)
        except ValueError as exc:
            errors.append(str(exc))
    if errors:
        _flash(request, "error", " ".join(errors))
    else:
        _flash(request, "ok", "Worker addresses saved.")
    raise _redirect("/settings")


async def settings_page(request: web.Request) -> web.Response:
    session: Session = request[REQ_SESSION]
    # Rendered in place for everyone; admin.css hides it without scripting and
    # admin.js makes it filter, so nothing moves when the script loads.
    parts = [
        await _diagnostics_card(session, request.app[APP_BOT]),
        _workers_card(session),
        '<search class=search data-filter-box><label for=settings-filter>Filter settings</label>'
        '<input type=search id=settings-filter autocomplete=off autocapitalize=none spellcheck=false enterkeyhint=search></search>',
        '<p class=hint id=filter-empty role=status hidden>No settings match that filter.</p>',
        '<p class=support>Type a value and press Set, or Clear to restore the default.</p>',
    ]
    for section in registry.SETTINGS_SECTIONS:
        # The social settings live on the Social page; skip sections left empty.
        keys = [k for k in section.keys if k not in registry.SOCIAL_SETTING_KEYS]
        if not keys:
            continue
        rows = [
            _setting_row(session, key, filter_text=f"{registry.describe_setting(key).label} {key} {section.label}")
            for key in keys
        ]
        parts.append(_card(section.label, "".join(rows), attrs=" data-filter-card"))
    return _page(session, "Settings", "".join(parts), current="/settings")


async def settings_post(request: web.Request) -> web.Response:
    data = await request.post()
    key = _field(data, "key")
    back = _return_to(data, "/settings")
    allowed = {k for s in registry.SETTINGS_SECTIONS for k in s.keys}
    if key not in allowed:
        _flash(request, "error", "Unknown setting.")
        raise _redirect(back)
    if _field(data, "action") == "clear":
        registry.clear_setting(key)
        _flash(request, "ok", f"{registry.describe_setting(key).label} reset to its default.")
    elif err := registry.set_setting(key, _field(data, "value")):
        _flash(request, "error", err)
    else:
        _flash(request, "ok", f"{registry.describe_setting(key).label} updated.")
    raise _redirect(back)


# Social ------------------------------------------------------------------------

def _platform_card(platforms: list[Any]) -> str:
    rows = []
    for p in platforms:
        limits = p.limits
        facts = (
            f"{e(p.status)}<br>Message limit {limits.max_message_len:,} characters · "
            f"upload limit {limits.max_upload_bytes / (1024 * 1024):g} MB · markdown: {e(limits.markdown)}"
        )
        rows.append(_row(
            p.label, facts, icon="forum", avatar=True,
            tags=f'<span class=tags>{_chip("connected" if p.connected else "offline", "tonal" if p.connected else "")}</span>',
        ))
    return _card("Platforms", "".join(rows))


def _support_chips(platforms: list[Any], capability: str) -> str:
    chips = "".join(
        _chip(p.label, "tonal", icon="check_circle") if capability in p.capabilities else _chip(f"Not on {p.label}")
        for p in platforms
    )
    return f'<span class=tags>{chips}</span>'


def _capability_card(
    session: Session, capability: str, platforms: list[Any], switches: list[registry.Switch],
    families: list[Any], group_of: dict[str, str],
) -> str:
    info = registry.CAPABILITY_INFO[capability]
    supported = [p for p in platforms if capability in p.capabilities]
    notes = [e(info.enables)]
    if info.fallback and len(supported) < len(platforms):
        notes.append(f"Where it is missing: {e(info.fallback)}")
    if not supported:
        notes.append("No connected platform supports this; the setting is kept for when one does.")
    inner = [f'<div class=row>{_support_chips(platforms, capability)}<div class=grow><p class=support>{" ".join(notes)}</p></div></div>']
    inner += [
        _switch_row(session, sw, group_of[sw.key], return_to="/social", card_title=info.label) for sw in switches
    ]
    for fam in families:
        count = f"{fam.tool_count} tool{'s' if fam.tool_count != 1 else ''}"
        only = registry.family_platforms(fam.name)
        scope = f" · {' / '.join(sorted(n.capitalize() for n in only))} only" if only else ""
        inner.append(_row(fam.name, f"{'On' if fam.enabled else 'Off'} · {count}{scope}", icon="build"))
    if families:
        inner.append(f'<div class=actions>{_link_button("Manage in Tools & MCP", "/tools", "text", icon="build")}</div>')
    return _card(info.label, "".join(inner), icon=info.icon)


async def social_page(request: web.Request) -> web.Response:
    from bananabot.platform.running import running_platforms
    from bananabot.tools import TOOL_FAMILIES
    from bananabot.tools.families import list_families

    session: Session = request[REQ_SESSION]
    back = "/social"
    platforms = running_platforms(request.app[APP_BOT])
    switches = {sw.key: sw for g in registry.SWITCH_GROUP_TITLES for sw in registry.switches(g)}
    group_of = {sw.key: g for g in registry.SWITCH_GROUP_TITLES for sw in registry.switches(g)}
    family_info = {f.name: f for f in list_families(TOOL_FAMILIES)}

    def switch(key: str) -> str:
        return _switch_row(session, switches[key], group_of[key], return_to=back)

    conversation = (
        switch("bot_replies") + switch("banter")
        + "".join(_setting_row(session, k, return_to=back) for k in ("banter_chance", "banter_min_messages", "banter_cooldown_seconds"))
        + "".join(_setting_row(session, k, return_to=back) for k in ("message_record_per_conversation", "message_record_retention_days"))
        + "<p class=support>The message record is what platforms without history are read from.</p>"
    )
    parts = [_platform_card(platforms), _card("Conversation", conversation, icon="chat_bubble")]

    plain: list[str] = []
    for capability, info in registry.CAPABILITY_INFO.items():
        cap_switches = registry.switches_requiring(capability)
        cap_families = [family_info[n] for n in registry.families_requiring(capability) if n in family_info]
        if cap_switches or cap_families:
            parts.append(_capability_card(session, capability, platforms, cap_switches, cap_families, group_of))
        else:
            plain.append(_row(
                info.label, e(info.enables), icon=info.icon, tags=_support_chips(platforms, capability),
            ))
    if plain:
        parts.append(_card("Other capabilities", "".join(plain), icon="tune"))
    return _page(session, "Social", "".join(parts), current="/social")


# Tools & MCP -----------------------------------------------------------------

_MCP_NAME = re.compile(r"^[A-Za-z0-9_-]{1,50}$")
_ENV_KEY = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_HEADER_KEY = re.compile(r"^[!#$%&'*+.^_`|~0-9A-Za-z-]+$")
_MASKED_PASSWORD = ":***@"


def _safe_url(url: str) -> str:
    """A URL for display: no credentials, no query string (either may be a token)."""
    try:
        parts = urlsplit(url)
        host = parts.hostname or ""
        if ":" in host:
            host = f"[{host}]"
        netloc = host + (f":{parts.port}" if parts.port else "")
    except ValueError:
        return "(unreadable URL)"
    shown = f"{parts.scheme}://{netloc}{parts.path}" if netloc else "(unreadable URL)"
    return shown + ("?…" if parts.query or parts.fragment else "")


def _parse_pairs(text: str, *, colon: bool) -> tuple[dict[str, str], str]:
    """KEY=value lines (headers may also be `Name: value`) -> (pairs, error).
    An error names the line number only, never its content: it may be a secret."""
    pairs: dict[str, str] = {}
    key_ok = _HEADER_KEY if colon else _ENV_KEY
    for number, raw in enumerate(text.splitlines(), 1):
        line = raw.strip()
        if not line:
            continue
        cuts = [i for i in (line.find("="), line.find(":") if colon else -1) if i > 0]
        key = line[:min(cuts)].strip() if cuts else ""
        if not cuts or not key_ok.match(key):
            return {}, f"Line {number} is not a valid {'Name: value' if colon else 'KEY=value'} pair."
        pairs[key] = line[min(cuts) + 1:].strip()
    return pairs, ""


def _mcp_status(cfg: Any, name: str) -> tuple[str, str]:
    """(one-line description, transport label) of a stored server, without its secrets."""
    if cfg is not None and cfg.url:
        return _safe_url(cfg.url), "HTTP/SSE"
    if cfg is not None and cfg.command:
        return " ".join([cfg.command, *cfg.args]), "stdio"
    return "no command or URL", "unconfigured"


async def tools_page(request: web.Request) -> web.Response:
    from bananabot import mcp_client
    from bananabot.mcp_client import list_mcp_servers
    from bananabot.tools import TOOL_FAMILIES, music_tools
    from bananabot.tools.families import is_family_enabled, list_families, voice_families

    session: Session = request[REQ_SESSION]
    families = list_families(TOOL_FAMILIES)
    fam_boxes = "".join(
        f'<label><input type=checkbox name=enabled value="{e(fam.name)}"{" checked" if fam.enabled else ""}> '
        f'{e(fam.name)} ({fam.tool_count}){f" · {e(fam.status_note)}" if fam.status_note else ""}</label>'
        for fam in families
    )
    parts = [_card("Built-in tool families", _post_form(
        session, "/tools/families",
        "<p class=support>The tool families the bot may use in chat. Unticked families are off everywhere, voice included.</p>"
        f'<div class=checks>{fam_boxes}</div><div class=actions>{_button("Save", "filled")}</div>',
    ), icon="build")]

    # MCP servers
    servers = list_mcp_servers()
    mcp_rows = []
    for srv in servers:
        cfg = mcp_client.mcp_manager.configs.get(srv.name)
        detail, transport = _mcp_status(cfg, srv.name)
        connected = srv.name in mcp_client.mcp_manager.sessions
        tags = [_chip(transport, "tonal"), _chip("connected" if connected else "not connected", "" if connected else "error")]
        if srv.admin_only:
            tags.append(_chip("admin-only"))
        name_hidden = f'<input type=hidden name=name value="{e(srv.name)}">'
        controls = (
            _toggle_form(session, "/tools/mcp", {"name": srv.name}, srv.enabled, f"mcp-{srv.name}")
            + _link_button("Edit", f"/tools/mcp/edit?name={quote(srv.name, safe='')}", "text", icon="edit")
            + _post_form(
                session, "/tools/mcp/delete",
                name_hidden + _button("Delete", "text", cls="danger", icon="delete"),
                confirm="confirm-mcp-delete",
            )
        )
        mcp_rows.append(_row(
            srv.name, f"<code>{e(detail)}</code> · {srv.tool_count} tools", controls,
            icon="dns", avatar=True, label_for=f"mcp-{srv.name}", tags=f'<span class=tags>{"".join(tags)}</span>',
        ))
    mcp_inner = (
        f'<div class=actions>{_link_button("Add MCP server", "/tools/mcp/edit", "filled", icon="add")}</div>'
        + ("".join(mcp_rows) or "<p class=support>No MCP servers configured.</p>")
    )
    if servers:
        mcp_inner += _confirm_dialog(
            "confirm-mcp-delete", "Delete this MCP server?",
            "It is disconnected and its configuration, including any stored secrets, is removed permanently.", "Delete",
        )
    parts.append(_card("MCP servers", mcp_inner, icon="dns"))

    # Voice tool families
    chosen = voice_families()
    boxes = "".join(
        f'<label><input type=checkbox name=family value="{e(name)}"{" checked" if name in chosen else ""}> '
        f'{e(name)} ({len(tools)}){"" if is_family_enabled(name) else " · off globally"}</label>'
        for name, tools in TOOL_FAMILIES.items()
    )
    parts.append(_card("Voice tool families", _post_form(
        session, "/tools/voice",
        "<p class=support>The tool families the live voice model may use. None ticked means no tools in voice.</p>"
        f'<div class=checks>{boxes}</div><div class=actions>{_button("Save", "filled")}</div>',
    ), icon="record_voice_over"))

    # Outbound proxies
    from bananabot.outbound_proxy import _redact, proxies

    shown = "\n".join(_redact(u) for u in proxies())
    parts.append(_card("Outbound proxies", _post_form(
        session, "/tools/proxies",
        '<div class="field"><label for=f-proxies>Proxy URLs, one per line</label>'
        f'<textarea id=f-proxies name=proxies class=short maxlength=4000 autocomplete=off autocapitalize=none '
        f'spellcheck=false placeholder="socks5://10.0.0.2:1080">{e(shown)}</textarea>'
        '<p class=hint>Blank means direct connections. A saved password shows as ***; '
        "leave a line as it is to keep its password.</p></div>"
        f'<div class=actions>{_button("Save", "filled")}</div>',
    ), icon="hub"))

    # Music library
    from bananabot.config import DEFAULT_MUSIC_MANIFEST_URL

    current = music_tools.get_music_library()
    kind = "local" if current == music_tools.LOCAL else "default" if current == DEFAULT_MUSIC_MANIFEST_URL else "custom"
    files = len(music_tools.local_music_files())
    choices = (
        ("default", "BananINT library"),
        ("local", f"Local folder ({files} file{'s' if files != 1 else ''} in {music_tools.MUSIC_DIR})"),
        ("custom", "Custom manifest URL"),
    )
    options = "".join(
        f'<option value="{k}"{" selected" if k == kind else ""}>{e(label)}</option>' for k, label in choices
    )
    parts.append(_card("Music library", _post_form(
        session, "/tools/music",
        f'<div class=field><label for=f-music-choice>Source</label><select id=f-music-choice name=choice>{options}</select></div>'
        + _text_input(
            "music_url", "Manifest URL", current if kind == "custom" else "",
            hint="Used for a custom manifest: a JSON file listing tracks.",
            extra='maxlength=300 inputmode=url autocapitalize=none spellcheck=false placeholder="https://example.com/audio/manifest.json"',
        )
        + f'<div class=actions>{_button("Save", "filled")}</div>',
    ), icon="music_note"))
    return _page(session, "Tools & MCP", "".join(parts), current="/tools")


async def families_post(request: web.Request) -> web.Response:
    from bananabot.tools import TOOL_FAMILIES
    from bananabot.tools.families import is_family_enabled, set_family_enabled

    data = await request.post()
    chosen = {v for v in data.getall("enabled", []) if isinstance(v, str) and v in TOOL_FAMILIES}
    for name in TOOL_FAMILIES:
        if is_family_enabled(name) != (name in chosen):
            set_family_enabled(name, name in chosen)
    _flash(request, "ok", f"Tool families saved ({len(chosen)} of {len(TOOL_FAMILIES)} on).")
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


def _secret_field(name: str, label: str, kind: str, stored: dict[str, str], hint: str) -> str:
    """A write-only KEY=value textarea. Only the stored key *names* are shown."""
    state = f"Set: {', '.join(sorted(stored))}. " if stored else "None set. "
    clear = (
        f'<label><input type=checkbox name=clear_{name} value=1> remove all saved {e(kind)}</label>' if stored else ""
    )
    return (
        f'<div class=field><label for="f-{name}">{e(label)} (write-only)</label>'
        f'<textarea id="f-{name}" name={name} class=short maxlength=4000 autocomplete=off autocapitalize=none '
        f'spellcheck=false></textarea><p class=hint>{e(state + hint)}</p>{clear}</div>'
    )


async def mcp_edit(request: web.Request) -> web.Response:
    from bananabot import mcp_client

    session: Session = request[REQ_SESSION]
    name = request.query.get("name", "")
    cfg = mcp_client.mcp_manager.configs.get(name) if name else None
    if name and cfg is None:
        _flash(request, "error", "That MCP server doesn't exist.")
        raise _redirect("/tools")
    is_url = bool(cfg and cfg.url)
    if cfg is not None:
        name_input = (
            f'<div class=field><span class=label>Name</span><input type=hidden name=name value="{e(name)}">'
            f'<input type=hidden name=editing value=1><code>{e(name)}</code></div>'
        )
    else:
        name_input = _text_input(
            "name", "Name", hint="Letters, digits, - and _ only.",
            extra='required maxlength=50 pattern="[A-Za-z0-9_\\-]+" autocapitalize=none spellcheck=false',
        )

    def radio(value: str, label: str) -> str:
        checked = " checked" if (value == "url") == is_url else ""
        return f'<label><input type=radio name=transport value={value}{checked}> {e(label)}</label>'

    form = (
        name_input
        + f'<fieldset class=field><legend>Transport</legend>{radio("command", "Command (stdio)")}{radio("url", "URL (HTTP or SSE)")}</fieldset>'
        + _text_input(
            "command", "Command", (cfg.command or "") if cfg else "", hint="For the command transport, e.g. npx.",
            extra="maxlength=200 autocapitalize=none spellcheck=false",
        )
        + '<div class=field><label for=f-args>Arguments</label>'
        f'<textarea id=f-args name=args class=short maxlength=2000 autocapitalize=none spellcheck=false>'
        f'{e(chr(10).join(cfg.args) if cfg else "")}</textarea><p class=hint>One argument per line.</p></div>'
        + _text_input(
            "url", "URL", _safe_url(cfg.url) if cfg and cfg.url else "",
            hint="For the URL transport; a path ending in /sse uses SSE. "
                 + ("The saved URL is shown without its query string: re-enter it in full to change it." if is_url else ""),
            extra="maxlength=300 inputmode=url autocapitalize=none spellcheck=false",
        )
        + _secret_field("env", "Environment variables", "variables", dict(cfg.env) if cfg else {},
                        "One KEY=value per line. Blank keeps what is saved; new keys are added or replaced.")
        + _secret_field("headers", "HTTP headers", "headers", dict(cfg.headers) if cfg else {},
                        "One Name: value (or Name=value) per line. Blank keeps what is saved.")
        + f'<label><input type=checkbox name=admin_only value=1{" checked" if cfg and cfg.admin_only else ""}> '
        "admin-only: users cannot switch this server per request</label>"
        + f'<div class=actions>{_button("Save", "filled")}<a class="btn text" href="/tools">Cancel</a></div>'
    )
    content = _card("", _post_form(session, "/tools/mcp/save", form))
    return _page(session, "Edit MCP server" if cfg else "Add MCP server", content, current="/tools")


async def mcp_save(request: web.Request) -> web.Response:
    from bananabot import mcp_client
    from bananabot.mcp_client import McpServerConfig, add_or_update_mcp_server

    data = await request.post()
    name = _field(data, "name").strip()
    existing = mcp_client.mcp_manager.configs.get(name)
    if existing is not None and _field(data, "editing") != "1":
        _flash(request, "error", f"An MCP server named {name} already exists; edit it instead.")
        raise _redirect("/tools")
    if not _MCP_NAME.match(name):
        _flash(request, "error", "The name must be 1 to 50 letters, digits, - or _.")
        raise _redirect("/tools")
    is_url = _field(data, "transport") == "url"
    command, url = _field(data, "command").strip(), _field(data, "url").strip()
    args = [a.strip() for a in _field(data, "args").splitlines() if a.strip()]
    if is_url:
        parts = urlsplit(url)
        if parts.scheme not in ("http", "https") or not parts.hostname:
            _flash(request, "error", "The URL must start with http:// or https://.")
            raise _redirect("/tools")
        # The page shows the URL without its query: an unchanged display value keeps the stored one.
        if existing is not None and existing.url and url == _safe_url(existing.url):
            url = existing.url
    elif not command or command.startswith(("http://", "https://")) or "\n" in command:
        _flash(request, "error", "Enter the command to run (a URL belongs in the URL transport).")
        raise _redirect("/tools")
    # Secrets: blank keeps the stored ones, new keys merge in, "remove all" clears.
    kept_env = {} if _field(data, "clear_env") else dict(existing.env) if existing else {}
    kept_headers = {} if _field(data, "clear_headers") else dict(existing.headers) if existing else {}
    new_env, err_env = _parse_pairs(_field(data, "env"), colon=False)
    new_headers, err_headers = _parse_pairs(_field(data, "headers"), colon=True)
    if err := err_env or err_headers:
        _flash(request, "error", err)
        raise _redirect("/tools")
    cfg = McpServerConfig(
        command=None if is_url else command,
        url=url if is_url else None,
        args=[] if is_url else args,
        env={} if is_url else {**kept_env, **new_env},
        headers={**kept_headers, **new_headers} if is_url else {},
        admin_only=bool(_field(data, "admin_only")),
    )
    try:
        error = await add_or_update_mcp_server(name, cfg)
    except Exception as exc:
        _flash(request, "error", f"Could not save the MCP server: {exc}")
        raise _redirect("/tools")
    if error is None:
        count = sum(1 for server, _tool in mcp_client.mcp_manager.tool_map.values() if server == name)
        _flash(request, "ok", f"Saved {name} and connected ({count} tools).")
    else:
        _flash(request, "error", f"Saved {name}, but could not connect: {error[:500]}")
    raise _redirect("/tools")


async def mcp_delete(request: web.Request) -> web.Response:
    from bananabot import mcp_client

    data = await request.post()
    name = _field(data, "name")
    if name not in mcp_client.mcp_manager.configs:
        _flash(request, "error", "Unknown MCP server.")
    else:
        try:
            await mcp_client.delete_mcp_server(name)
            _flash(request, "ok", f"Deleted {name}.")
        except Exception as exc:
            _flash(request, "error", f"Could not delete the MCP server: {exc}")
    raise _redirect("/tools")


async def voice_families_post(request: web.Request) -> web.Response:
    from bananabot.tools import TOOL_FAMILIES
    from bananabot.tools.families import set_voice_families

    data = await request.post()
    chosen = {v for v in data.getall("family", []) if isinstance(v, str) and v in TOOL_FAMILIES}
    set_voice_families(chosen)
    _flash(request, "ok", f"Voice tool families saved ({len(chosen)} chosen).")
    raise _redirect("/tools")


async def proxies_post(request: web.Request) -> web.Response:
    from bananabot.outbound_proxy import _redact, proxies, set_proxies

    data = await request.post()
    # The page shows passwords as ***: a line left as shown gets its real URL back.
    originals = {_redact(u): u for u in proxies()}
    lines = []
    for raw in _field(data, "proxies").replace(",", "\n").splitlines():
        line = raw.strip()
        if _MASKED_PASSWORD in line and line not in originals:
            _flash(request, "error", "A proxy line has a masked password (***) that matches no saved proxy; type the real password.")
            raise _redirect("/tools")
        lines.append(originals.get(line, line))
    if err := set_proxies("\n".join(lines)):
        _flash(request, "error", err)
    else:
        _flash(request, "ok", "Outbound proxies saved.")
    raise _redirect("/tools")


async def music_post(request: web.Request) -> web.Response:
    from bananabot.tools.music_tools import LOCAL, set_music_library

    data = await request.post()
    choice = _field(data, "choice")
    if choice == "custom":
        value = _field(data, "music_url").strip()
        if not value:
            _flash(request, "error", "Enter the manifest URL for a custom library.")
            raise _redirect("/tools")
    elif choice in ("default", "local"):
        value = "" if choice == "default" else LOCAL
    else:
        _flash(request, "error", "Unknown music source.")
        raise _redirect("/tools")
    try:
        set_music_library(value)
    except ValueError as exc:
        _flash(request, "error", str(exc))
    else:
        _flash(request, "ok", "Music library saved.")
    raise _redirect("/tools")


# Personas ---------------------------------------------------------------------

async def personas_page(request: web.Request) -> web.Response:
    from bananabot import persona_manager as pm

    session: Session = request[REQ_SESSION]
    default_id = pm.get_global_default_persona_id()
    voice_id = pm.get_voice_persona_id()
    parts = [f'<div class=actions>{_link_button("New persona", "/personas/edit", "filled", icon="add")}</div>']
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
            p.name, e(p.description), "".join(controls), icon="theater_comedy", avatar=True,
            tags=f'<span class=tags>{"".join(tags)}</span>' if tags else "",
        ))
    parts.append(_card("", "".join(rows)))  # the page is already titled "Personas"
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
        + _text_input("icon", "Icon", persona.icon if persona else "🎭", hint="An emoji shown next to the name on Discord.", extra="maxlength=16")
        + _text_input("description", "Description", persona.description if persona else "", extra="maxlength=300")
        + '<div class=field><label for=f-system_prompt>System prompt</label>'
        f'<textarea id=f-system_prompt name=system_prompt required maxlength={MAX_PERSONA_PROMPT} '
        'aria-describedby=counter-system_prompt>'
        f'{e(persona.system_prompt if persona else "")}</textarea>'
        # Server-rendered with a fixed line height; admin.js only rewrites the text.
        f'<div class=counter id=counter-system_prompt data-counter-for=f-system_prompt aria-live=polite>'
        f'Up to {MAX_PERSONA_PROMPT:,} characters</div></div>'
        + f'<div class=actions>{_button("Save", "filled")}<a class="btn text" href="/personas">Cancel</a></div>'
    )
    content = _card("", _post_form(session, "/personas/save", form))  # titled by the page
    if persona:
        content += _post_form(
            session, "/personas/delete",
            f'<input type=hidden name=id value="{e(persona.id)}">{_button("Delete this persona", "outlined", cls="danger")}',
            confirm="confirm-delete",
        )
        # Without JS the form posts directly; with it, this dialog asks first.
        content += _confirm_dialog(
            "confirm-delete", "Delete this persona?",
            f"{persona.name} will be removed permanently. This cannot be undone.", "Delete",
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


# Models & providers -----------------------------------------------------------

def _bot_client(request: web.Request) -> Any:
    return getattr(request.app[APP_BOT], "client", None)


def _selected_provider(kind: str) -> str:
    """What the provider select shows as chosen, as in the Discord panel."""
    from bananabot.model_targets import is_local_speech, targets

    if kind == "speech" and is_local_speech():
        return "piper"
    return targets.info(kind).selection


def _provider_choices(kind: str, selected: str) -> list[tuple[str, str]]:
    """(value, label) for the provider select of one target: the same options
    and order as the Discord panel's _ProviderSelect. Plain names, no emoji."""
    from bananabot.model_kinds import can_serve
    from bananabot.model_targets import DEFAULT, INHERIT, targets
    from bananabot.provider_manager import list_providers

    choices: list[tuple[str, str]] = []
    if kind == "speech":
        choices.append(("piper", "Piper (local voices)"))
    if kind != "chat":
        choices.append((INHERIT, "Inherit from Chat"))
    default = targets[kind].default_provider
    if default is not None:
        choices.append((DEFAULT, f"{default.name} (built-in default)"))
    for p in list_providers():
        # A provider with no endpoint for this target isn't a choice; the
        # current binding stays listed so the select can still show it.
        if not can_serve(p.engine, kind) and p.id != selected:
            continue
        choices.append((p.id, f"{p.name} · {p.engine.upper()} @ {p.host}"))
    return choices


def _model_picker(kind: str, current: str | None, client: Any) -> str:
    """The model controls of one target: filter box, a native select grouped
    like the Discord panel's prefix groups, and a details block for a name
    that is not in the catalog. With no catalog it is just the text field."""
    from bananabot.model_cache import model_cache

    typed = (
        '<div class=field><label for="custom-{k}">{label}</label>'
        '<input type=text id="custom-{k}" name=custom_model placeholder="model name" '
        'autocomplete=off autocapitalize=none spellcheck=false></div>'
    )
    try:
        catalog = model_cache.get_cached_available_sync(kind, client)
        groups = model_cache.get_model_groups(kind, client) if catalog else {}
    except Exception:
        catalog, groups = [], {}
    if not catalog:
        return (
            typed.format(k=e(kind), label="Model name")
            + '<p class=hint>The catalog is empty. Type a model name, or refresh the catalog.</p>'
        )
    marked = False
    seen: set[str] = set()
    parts: list[str] = []
    for group, models in groups.items():
        label = "Loaded" if group.startswith("⭐") else group
        options = []
        for m in models:
            is_current = bool(current) and m == current and not marked
            marked = marked or is_current
            seen.add(m)
            options.append(f'<option value="{e(m)}"{" selected" if is_current else ""}>{e(m)}</option>')
        if options:
            parts.append(f'<optgroup label="{e(label)}">{"".join(options)}</optgroup>')
    if current and current not in seen:
        parts.insert(0, f'<optgroup label="Current"><option value="{e(current)}" selected>{e(current)}</option></optgroup>')
        marked = True
    placeholder = f'<option value=""{"" if marked else " selected"}>Select a model</option>'
    sid = f"model-{e(kind)}"
    return (
        f'<div class=field data-model-filter><label for="filter-{e(kind)}">Filter models</label>'
        f'<input type=search id="filter-{e(kind)}" data-for="{sid}" autocomplete=off autocapitalize=none spellcheck=false></div>'
        f'<div class=field><label for="{sid}">Model</label>'
        f'<select id="{sid}" name=model>{placeholder}{"".join(parts)}</select></div>'
        '<details class=typed><summary>Type a model name</summary>'
        + typed.format(k=e(kind), label="Model name (used instead of the list)")
        + "</details>"
    )


def _voice_controls(session: Session, kind: str, hidden: str) -> str:
    """Speech only: the Piper default voice, or the provider's voice name."""
    from bananabot import audio_state
    from bananabot.model_targets import is_local_speech

    if kind != "speech":
        return ""
    if is_local_speech():
        from bananabot.tools.speech_tools import VOICES

        current = audio_state.get_default_voice()
        options = "".join(
            f'<option value="{e(name)}"{" selected" if name == current else ""}>{e(spec.label)}</option>'
            for name, spec in VOICES.items()
        )
        return _post_form(session, "/models/voice", (
            '<div class=field><label for=default-voice>Default voice</label>'
            f'<select id=default-voice name=voice>{options}</select></div>' + _button("Save voice", "tonal")
        ), cls="inline-form")
    return _post_form(session, "/models/provider_voice", (
        '<div class=field><label for=provider-voice>Provider voice</label>'
        f'<input type=text id=provider-voice name=voice value="{e(audio_state.get_provider_voice())}" maxlength=100 '
        f'placeholder="e.g. alloy, nova (blank for {e(audio_state.DEFAULT_PROVIDER_VOICE)})" '
        'autocomplete=off autocapitalize=none spellcheck=false></div>' + _button("Save voice", "tonal")
    ), cls="inline-form")


def _target_card(session: Session, kind: str, client: Any) -> str:
    from bananabot.model_targets import is_local_speech, targets

    info = targets.info(kind)
    hidden = f'<input type=hidden name=kind value="{e(kind)}">'
    selected = _selected_provider(kind)
    provider_select = "".join(
        f'<option value="{e(v)}"{" selected" if v == selected else ""}>{e(label)}</option>'
        for v, label in _provider_choices(kind, selected)
    )
    local = kind == "speech" and is_local_speech()
    provider_form = _post_form(session, "/models/provider", (
        hidden + f'<div class=field><label for="provider-{e(kind)}">Provider</label>'
        f'<select id="provider-{e(kind)}" name=provider>{provider_select}</select></div>'
        + _button("Apply", "tonal")
    ), cls="inline-form")
    if local:
        summary = "Piper, local voices. Pick the default voice below."
        model_part = ""
    else:
        summary = f'{e(info.provider.name)} · {e(info.describe)}<br>Current model: <code>{e(info.model or "none")}</code>'
        model_part = _post_form(session, "/models/select", (
            hidden + _model_picker(kind, info.model, client) + _button("Load", "filled")
        ), cls="model-form")
    actions = (
        '<div class=actions>'
        + _post_form(session, "/models/test", hidden + _button("Test connection", "outlined"))
        + ("" if local else _post_form(session, "/models/clear", hidden + _button("Clear", "outlined", cls="danger")))
        + _post_form(session, "/models/refresh", hidden + _button("Refresh catalog", "text"))
        + "</div>"
    )
    return _card(_plain(info.title), (
        f'<p class="support intro">{summary}</p>'
        f'<div class=model-grid>{provider_form}{model_part}</div>'
        + _voice_controls(session, kind, hidden) + actions
    ), icon=_KIND_ICONS.get(kind, ""))


def _providers_section(session: Session) -> str:
    from bananabot.provider_manager import list_providers

    rows, dialogs = [], []
    for p in list_providers():
        if p.is_builtin:
            controls = ""
        else:
            dialog_id = f"confirm-delete-{p.id}"
            controls = (
                f'<a class="btn text" href="/providers/edit?id={e(p.id)}">Edit</a>'
                + _post_form(
                    session, "/providers/delete",
                    f'<input type=hidden name=id value="{e(p.id)}">{_button("Delete", "text", cls="danger")}',
                    confirm=dialog_id,
                )
            )
            dialogs.append(_confirm_dialog(
                dialog_id, "Delete this provider?",
                f"{p.name} will be removed permanently. This cannot be undone.", "Delete",
            ))
        rows.append(_row(
            p.name,
            f'{e(p.engine)} · {e(p.root_url)} · API key: {"set" if p.api_key else "none"}',
            controls, icon="cloud", avatar=True,
            tags=f'<span class=tags>{_chip("built-in" if p.is_builtin else "custom", "" if p.is_builtin else "tonal")}</span>',
        ))
    return _card(
        "Providers",
        f'<div class=actions>{_link_button("New provider", "/providers/edit", "filled", icon="add")}</div>'
        + "".join(rows) + "".join(dialogs),
        attrs=" id=providers", icon="hub",
    )


async def models_page(request: web.Request) -> web.Response:
    from bananabot.model_targets import TARGET_KINDS

    session: Session = request[REQ_SESSION]
    client = _bot_client(request)
    parts = ['<p class=support>The catalog fills in the background; reload after Refresh.</p>']
    for kind in TARGET_KINDS:
        try:
            parts.append(_target_card(session, kind, client))
        except Exception as exc:
            parts.append(_card(kind, f'<p class=support>unavailable: {e(exc)}</p>', icon=_KIND_ICONS.get(kind, "")))
    parts.append(_providers_section(session))
    return _page(session, "Models", "".join(parts), current="/models")


def _valid_kind(request_data: Any) -> str | None:
    from bananabot.model_targets import TARGET_KINDS

    kind = _field(request_data, "kind")
    return kind if kind in TARGET_KINDS else None


async def models_provider(request: web.Request) -> web.Response:
    from bananabot import audio_state
    from bananabot.model_targets import targets

    data = await request.post()
    kind = _valid_kind(data)
    provider_id = _field(data, "provider")
    if kind is None:
        _flash(request, "error", "Unknown model target.")
    elif provider_id not in {v for v, _ in _provider_choices(kind, _selected_provider(kind))}:
        _flash(request, "error", "Unknown provider for this target.")
    else:
        try:
            if kind == "speech":
                audio_state.set_speech_backend("piper" if provider_id == "piper" else "provider")
            if provider_id == "piper":
                _flash(request, "ok", "Speech now uses Piper (local voices).")
            else:
                ok, message = await targets.assign_provider(kind, provider_id, bot=request.app[APP_BOT])
                _flash(request, "ok" if ok else "error", message)
        except Exception as exc:
            _flash(request, "error", f"Could not change the provider: {exc}")
    raise _redirect("/models")


async def models_select(request: web.Request) -> web.Response:
    from bananabot.model_targets import targets

    data = await request.post()
    kind = _valid_kind(data)
    if kind is None:
        _flash(request, "error", "Unknown model target.")
        raise _redirect("/models")
    # A typed name wins over the list.
    model = _field(data, "custom_model").strip() or _field(data, "model").strip()
    if not model:
        _flash(request, "error", "Choose or type a model name first.")
    else:
        ok, message = await targets.select_model(kind, model, client=_bot_client(request))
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


async def models_test(request: web.Request) -> web.Response:
    from bananabot import model_targets

    data = await request.post()
    kind = _valid_kind(data)
    if kind is None:
        _flash(request, "error", "Unknown model target.")
    else:
        try:
            ok, message = await model_targets.test_target(kind, request.app[APP_BOT])
            _flash(request, "ok" if ok else "error", message)
        except Exception as exc:
            _flash(request, "error", f"Test failed: {exc}")
    raise _redirect("/models")


async def models_voice(request: web.Request) -> web.Response:
    from bananabot import audio_state

    data = await request.post()
    try:
        audio_state.set_default_voice(_field(data, "voice"))
        _flash(request, "ok", "Default voice updated.")
    except ValueError as exc:
        _flash(request, "error", str(exc))
    raise _redirect("/models")


async def models_provider_voice(request: web.Request) -> web.Response:
    from bananabot import audio_state

    data = await request.post()
    audio_state.set_provider_voice(_field(data, "voice")[:100])
    _flash(request, "ok", "Provider voice updated.")
    raise _redirect("/models")


# Providers --------------------------------------------------------------------

async def providers_page(request: web.Request) -> web.Response:
    raise _redirect("/models#providers")


async def provider_edit(request: web.Request) -> web.Response:
    from bananabot.engines import _ENGINES
    from bananabot.provider_manager import get_provider

    session: Session = request[REQ_SESSION]
    pid = request.query.get("id", "")
    provider = get_provider(pid) if pid else None
    if pid and (provider is None or provider.is_builtin):
        _flash(request, "error", "That provider can't be edited.")
        raise _redirect("/models#providers")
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
        + _text_input("icon", "Icon", provider.icon if provider else "🔌", hint="An emoji shown next to the name on Discord.", extra="maxlength=16")
        + f'<div class=field><label for=f-engine>Engine</label><select id=f-engine name=engine>{engines}</select></div>'
        + _text_input(
            "host", "Address", provider.root_url if provider else "",
            extra='required maxlength=300 placeholder="http://host:1234" inputmode=url autocapitalize=none spellcheck=false',
        )
        + _text_input(
            "default_model", "Default model", (provider.default_model or "") if provider else "",
            hint="Optional. The chat model used when Chat is pointed at this provider.",
            extra="maxlength=200 autocomplete=off autocapitalize=none spellcheck=false",
        )
        # Write-only: a plain password field (so password managers see it) that
        # is never filled in from the stored key.
        + _text_input(
            "api_key", "API key (write-only)", hint=key_hint, type="password",
            extra="autocomplete=new-password",
        )
        + clear_box
        + f'<div class=actions>{_button("Save", "filled")}<a class="btn text" href="/models#providers">Cancel</a></div>'
    )
    content = _card("", _post_form(session, "/providers/save", form))  # titled by the page
    if provider:
        content += _post_form(
            session, "/providers/delete",
            f'<input type=hidden name=id value="{e(provider.id)}">{_button("Delete this provider", "outlined", cls="danger")}',
            confirm="confirm-delete",
        )
        content += _confirm_dialog(
            "confirm-delete", "Delete this provider?",
            f"{provider.name} will be removed permanently. This cannot be undone.", "Delete",
        )
    return _page(session, "Edit provider" if provider else "New provider", content, current="/models")


async def provider_save(request: web.Request) -> web.Response:
    from bananabot.engines import _ENGINES
    from bananabot.model_targets import targets
    from bananabot.provider_manager import get_provider, save_custom_provider

    data = await request.post()
    slug = _field(data, "id").strip()
    existing = get_provider(slug) if slug else None
    if existing is not None and existing.is_builtin:
        _flash(request, "error", f"'{slug}' is a built-in provider.")
        raise _redirect("/models")
    engine = _field(data, "engine").strip().lower()
    if engine not in _ENGINES:
        engine = "openai"
    api_key = _field(data, "api_key").strip()
    if not api_key and existing is not None and not _field(data, "clear_api_key"):
        api_key = existing.api_key
    # An absent field keeps the stored default model; a blank one clears it.
    default_model = _field(data, "default_model").strip() if "default_model" in data else (
        existing.default_model if existing else None
    )
    # Save first; nothing is ever deleted here, so a failed save leaves the
    # previous provider exactly as it was.
    try:
        saved = save_custom_provider(
            id=slug, name=_field(data, "name"), engine=engine, host=_field(data, "host"),
            api_key=api_key, icon=_field(data, "icon"), default_model=default_model or None,
        )
    except Exception as exc:
        _flash(request, "error", f"Could not save the provider: {exc}")
        raise _redirect("/models")
    try:
        # Targets already on this provider pick up the edit, as in the Discord panel.
        await targets.on_provider_saved(saved.id, bot=request.app[APP_BOT])
    except Exception as exc:
        _flash(request, "error", f"Saved provider {saved.name}, but applying it failed: {exc}")
    else:
        _flash(request, "ok", f"Saved provider {saved.name}.")
    raise _redirect("/models")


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
    raise _redirect("/models")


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
        web.get("/", overview), web.post("/switch", switch_post), web.get("/social", social_page),
        web.post("/lockdown", lockdown_post), web.post("/thinking", thinking_post),
        web.get("/settings", settings_page), web.post("/settings", settings_post),
        web.get("/tools", tools_page), web.post("/tools/families", families_post), web.post("/tools/mcp", mcp_post),
        web.get("/tools/mcp/edit", mcp_edit), web.post("/tools/mcp/save", mcp_save),
        web.post("/tools/mcp/delete", mcp_delete), web.post("/tools/voice", voice_families_post),
        web.post("/tools/proxies", proxies_post), web.post("/tools/music", music_post),
        web.post("/settings/abort", abort_post), web.post("/settings/leave_voice", leave_voice_post),
        web.post("/settings/workers", workers_post),
        web.get("/personas", personas_page), web.get("/personas/edit", persona_edit),
        web.post("/personas/save", persona_save), web.post("/personas/delete", persona_delete),
        web.post("/personas/default", persona_default), web.post("/personas/voice", persona_voice),
        web.get("/models", models_page), web.post("/models/select", models_select),
        web.post("/models/clear", models_clear), web.post("/models/refresh", models_refresh),
        web.post("/models/provider", models_provider), web.post("/models/test", models_test),
        web.post("/models/voice", models_voice), web.post("/models/provider_voice", models_provider_voice),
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
            if warning := web_settings.port_warning():
                log.warning(warning)

    async def stop(self) -> None:
        async with self._lock:
            await self._stop_locked()

    async def _stop_locked(self) -> None:
        if self._runner is not None:
            await self._runner.cleanup()
            log.info("Web admin stopped.")
        self._runner, self._bound = None, None
        self._sessions.clear()
