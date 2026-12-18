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
  - pages have no scripts and no external assets, and a strict CSP, no-store
    caching and anti-framing headers go on every response;
  - everything rendered is HTML-escaped; GETs never change anything.
The token and password are never rendered, logged or placed in a URL.
"""
from __future__ import annotations

import asyncio
import hashlib
import hmac
import html
import secrets
import time
from collections import deque
from typing import Any, Awaitable, Callable
from urllib.parse import urlsplit

from aiohttp import web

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

SECURITY_HEADERS = {
    "Content-Security-Policy": (
        "default-src 'none'; style-src 'unsafe-inline'; form-action 'self'; "
        "frame-ancestors 'none'; base-uri 'none'"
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

_CSS = """
body{font:15px/1.45 system-ui,sans-serif;margin:0;background:#16181c;color:#e6e6e6}
header{background:#22252b;padding:.6rem 1rem;display:flex;flex-wrap:wrap;gap:.4rem 1rem;align-items:center}
header a{color:#ffd84a;text-decoration:none}
header form{margin:0 0 0 auto}
main{max-width:60rem;margin:1rem auto;padding:0 1rem}
h1{font-size:1.4rem} h2{font-size:1.1rem;margin-top:1.6rem;border-bottom:1px solid #333}
.row{display:flex;flex-wrap:wrap;gap:.5rem;align-items:center;padding:.35rem 0;border-bottom:1px solid #2a2d33}
.row .grow{flex:1 1 16rem} .muted{color:#9aa0a6;font-size:.85rem}
input,select,textarea,button{font:inherit;background:#2b2f36;color:#e6e6e6;border:1px solid #444;border-radius:4px;padding:.25rem .5rem}
textarea{width:100%;box-sizing:border-box;min-height:14rem} input[type=text],input[type=password]{min-width:14rem}
button{cursor:pointer} button.danger{border-color:#c0392b;color:#ff8a80}
.flash{padding:.5rem .8rem;border-radius:4px;margin:.5rem 0} .ok{background:#1e3a26} .err{background:#4a1f1f}
.on{color:#6fdc8c} .off{color:#9aa0a6} code{background:#2b2f36;padding:0 .25rem;border-radius:3px}
""".strip()

_NAV = (
    ("/", "Overview"),
    ("/settings", "Settings"),
    ("/tools", "Tools & MCP"),
    ("/personas", "Personas"),
    ("/models", "Models"),
    ("/providers", "Providers"),
)


def e(value: Any) -> str:
    """Escape for HTML text and attribute values. Everything dynamic goes
    through this: persona prompts, MCP and model names are admin-controlled
    but may come from third parties (a model's own name, an MCP server)."""
    return html.escape("" if value is None else str(value), quote=True)


def _document(title: str, body: str) -> str:
    return (
        "<!doctype html><html lang=en><head><meta charset=utf-8>"
        '<meta name=viewport content="width=device-width,initial-scale=1">'
        f"<title>{e(title)} · BananaBot admin</title><style>{_CSS}</style></head><body>{body}</body></html>"
    )


def _html(markup: str, status: int = 200) -> web.Response:
    return web.Response(text=markup, status=status, content_type="text/html", charset="utf-8")


def _csrf(session: Session) -> str:
    return f'<input type=hidden name=csrf value="{e(session.csrf)}">'


def _post_form(session: Session, action: str, inner: str, *, cls: str = "") -> str:
    return f'<form method=post action="{e(action)}"{f" class={cls}" if cls else ""}>{_csrf(session)}{inner}</form>'


def _page(session: Session, title: str, content: str) -> web.Response:
    nav = "".join(f'<a href="{href}">{e(label)}</a>' for href, label in _NAV)
    flashes = "".join(
        f'<div class="flash {"err" if kind == "error" else "ok"}">{e(text)}</div>'
        for kind, text in session.flashes
    )
    session.flashes.clear()
    logout = _post_form(session, "/logout", "<button>Sign out</button>")
    return _html(_document(
        title, f"<header><strong>🍌 BananaBot</strong>{nav}{logout}</header><main><h1>{e(title)}</h1>{flashes}{content}</main>"
    ))


def _field(data: Any, name: str) -> str:
    """A form value as a string ('' if absent or an uploaded file)."""
    value = data.get(name, "")
    return value if isinstance(value, str) else ""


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
    notice = f'<div class="flash err">{e(message)}</div>' if message else ""
    body = (
        "<main><h1>🍌 BananaBot admin</h1>"
        f"{notice}"
        '<form method=post action="/login">'
        '<p><label>Login token or password<br><input type=password name=token autocomplete="current-password" autofocus required></label></p>'
        "<button>Sign in</button></form>"
        '<p class=muted>The token is in the Discord admin panel: Diagnostics, then Web admin. '
        'Or run <code>docker compose exec -u bananabot bananabot python -m bananabot.admin</code>.</p></main>'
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


def _badge(on: bool) -> str:
    return f'<span class="{"on" if on else "off"}">{"on" if on else "off"}</span>'


def _toggle_form(session: Session, action: str, hidden: dict[str, str], on: bool) -> str:
    fields = "".join(f'<input type=hidden name="{e(k)}" value="{e(v)}">' for k, v in hidden.items())
    nxt = "off" if on else "on"
    return _post_form(session, action, f'{fields}<input type=hidden name=value value={nxt}><button>Turn {nxt}</button>')


async def overview(request: web.Request) -> web.Response:
    session: Session = request[REQ_SESSION]
    parts: list[str] = []
    for group, title in registry.SWITCH_GROUP_TITLES.items():
        parts.append(f"<h2>{e(title)}</h2>")
        for sw in registry.switches(group):
            on = bool(sw.getter())
            parts.append(
                f'<div class=row><div class=grow><strong>{e(sw.label)}</strong> {_badge(on)}'
                f'<div class=muted>{e(sw.description)}</div></div>'
                f'{_toggle_form(session, "/switch", {"key": sw.key, "group": group}, on)}</div>'
            )
    locked = registry.is_locked()
    parts.append("<h2>Lockdown</h2>")
    parts.append(
        f'<div class=row><div class=grow><strong>🔒 Lockdown</strong> {_badge(locked)}'
        '<div class=muted>Refuses every new request and cancels the ones in flight.</div></div>'
        f'{_toggle_form(session, "/lockdown", {}, locked)}</div>'
    )
    mode = registry.thinking_mode()
    options = "".join(
        f'<option value="{m}"{" selected" if m == mode else ""}>{m}</option>' for m in registry.THINKING_MODES
    )
    parts.append("<h2>Thinking</h2>")
    parts.append(
        '<div class=row><div class=grow><strong>🧠 Thinking mode</strong>'
        '<div class=muted>auto defers to the model; on and off force it.</div></div>'
        + _post_form(session, "/thinking", f"<select name=mode>{options}</select><button>Apply</button>")
        + "</div>"
    )
    return _page(session, "Overview", "".join(parts))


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
    parts = ['<p class=muted>Type a value and press Set, or Clear to restore the default.</p>']
    for section in registry.SETTINGS_SECTIONS:
        parts.append(f"<h2>{e(section.label)}</h2>")
        for key in section.keys:
            v = registry.describe_setting(key)
            parts.append(
                f'<div class=row><div class=grow><strong>{e(v.label)}</strong>'
                f'<div class=muted>now <code>{e(_show(v.current))}</code> · default <code>{e(_show(v.default))}</code>'
                f' · range {e(v.minimum)} to {e(v.maximum)}</div></div>'
                + _post_form(
                    session, "/settings",
                    f'<input type=hidden name=key value="{e(key)}">'
                    f'<input type=text name=value value="{e("" if v.current is None else v.current)}" size=14>'
                    "<button name=action value=set>Set</button>"
                    "<button name=action value=clear>Clear</button>",
                )
                + "</div>"
            )
    return _page(session, "Runtime settings", "".join(parts))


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
    parts = ["<h2>Built-in tool families</h2>"]
    for fam in list_families(TOOL_FAMILIES):
        note = f' <span class=muted>({e(fam.status_note)})</span>' if fam.status_note else ""
        parts.append(
            f'<div class=row><div class=grow><strong>{e(fam.name)}</strong> {_badge(fam.enabled)}{note}'
            f'<div class=muted>{fam.tool_count} tools</div></div>'
            f'{_toggle_form(session, "/tools/family", {"name": fam.name}, fam.enabled)}</div>'
        )
    parts.append("<h2>MCP servers</h2>")
    servers = list_mcp_servers()
    if not servers:
        parts.append("<p class=muted>No MCP servers configured.</p>")
    for srv in servers:
        admin = " · admin-only" if srv.admin_only else ""
        parts.append(
            f'<div class=row><div class=grow><strong>{e(srv.name)}</strong> {_badge(srv.enabled)}'
            f'<div class=muted>{srv.tool_count} tools{admin}</div></div>'
            f'{_toggle_form(session, "/tools/mcp", {"name": srv.name}, srv.enabled)}</div>'
        )
    return _page(session, "Tools & MCP", "".join(parts))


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
    parts = ['<p><a href="/personas/edit">+ New persona</a></p>']
    for p in pm.list_personas():
        tags = []
        if p.id == default_id:
            tags.append("⭐ default")
        if p.id == voice_id:
            tags.append("🎙️ voice")
        if p.is_builtin:
            tags.append("built-in")
        controls = [
            _post_form(session, "/personas/default", f'<input type=hidden name=id value="{e(p.id)}"><button>Make default</button>'),
            _post_form(session, "/personas/voice", f'<input type=hidden name=id value="{e(p.id)}"><button>Use for voice</button>'),
        ]
        if not p.is_builtin:
            controls.append(f'<a href="/personas/edit?id={e(p.id)}">Edit</a>')
        parts.append(
            f'<div class=row><div class=grow><strong>{e(p.display_label)}</strong> '
            f'<span class=muted>{e(", ".join(tags))}</span><div class=muted>{e(p.description)}</div></div>'
            + "".join(controls) + "</div>"
        )
    if voice_id:
        parts.append(_post_form(session, "/personas/voice", '<input type=hidden name=id value=""><button>Voice follows the default again</button>'))
    return _page(session, "Personas", "".join(parts))


async def persona_edit(request: web.Request) -> web.Response:
    from bananabot import persona_manager as pm

    session: Session = request[REQ_SESSION]
    pid = request.query.get("id", "")
    persona = pm.get_persona(pid) if pid else None
    if pid and (persona is None or persona.is_builtin):
        _flash(request, "error", "That persona can't be edited.")
        raise _redirect("/personas")
    id_input = (
        f'<input type=hidden name=id value="{e(persona.id)}"><code>{e(persona.id)}</code>'
        if persona
        else '<input type=text name=id required maxlength=64 pattern="[A-Za-z0-9_\\-]+">'
    )
    form = (
        f'<p>ID<br>{id_input}</p>'
        f'<p>Name<br><input type=text name=name required maxlength=80 value="{e(persona.name if persona else "")}"></p>'
        f'<p>Icon<br><input type=text name=icon maxlength=16 value="{e(persona.icon if persona else "🎭")}"></p>'
        f'<p>Description<br><input type=text name=description maxlength=300 size=60 value="{e(persona.description if persona else "")}"></p>'
        f'<p>System prompt<br><textarea name=system_prompt required maxlength={MAX_PERSONA_PROMPT}>'
        f'{e(persona.system_prompt if persona else "")}</textarea></p><button>Save</button>'
    )
    content = _post_form(session, "/personas/save", form)
    if persona:
        content += _post_form(
            session, "/personas/delete",
            f'<input type=hidden name=id value="{e(persona.id)}"><button class=danger>Delete this persona</button>',
        )
    return _page(session, "Edit persona" if persona else "New persona", content)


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
    parts = ['<p class=muted>The catalog fills in the background; reload after Refresh. You can also type a model name.</p>']
    for kind in TARGET_KINDS:
        try:
            info = targets.info(kind)
            catalog = model_cache.get_cached_available_sync(kind, client)
        except Exception as exc:
            parts.append(f'<div class=row><strong>{e(kind)}</strong> <span class=muted>unavailable: {e(exc)}</span></div>')
            continue
        listing = f"models-{kind}"
        options = "".join(f'<option value="{e(m)}">' for m in catalog[:500])
        hidden = f'<input type=hidden name=kind value="{e(kind)}">'
        parts.append(
            f"<h2>{e(info.title)}</h2>"
            f'<div class=muted>{e(info.provider.display_label)} · {e(info.describe)}</div>'
            f'<div class=row><div class=grow>Model: <code>{e(info.model or "none")}</code></div>'
            + _post_form(
                session, "/models/select",
                f'{hidden}<input type=text name=model list="{listing}" size=34 placeholder="model name">'
                f"<datalist id=\"{listing}\">{options}</datalist><button>Load</button>",
            )
            + _post_form(session, "/models/clear", f"{hidden}<button class=danger>Clear</button>")
            + _post_form(session, "/models/refresh", f"{hidden}<button>Refresh catalog</button>")
            + "</div>"
        )
    return _page(session, "Model targets", "".join(parts))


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
    parts = ['<p><a href="/providers/edit">+ New provider</a></p>']
    for p in list_providers():
        has_key = bool(p.api_key)
        edit = "" if p.is_builtin else f'<a href="/providers/edit?id={e(p.id)}">Edit</a>'
        parts.append(
            f'<div class=row><div class=grow><strong>{e(p.display_label)}</strong> '
            f'<span class=muted>{"built-in" if p.is_builtin else "custom"}</span>'
            f'<div class=muted>{e(p.engine)} · {e(p.root_url)} · API key: {"set" if has_key else "none"}</div></div>{edit}</div>'
        )
    return _page(session, "Providers", "".join(parts))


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
    id_input = (
        f'<input type=hidden name=id value="{e(provider.id)}"><code>{e(provider.id)}</code>'
        if provider
        else '<input type=text name=id required maxlength=64 pattern="[A-Za-z0-9_\\-]+">'
    )
    # The stored key is never put back into the page: blank keeps it.
    key_hint = "A key is saved. Leave blank to keep it." if provider and provider.api_key else "No key saved."
    clear_box = (
        '<label><input type=checkbox name=clear_api_key value=1> remove the saved key</label>'
        if provider and provider.api_key
        else ""
    )
    form = (
        f"<p>ID<br>{id_input}</p>"
        f'<p>Name<br><input type=text name=name required maxlength=80 value="{e(provider.name if provider else "")}"></p>'
        f'<p>Icon<br><input type=text name=icon maxlength=16 value="{e(provider.icon if provider else "🔌")}"></p>'
        f"<p>Engine<br><select name=engine>{engines}</select></p>"
        f'<p>Address<br><input type=text name=host required maxlength=300 size=50 value="{e(provider.root_url if provider else "")}" placeholder="http://host:1234"></p>'
        f'<p>API key (write-only)<br><input type=password name=api_key autocomplete=off size=40> '
        f'<span class=muted>{e(key_hint)}</span><br>{clear_box}</p><button>Save</button>'
    )
    content = _post_form(session, "/providers/save", form)
    if provider:
        content += _post_form(
            session, "/providers/delete",
            f'<input type=hidden name=id value="{e(provider.id)}"><button class=danger>Delete this provider</button>',
        )
    return _page(session, "Edit provider" if provider else "New provider", content)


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
