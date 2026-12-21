"""tools.py — the Tools & MCP page: tool families, MCP servers, voice families, proxies, music."""
from __future__ import annotations

import re
from typing import Any
from urllib.parse import quote, urlsplit

from aiohttp import web

from bananabot.admin.web.auth import REQ_SESSION, Session, _flash
from bananabot.admin.web.layout import (
    _button, _card, _chip, _confirm_dialog, _field, _link_button, _page, _post_form, _redirect, _row, _safe_url,
    _text_input, _toggle_form, e,
)


_MCP_NAME = re.compile(r"^[A-Za-z0-9_-]{1,50}$")
_ENV_KEY = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_HEADER_KEY = re.compile(r"^[!#$%&'*+.^_`|~0-9A-Za-z-]+$")
_MASKED_PASSWORD = ":***@"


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
        f'<div class=checks>{fam_boxes}</div><div class=actions>{_button("Save", "tonal", about="Built-in tool families")}</div>',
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
                name_hidden + _button("Delete", "text", cls="danger", icon="delete", about=srv.name),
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
        f'<div class=checks>{boxes}</div><div class=actions>{_button("Save", "tonal", about="Voice tool families")}</div>',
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
        f'<div class=actions>{_button("Save", "tonal", about="Outbound proxies")}</div>',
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
        + f'<div class=actions>{_button("Save", "tonal", about="Music library")}</div>',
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


ROUTES = [
    web.get("/tools", tools_page),
    web.post("/tools/families", families_post),
    web.post("/tools/mcp", mcp_post),
    web.get("/tools/mcp/edit", mcp_edit),
    web.post("/tools/mcp/save", mcp_save),
    web.post("/tools/mcp/delete", mcp_delete),
    web.post("/tools/voice", voice_families_post),
    web.post("/tools/proxies", proxies_post),
    web.post("/tools/music", music_post),
]
