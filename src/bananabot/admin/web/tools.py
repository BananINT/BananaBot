from __future__ import annotations

from typing import TYPE_CHECKING
from urllib.parse import quote

from aiohttp import web

from bananabot.admin.web.auth import APP_HOST, REQ_SESSION, Session, _draft, _flash, _refuse
from bananabot.admin.web.layout import (
    Draft, _button, _card, _chip, _confirm_dialog, _field, _id_input, _link_button, _page, _post_form, _redirect, _row,
    _safe_url, _text_area, _text_input, _toggle_form, e,
)
from bananabot.interfaces.admin import PlatformStatus
from bananabot.interfaces.errors import FieldError
from bananabot.interfaces.errors import SaveFailed
from bananabot.interfaces.tools import McpServerConfig

if TYPE_CHECKING:
    from bananabot.tools.families import FamilyInfo


def _mcp_status(cfg: McpServerConfig | None) -> tuple[str, str]:
    """(one-line description, transport label) of a stored server, without its secrets."""
    if cfg is not None and cfg.url:
        return _safe_url(cfg.url), "HTTP/SSE"
    if cfg is not None and cfg.command:
        return " ".join([cfg.command, *cfg.args]), "stdio"
    return "no command or URL", "unconfigured"


def _family_row(session: Session, info: FamilyInfo, in_voice: bool, platforms: list[PlatformStatus]) -> str:
    """One group of tools: what it does, and whether chat and voice calls may use it."""
    from bananabot.platform.capabilities import supported_by
    from bananabot.tools import TOOL_FAMILIES
    from bananabot.tools.families import FAMILY_TEXT, family_label

    text, label = FAMILY_TEXT.get(info.name), family_label(info.name)
    notes = [info.status_note.capitalize()] if info.status_note else []
    without = [p.label for p in platforms if not supported_by(TOOL_FAMILIES[info.name], p)]
    if without:
        notes.append(f"Not on {', '.join(without)}")
    support = ". ".join([text.does if text else "", *notes])

    def switch(where: str, shown: str, on: bool, disabled: bool = False) -> str:
        cid = f"{where}-{info.name}"
        return f'<div class=named-switch><span aria-hidden=true>{shown}</span>' + _toggle_form(
            session, "/tools/family", {"name": info.name, "where": where}, on, cid, name=f"{shown}: {label}", disabled=disabled,
        ) + "</div>"

    # Off in chat is off everywhere: the voice choice is kept, but cannot act.
    controls = switch("chat", "Chat", info.enabled) + switch("voice", "Voice", info.enabled and in_voice, not info.enabled)
    return _row(label, e(support), controls)


def _family_cards(session: Session, platforms: list[PlatformStatus]) -> str:
    from bananabot.tools import TOOL_FAMILIES
    from bananabot.tools.families import FAMILY_TEXT, list_families, voice_families

    infos = {info.name: info for info in list_families(TOOL_FAMILIES)}
    in_voice = voice_families()
    groups: dict[str, list[str]] = {}
    for name in [*FAMILY_TEXT, *(n for n in infos if n not in FAMILY_TEXT)]:
        if name in infos:
            group = FAMILY_TEXT[name].group if name in FAMILY_TEXT else "Other"
            groups.setdefault(group, []).append(_family_row(session, infos[name], name in in_voice, platforms))
    cards = "".join(_card(group, "".join(rows), cls="families") for group, rows in groups.items())
    return (
        '<p class="support page-note">What the bot may use while it answers, in chat and in voice calls. '
        f"Changes apply at once.</p><div class=tool-groups>{cards}</div>"
    )


def _mcp_card(session: Session) -> str:
    from bananabot.mcp_servers import mcp_config, mcp_selection

    servers = mcp_selection.list_mcp_servers()
    rows = []
    for srv in servers:
        detail, transport = _mcp_status(mcp_config.server_config(srv.name))
        connected = mcp_config.is_connected(srv.name)
        tags = [_chip(transport, "tonal"), _chip("connected" if connected else "not connected", "" if connected else "error")]
        if mcp_config.needs_sign_in(srv.name):
            tags.append(_chip("sign-in needed", "error"))
        if srv.admin_only:
            tags.append(_chip("admin-only"))
        controls = (
            _link_button("Sign in", f"/tools/mcp/sign-in?name={quote(srv.name, safe='')}", "tonal", icon="person")
            if mcp_config.needs_sign_in(srv.name) else ""
        ) + (
            _link_button("Edit", f"/tools/mcp/edit?name={quote(srv.name, safe='')}", "text", icon="edit")
            + _toggle_form(session, "/tools/mcp", {"name": srv.name}, srv.enabled, f"mcp-{srv.name}")
        )
        rows.append(_row(
            srv.name, f"<code>{e(detail)}</code> · {srv.tool_count} tools", controls,
            icon="dns", avatar=True, label_for=f"mcp-{srv.name}", tags=f'<span class=tags>{"".join(tags)}</span>',
        ))
    return _card("MCP servers", (
        '<p class="support intro">Tools from other programs, over the Model Context Protocol.</p>'
        + ("".join(rows) or "<p class=support>None added yet.</p>")
        + f'<div class=actions>{_link_button("Add MCP server", "/tools/mcp/edit", "tonal", icon="add")}</div>'
    ), icon="dns")


def _skills_card(session: Session) -> str:
    from bananabot.knowledge import skills
    from bananabot.tools.families import is_family_enabled

    rows = []
    for skill in skills.list_skills():
        controls = (
            _link_button("Edit", f"/tools/skill/edit?name={quote(skill.name, safe='')}", "text", icon="edit")
            + _toggle_form(session, "/tools/skill", {"name": skill.name}, skill.enabled, f"skill-{skill.name}")
        )
        rows.append(_row(
            f"!{skill.name}", e(skill.description), controls,
            icon="psychology", avatar=True, label_for=f"skill-{skill.name}",
        ))
    off = "" if is_family_enabled("skills") else "<p class=support>Skills are turned off above, so none of these work now.</p>"
    return _card("Skills", (
        '<p class="support intro">Instructions you write for one kind of request. People type !name to use one, '
        "and the bot can also use it by itself.</p>"
        + off
        + ("".join(rows) or "<p class=support>None added yet.</p>")
        + f'<div class=actions>{_link_button("Add skill", "/tools/skill/edit", "tonal", icon="add")}</div>'
    ), icon="psychology")


def _music_card(session: Session, draft: Draft) -> str:
    from bananabot.settings.config import DEFAULT_MUSIC_MANIFEST_URL
    from bananabot.tools import music_tools

    current = music_tools.get_music_library()
    stored = "local" if current == music_tools.LOCAL else "default" if current == DEFAULT_MUSIC_MANIFEST_URL else "custom"
    kind = draft.value("choice", stored)
    files = len(music_tools.local_music_files())
    choices = (
        ("default", "BananINT library"),
        ("local", f"Local folder ({files} file{'s' if files != 1 else ''} in {music_tools.MUSIC_DIR})"),
        ("custom", "Custom list of tracks"),
    )
    options = "".join(
        f'<option value="{k}"{" selected" if k == kind else ""}>{e(label)}</option>' for k, label in choices
    )
    return _card("Music library", _post_form(
        session, "/tools/music",
        f'<div class=field><label for=f-music-choice>Source</label><select id=f-music-choice name=choice>{options}</select></div>'
        + _text_input(
            "music_url", "Address of the custom list", current if stored == "custom" else "", draft=draft,
            hint="Only for a custom list: a JSON file that names the tracks.",
            extra='maxlength=300 inputmode=url autocapitalize=none spellcheck=false placeholder="https://example.com/audio/manifest.json"',
        )
        + f'<div class=actions>{_button("Save", "tonal", about="Music library")}</div>',
    ), icon="music_note")


async def tools_page(request: web.Request) -> web.Response:
    session: Session = request[REQ_SESSION]
    platforms = request.app[APP_HOST].platforms()
    return _page(session, "Tools", (
        _family_cards(session, platforms) + _mcp_card(session) + _skills_card(session)
        + _music_card(session, _draft(request))
    ), current="/tools")


async def family_post(request: web.Request) -> web.Response:
    from bananabot.tools import TOOL_FAMILIES
    from bananabot.tools.families import family_label, set_family_enabled, set_voice_family

    data = await request.post()
    name, where, on = _field(data, "name"), _field(data, "where"), _field(data, "value") == "on"
    if name not in TOOL_FAMILIES or where not in ("chat", "voice"):
        _flash(request, "error", "Unknown tool group.")
        raise _redirect("/tools")
    if where == "voice":
        set_voice_family(name, on)
    else:
        set_family_enabled(name, on)
    _flash(request, "ok", f"{family_label(name)} turned {'on' if on else 'off'}{' in voice calls' if where == 'voice' else ''}.")
    raise _redirect("/tools")


async def mcp_post(request: web.Request) -> web.Response:
    from bananabot.mcp_servers.mcp_selection import list_mcp_servers, set_mcp_server_enabled

    data = await request.post()
    name = _field(data, "name")
    if name not in {s.name for s in list_mcp_servers()}:
        _flash(request, "error", "Unknown MCP server.")
    else:
        set_mcp_server_enabled(name, _field(data, "value") == "on")
        _flash(request, "ok", f"{name} turned {'on' if _field(data, 'value') == 'on' else 'off'}.")
    raise _redirect("/tools")


def _secret_field(name: str, label: str, kind: str, stored: dict[str, str], hint: str, draft: Draft) -> str:
    """A KEY=value textarea that never shows what is stored, only its names."""
    state = f"Saved: {', '.join(sorted(stored))}. " if stored else "None saved. "
    box = _text_area(name, label, hint=state + hint, draft=draft,
                     extra="class=short maxlength=4000 autocomplete=off autocapitalize=none spellcheck=false")
    clear = " checked" if draft.checked(f"clear_{name}") else ""
    return box + (
        f'<label><input type=checkbox name=clear_{name} value=1{clear}> Remove all saved {e(kind)}</label>' if stored else ""
    )


async def mcp_edit(request: web.Request) -> web.Response:
    from bananabot.mcp_servers import mcp_config

    session: Session = request[REQ_SESSION]
    name = request.query.get("name", "")
    cfg = mcp_config.server_config(name) if name else None
    if name and cfg is None:
        _flash(request, "error", "That MCP server doesn't exist.")
        raise _redirect("/tools")
    draft = _draft(request)
    is_url = draft.value("transport", "url" if cfg and cfg.url else "command") == "url"

    def radio(value: str, label: str) -> str:
        checked = " checked" if (value == "url") == is_url else ""
        return f'<label><input type=radio name=transport value={value}{checked}> {e(label)}</label>'

    form = (
        _id_input(name, draft, 50, name="name", label="Name")
        + f'<fieldset class=field><legend>How to reach it</legend>{radio("command", "Run a command (stdio)")}{radio("url", "Open a URL (HTTP or SSE)")}</fieldset>'
        + _text_input(
            "command", "Command", (cfg.command or "") if cfg else "", hint="For a command: uvx, npx, python or node. It runs in a container of its own, away from the bot's data, the other services and your network.", draft=draft,
            extra="maxlength=200 autocapitalize=none spellcheck=false",
        )
        + _text_area("args", "Arguments", "\n".join(cfg.args) if cfg else "", hint="For a command. One per line, or as copied from its README.",
                     extra="class=short maxlength=2000 autocapitalize=none spellcheck=false", draft=draft)
        + _secret_field("env", "Environment variables", "variables", dict(cfg.env) if cfg else {},
                        "For a command. One KEY=value per line; blank keeps what is saved.", draft)
        + _text_input(
            "url", "URL", _safe_url(cfg.url) if cfg and cfg.url else "", draft=draft,
            hint="For a URL. One ending in /sse uses SSE. "
                 + ("The saved URL is shown without its query string: enter it in full to change it." if cfg and cfg.url else ""),
            extra="maxlength=300 inputmode=url autocapitalize=none spellcheck=false",
        )
        + _secret_field("headers", "HTTP headers", "headers", dict(cfg.headers) if cfg else {},
                        "For a URL. One Name: value per line; blank keeps what is saved.", draft)
        + f'<label><input type=checkbox name=admin_only value=1{" checked" if draft.checked("admin_only", bool(cfg and cfg.admin_only)) else ""}> '
        "Only I can switch it for a single request</label>"
        + f'<div class=actions>{_button("Save", "filled")}<a class="btn text" href="/tools">Cancel</a></div>'
    )
    content = _card("", _post_form(session, "/tools/mcp/save", form))
    if cfg is not None:
        sign_in = _link_button(
            "Sign in with OAuth", f"/tools/mcp/sign-in?name={quote(name, safe='')}", "outlined", icon="person",
        ) if cfg.url else ""
        content += _card("Connection", (
            '<p class=support>Reconnecting reads the server\'s tools again. It uses what is saved, not what is typed above.</p>'
            + _post_form(
                session, "/tools/mcp/reconnect",
                f'<input type=hidden name=name value="{e(name)}"><div class=actions>{sign_in}'
                f'{_button("Reconnect", "tonal", icon="restart_alt")}</div>',
            )
        ))
        content += _post_form(
            session, "/tools/mcp/delete",
            f'<input type=hidden name=name value="{e(name)}">{_button("Delete this server", "outlined", cls="danger")}',
            confirm="confirm-delete",
        ) + _confirm_dialog(
            "confirm-delete", "Delete this MCP server?",
            f"{name} is disconnected and its configuration, including any saved secrets, is removed permanently.", "Delete",
        )
    return _page(session, "Edit MCP server" if cfg else "Add MCP server", content, current="/tools")


async def mcp_save(request: web.Request) -> web.Response:
    from bananabot.mcp_servers import mcp_config

    data = await request.post()
    name, editing = _field(data, "name").strip(), _field(data, "editing") == "1"
    existing = mcp_config.server_config(name)
    form = f"/tools/mcp/edit?name={quote(name, safe='')}" if editing and existing else "/tools/mcp/edit"
    url = _field(data, "url").strip()
    if existing is not None and existing.url and url == _safe_url(existing.url):
        url = existing.url  # the page shows it without its query: unchanged keeps the stored one
    try:
        cfg = mcp_config.build_server_config(
            name, new=not editing, transport=_field(data, "transport"), command=_field(data, "command").strip(),
            args=_field(data, "args"), url=url, env=_field(data, "env"), headers=_field(data, "headers"),
            clear_env=bool(_field(data, "clear_env")), clear_headers=bool(_field(data, "clear_headers")),
            admin_only=bool(_field(data, "admin_only")),
        )
        error = await mcp_config.add_or_update_mcp_server(name, cfg)
    except FieldError as exc:
        raise _refuse(request, form, data, {exc.field: str(exc)})
    except Exception as exc:
        raise _refuse(request, form, data, {"": f"Could not save the MCP server: {exc}"})
    _flash_connected(request, name, "Saved", error)
    raise _redirect("/tools")


def _flash_connected(request: web.Request, name: str, done: str, error: str | None) -> None:
    """Say what was `done` to a server and whether it connected after it."""
    from bananabot.mcp_servers import mcp_selection

    if error is None:
        count = next((s.tool_count for s in mcp_selection.list_mcp_servers() if s.name == name), 0)
        _flash(request, "ok", f"{done} {name} and connected ({count} tools).")
    else:
        _flash(request, "error", f"{done} {name}, but could not connect: {error[:500]}")


async def mcp_reconnect(request: web.Request) -> web.Response:
    from bananabot.mcp_servers import mcp_config

    name = _field(await request.post(), "name")
    cfg = mcp_config.server_config(name)
    if cfg is None:
        _flash(request, "error", "Unknown MCP server.")
    else:
        _flash_connected(request, name, "Reloaded", await mcp_config.reconnect_mcp_server(name, cfg))
    raise _redirect("/tools")


async def mcp_delete(request: web.Request) -> web.Response:
    from bananabot.mcp_servers import mcp_config

    data = await request.post()
    name = _field(data, "name")
    if mcp_config.server_config(name) is None:
        _flash(request, "error", "Unknown MCP server.")
    else:
        try:
            await mcp_config.delete_mcp_server(name)
            _flash(request, "ok", f"Deleted {name}.")
        except Exception as exc:
            _flash(request, "error", f"Could not delete the MCP server: {exc}")
    raise _redirect("/tools")


async def skill_post(request: web.Request) -> web.Response:
    from bananabot.knowledge import skills

    data = await request.post()
    name, on = _field(data, "name"), _field(data, "value") == "on"
    try:
        if skills.set_skill_enabled(name, on):
            _flash(request, "ok", f"!{name} turned {'on' if on else 'off'}.")
        else:
            _flash(request, "error", "Unknown skill.")
    except SaveFailed as exc:
        _flash(request, "error", str(exc))
    raise _redirect("/tools")


async def skill_edit(request: web.Request) -> web.Response:
    from bananabot.knowledge import skills

    session: Session = request[REQ_SESSION]
    name = request.query.get("name", "")
    skill = skills.get_skill(name) if name else None
    if name and skill is None:
        _flash(request, "error", "That skill doesn't exist.")
        raise _redirect("/tools")
    draft = _draft(request)
    form = (
        _id_input(name, draft, 32, name="name", label="Name")
        + _text_input(
            "description", "Description", skill.description if skill else "", draft=draft,
            hint="One line saying what it is for. The bot reads it to know when the skill fits.",
            extra=f"required maxlength={skills.MAX_DESCRIPTION_CHARS}",
        )
        + _text_area(
            "instructions", "Instructions", skill.instructions if skill else "", draft=draft,
            hint="What the bot should do. People type !name to use it, and the bot can also use it by itself.",
            extra=f"required rows=12 maxlength={skills.MAX_INSTRUCTIONS_CHARS}",
        )
        + f'<div class=actions>{_button("Save", "filled")}<a class="btn text" href="/tools">Cancel</a></div>'
    )
    content = _card("", _post_form(session, "/tools/skill/save", form))
    if skill is not None:
        content += _post_form(
            session, "/tools/skill/delete",
            f'<input type=hidden name=name value="{e(name)}">{_button("Delete this skill", "outlined", cls="danger")}',
            confirm="confirm-delete",
        ) + _confirm_dialog(
            "confirm-delete", "Delete this skill?", f"!{name} and its instructions are removed permanently.", "Delete",
        )
    return _page(session, "Edit skill" if skill else "Add skill", content, current="/tools")


async def skill_save(request: web.Request) -> web.Response:
    from bananabot.knowledge import skills

    data = await request.post()
    name, editing = _field(data, "name").strip(), _field(data, "editing") == "1"
    form = f"/tools/skill/edit?name={quote(name, safe='')}" if editing and skills.get_skill(name) else "/tools/skill/edit"
    try:
        skill = skills.save_skill(
            name, _field(data, "description"), _field(data, "instructions"), new=not editing,
        )
    except FieldError as exc:
        raise _refuse(request, form, data, {exc.field: str(exc)})
    except SaveFailed as exc:
        raise _refuse(request, form, data, {"": str(exc)})
    _flash(request, "ok", f"Saved !{skill.name}.")
    raise _redirect("/tools")


async def skill_delete(request: web.Request) -> web.Response:
    from bananabot.knowledge import skills

    data = await request.post()
    name = _field(data, "name")
    try:
        if skills.delete_skill(name):
            _flash(request, "ok", f"Deleted !{name}.")
        else:
            _flash(request, "error", "Unknown skill.")
    except SaveFailed as exc:
        _flash(request, "error", str(exc))
    raise _redirect("/tools")


async def music_post(request: web.Request) -> web.Response:
    from bananabot.tools.music_tools import LOCAL, set_music_library

    data = await request.post()
    choice = _field(data, "choice")
    if choice == "custom":
        value = _field(data, "music_url").strip()
        if not value:
            raise _refuse(request, "/tools", data, {"music_url": "Enter the address of the list."})
    elif choice in ("default", "local"):
        value = "" if choice == "default" else LOCAL
    else:
        _flash(request, "error", "Unknown music source.")
        raise _redirect("/tools")
    try:
        set_music_library(value)
    except ValueError as exc:
        raise _refuse(request, "/tools", data, {"music_url": str(exc)})
    _flash(request, "ok", "Music library saved.")
    raise _redirect("/tools")


ROUTES = [
    web.get("/tools", tools_page),
    web.post("/tools/family", family_post),
    web.post("/tools/mcp", mcp_post),
    web.get("/tools/mcp/edit", mcp_edit),
    web.post("/tools/mcp/save", mcp_save),
    web.post("/tools/mcp/reconnect", mcp_reconnect),
    web.post("/tools/mcp/delete", mcp_delete),
    web.post("/tools/skill", skill_post),
    web.get("/tools/skill/edit", skill_edit),
    web.post("/tools/skill/save", skill_save),
    web.post("/tools/skill/delete", skill_delete),
    web.post("/tools/music", music_post),
]
