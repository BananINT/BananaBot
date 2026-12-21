"""personas.py — the Personas page and its editor."""
from __future__ import annotations

from aiohttp import web

from bananabot.admin.web.auth import REQ_SESSION, Session, _flash
from bananabot.admin.web.layout import (
    _button, _card, _chip, _confirm_dialog, _field, _link_button, _page, _post_form, _redirect, _row, _text_input, e,
)

MAX_PERSONA_PROMPT = 20_000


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
        hidden = f'<input type=hidden name=id value="{e(p.id)}">'
        controls = []
        if p.id != default_id:
            controls.append(_post_form(session, "/personas/default", hidden + _button("Make default", "outlined", about=p.name)))
        if p.id != voice_id:
            controls.append(_post_form(session, "/personas/voice", hidden + _button("Use for voice", "outlined", about=p.name)))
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


ROUTES = [
    web.get("/personas", personas_page),
    web.get("/personas/edit", persona_edit),
    web.post("/personas/save", persona_save),
    web.post("/personas/delete", persona_delete),
    web.post("/personas/default", persona_default),
    web.post("/personas/voice", persona_voice),
]
