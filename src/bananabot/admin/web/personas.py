"""personas.py — the Personas page and its editor."""
from __future__ import annotations

from urllib.parse import quote

from aiohttp import web

from bananabot.admin.web.auth import REQ_SESSION, Session, _draft, _flash, _refuse
from bananabot.admin.web.layout import (
    _button, _card, _chip, _confirm_dialog, _field, _id_input, _link_button, _page, _post_form, _redirect, _row, _text_area,
    _text_input, e,
)

MAX_PERSONA_PROMPT = 20_000


def _calls_row(session: Session) -> str:
    from bananabot import persona_manager as pm

    current = pm.get_voice_persona_id()
    options = f'<option value=""{"" if current else " selected"}>Same as in chat</option>' + "".join(
        f'<option value="{e(p.id)}"{" selected" if p.id == current else ""}>{e(p.name)}</option>' for p in pm.list_personas()
    )
    return _row(
        "Persona in calls", "Who the bot is when it talks in a call.",
        _post_form(session, "/personas/calls", (
            f"<select id=voice-persona name=id>{options}</select>" + _button("Save", "tonal", about="Persona in calls")
        )), icon="call", label_for="voice-persona",
    )


async def personas_page(request: web.Request) -> web.Response:
    from bananabot import persona_manager as pm

    session: Session = request[REQ_SESSION]
    default_id = pm.get_global_default_persona_id()
    voice_id = pm.get_voice_persona_id()
    parts = [
        f'<div class=actions>{_link_button("New persona", "/personas/edit", "filled", icon="add")}</div>',
        _card("", _calls_row(session)),
    ]
    rows = []
    for p in pm.list_personas():
        tags = []
        if p.id == default_id:
            tags.append(_chip("default", "tonal"))
        if p.id == voice_id:
            tags.append(_chip("in calls", "tonal"))
        if p.is_builtin:
            tags.append(_chip("built-in"))
        hidden = f'<input type=hidden name=id value="{e(p.id)}">'
        controls = []
        if p.id != default_id:
            controls.append(_post_form(session, "/personas/default", hidden + _button("Make default", "outlined", about=p.name)))
        if not p.is_builtin:
            controls.append(_link_button("Edit", f"/personas/edit?id={quote(p.id, safe='')}", icon="edit"))
        rows.append(_row(
            p.name, e(p.description), "".join(controls), icon="theater_comedy", avatar=True,
            tags=f'<span class=tags>{"".join(tags)}</span>' if tags else "",
        ))
    parts.append(_card("", "".join(rows)))  # the page is already titled "Personas"
    return _page(session, "Personas", "".join(parts), current="/personas")


async def persona_edit(request: web.Request) -> web.Response:
    from bananabot import persona_manager as pm

    session: Session = request[REQ_SESSION]
    pid = request.query.get("id", "")
    persona = pm.get_persona(pid) if pid else None
    if pid and (persona is None or persona.is_builtin):
        _flash(request, "error", "That persona can't be edited.")
        raise _redirect("/personas")
    draft = _draft(request)
    prompt = draft.value("system_prompt", persona.system_prompt if persona else "")
    form = (
        _id_input(persona.id if persona else "", draft, 64)
        + _text_input("name", "Name", persona.name if persona else "", extra="required maxlength=80", draft=draft)
        + _text_input("icon", "Icon", persona.icon if persona else "🎭", hint="An emoji shown next to the name in chat menus.",
                      extra="maxlength=16", draft=draft)
        + _text_input("description", "Description", persona.description if persona else "", extra="maxlength=300", draft=draft)
        + _text_area("system_prompt", "System prompt", prompt, extra=f"required maxlength={MAX_PERSONA_PROMPT}",
                     draft=draft, counter="counter-system_prompt")
        # Server-rendered with a fixed line height; admin.js only rewrites the text.
        + f'<div class=counter id=counter-system_prompt data-counter-for=f-system_prompt aria-live=polite>'
        f'Up to {MAX_PERSONA_PROMPT:,} characters</div>'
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
    pid, prompt = _field(data, "id").strip(), _field(data, "system_prompt")
    form = f"/personas/edit?id={quote(pid, safe='')}" if _field(data, "editing") else "/personas/edit"
    errors = {}
    if not pid:
        errors["id"] = "Enter an ID."
    elif not _field(data, "editing") and pm.get_persona(pid) is not None:
        errors["id"] = f"A persona with the ID {pid} already exists."
    if not _field(data, "name").strip():
        errors["name"] = "Enter a name."
    if not prompt.strip():
        errors["system_prompt"] = "Enter a system prompt."
    elif len(prompt) > MAX_PERSONA_PROMPT:
        errors["system_prompt"] = f"The system prompt is limited to {MAX_PERSONA_PROMPT:,} characters."
    if errors:
        raise _refuse(request, form, data, errors)
    try:
        saved = pm.save_custom_persona(pid, _field(data, "name"), _field(data, "description"), prompt, _field(data, "icon"))
    except (ValueError, OSError) as exc:
        raise _refuse(request, form, data, {getattr(exc, "field", ""): str(exc)})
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
        _flash(request, "ok", "Default persona changed.")
    except ValueError as exc:
        _flash(request, "error", str(exc))
    raise _redirect("/personas")


async def persona_calls(request: web.Request) -> web.Response:
    from bananabot import persona_manager as pm

    try:
        pm.set_voice_persona(_field(await request.post(), "id") or None)
        _flash(request, "ok", "Persona in calls saved.")
    except ValueError as exc:
        _flash(request, "error", str(exc))
    raise _redirect("/personas")


ROUTES = [
    web.get("/personas", personas_page),
    web.get("/personas/edit", persona_edit),
    web.post("/personas/save", persona_save),
    web.post("/personas/delete", persona_delete),
    web.post("/personas/default", persona_default),
    web.post("/personas/calls", persona_calls),
]
