from __future__ import annotations

from typing import TYPE_CHECKING
from urllib.parse import quote

from aiohttp import web

from bananabot.admin.web.auth import REQ_SESSION, Session, _draft, _flash, _refuse
from bananabot.admin.web.layout import (
    _button, _card, _chip, _confirm_dialog, _field, _id_input, _link_button, _page, _post_form, _redirect, _row, _text_area,
    _text_input, e,
)

MAX_PERSONA_PROMPT = 20_000

if TYPE_CHECKING:
    from bananabot.knowledge.persona_manager import Persona


def _use_form(session: Session, personas: list[Persona], chat_id: str, calls_id: str | None) -> str:
    """Who the bot is in each place it talks, saved together."""
    def select(name: str, current: str, first: str = "") -> str:
        options = first + "".join(
            f'<option value="{e(p.id)}"{" selected" if p.id == current else ""}>{e(p.name)}</option>' for p in personas
        )
        return f"<select id=persona-{name} name={name}>{options}</select>"

    same = f'<option value=""{"" if calls_id else " selected"}>Same as in chat</option>'
    return _post_form(session, "/personas/use", (
        _row("In chat", "Unless someone picks another one in /ask.", select("chat", chat_id), icon="chat", label_for="persona-chat")
        + _row("In calls", "When it talks in a voice channel.", select("calls", calls_id or "", same), icon="call",
               label_for="persona-calls")
        + f'<div class=actions>{_button("Save", "tonal", about="Who the bot is")}</div>'
    ), cls="settings")


def _persona_row(p: Persona, chat_id: str, calls_id: str) -> str:
    tags = (
        (_chip("in chat", "tonal") if p.id == chat_id else "") + (_chip("in calls", "tonal") if p.id == calls_id else "")
        + (_chip("built-in") if p.is_builtin else "")
    )
    pid = quote(p.id, safe="")
    control = (
        _link_button("Copy", f"/personas/edit?from={pid}", icon="add") if p.is_builtin
        else _link_button("Edit", f"/personas/edit?id={pid}", icon="edit")
    )
    return _row(p.name, e(p.description), control, icon="theater_comedy", avatar=True,
                tags=f"<span class=tags>{tags}</span>" if tags else "")


async def personas_page(request: web.Request) -> web.Response:
    from bananabot.knowledge import persona_manager as pm

    session: Session = request[REQ_SESSION]
    personas, chat_id, calls_id = pm.list_personas(), pm.get_global_default_persona_id(), pm.get_voice_persona_id()
    return _page(session, "Personas", (
        _card("Who the bot is", _use_form(session, personas, chat_id, calls_id))
        + _card("All personas", (
            '<p class="support intro">Built-in ones can\'t be changed: copy one to make your own version.</p>'
            + "".join(_persona_row(p, chat_id, calls_id or chat_id) for p in personas)
            + f'<div class=actions>{_link_button("New persona", "/personas/edit", "tonal", icon="add")}</div>'
        ))
    ), current="/personas")


async def persona_edit(request: web.Request) -> web.Response:
    from bananabot.knowledge import persona_manager as pm

    session: Session = request[REQ_SESSION]
    pid = request.query.get("id", "")
    persona = pm.get_persona(pid) if pid else None
    if pid and (persona is None or persona.is_builtin):
        _flash(request, "error", "That persona can't be edited.")
        raise _redirect("/personas")
    draft = _draft(request)
    # `from` starts a new persona with another one's text.
    start = persona or pm.get_persona(request.query.get("from", ""))
    name = "" if start is None else start.name if persona else f"{start.name} copy"
    prompt = draft.value("system_prompt", start.system_prompt if start else "")
    form = (
        _id_input(persona.id if persona else "", draft, 64)
        + _text_input("name", "Name", name, extra="required maxlength=80", draft=draft)
        + _text_input("icon", "Icon", start.icon if start else "🎭", hint="An emoji shown next to the name in chat menus.",
                      extra="maxlength=16", draft=draft)
        + _text_input("description", "Description", start.description if start else "", extra="maxlength=300", draft=draft)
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
    from bananabot.knowledge import persona_manager as pm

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
    from bananabot.knowledge import persona_manager as pm

    data = await request.post()
    try:
        deleted = pm.delete_custom_persona(_field(data, "id"))
        _flash(request, "ok" if deleted else "error", "Persona deleted." if deleted else "No such persona.")
    except (ValueError, OSError) as exc:
        _flash(request, "error", str(exc))
    raise _redirect("/personas")


async def persona_use(request: web.Request) -> web.Response:
    from bananabot.knowledge import persona_manager as pm

    data = await request.post()
    chat, calls = _field(data, "chat"), _field(data, "calls")
    if pm.get_persona(chat) is None or (calls and pm.get_persona(calls) is None):
        _flash(request, "error", "That persona no longer exists.")
    else:
        pm.set_global_default_persona(chat)
        pm.set_voice_persona(calls or None)
        _flash(request, "ok", "Saved who the bot is.")
    raise _redirect("/personas")


ROUTES = [
    web.get("/personas", personas_page),
    web.get("/personas/edit", persona_edit),
    web.post("/personas/save", persona_save),
    web.post("/personas/delete", persona_delete),
    web.post("/personas/use", persona_use),
]
