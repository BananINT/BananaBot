"""overview.py — the Overview page: switches, lockdown, thinking mode."""
from __future__ import annotations

from aiohttp import web

from bananabot.admin import registry
from bananabot.admin.web.auth import REQ_SESSION, Session, _flash
from bananabot.admin.web.layout import (
    _card, _confirm_dialog, _button, _field, _page, _plain, _post_form, _redirect, _return_to, _row, _switch_row,
    _toggle_form,
)
from bananabot.log import get_logger

log = get_logger(__name__)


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


ROUTES = [
    web.get("/", overview),
    web.post("/switch", switch_post),
    web.post("/lockdown", lockdown_post),
    web.post("/thinking", thinking_post),
]
