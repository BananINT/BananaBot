"""settings.py — the Settings page: how replies look and behave, runtime
settings, worker addresses."""
from __future__ import annotations

from aiohttp import web

from bananabot.admin import registry
from bananabot.admin.web.auth import REQ_SESSION, Session, _flash
from bananabot.admin.web.layout import (
    _button, _card, _field, _page, _plain, _post_form, _redirect, _return_to, _row, _setting_row, _switch_row, _text_input,
    e,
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
    names = " ".join(svc.label for svc in services.SERVICES.values())
    form = _post_form(
        session, "/settings/workers",
        f'<p class="support intro">Blank restores the default.</p>{fields}<div class=actions>{_button("Save", "filled")}</div>',
    )
    return _card(
        "Worker addresses", f'<div data-filter="worker addresses url {e(names.lower())}">{form}</div>',
        attrs=" data-filter-card",
    )


def _switch_cards(session: Session) -> list[str]:
    """How replies look and what they use. Platform-dependent switches live on
    the Social page."""
    cards = []
    for group, title in registry.SWITCH_GROUP_TITLES.items():
        rows = [
            _switch_row(
                session, sw, group, return_to="/settings", filter_text=f"{_plain(sw.label)} {sw.description} {sw.key} {title}",
            )
            for sw in registry.switches(group) if sw.key not in registry.SOCIAL_SWITCH_KEYS
        ]
        if group == "traces":
            rows.insert(0, _thinking_row(session))
        if rows:
            cards.append(_card(title, "".join(rows), attrs=" data-filter-card"))
    return cards


def _thinking_row(session: Session) -> str:
    mode = registry.thinking_mode()
    options = "".join(
        f'<option value="{m}"{" selected" if m == mode else ""}>{m}</option>' for m in registry.THINKING_MODES
    )
    return _row(
        "Thinking mode", "auto defers to the model; on and off force it.",
        _post_form(session, "/thinking", (
            f"<select id=thinking-mode name=mode>{options}</select>" + _button("Apply", "tonal", about="Thinking mode")
        )),
        icon="psychology", label_for="thinking-mode", filter_text="thinking mode reasoning auto on off",
    )


async def thinking_post(request: web.Request) -> web.Response:
    data = await request.post()
    try:
        registry.set_thinking_mode(_field(data, "mode"))
        _flash(request, "ok", "Thinking mode updated.")
    except ValueError as exc:
        _flash(request, "error", str(exc))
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
        '<search class=search data-filter-box><label for=settings-filter>Filter settings</label>'
        '<input type=search id=settings-filter autocomplete=off autocapitalize=none spellcheck=false enterkeyhint=search></search>',
        '<p class=hint id=filter-empty role=status hidden>No settings match that filter.</p>',
        *_switch_cards(session),
        '<p class="support page-note">Type a value and press Set, or Clear to restore the default.</p>',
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
    parts.append(_workers_card(session))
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


ROUTES = [
    web.get("/settings", settings_page),
    web.post("/settings", settings_post),
    web.post("/settings/workers", workers_post),
    web.post("/thinking", thinking_post),
]
