"""settings.py — the Settings page: how replies look and behave, runtime
settings, worker addresses."""
from __future__ import annotations

from aiohttp import web

from bananabot.admin import registry
from bananabot.admin.web.auth import REQ_SESSION, Session, _flash
from bananabot.admin.web.layout import (
    _SHOWN_UNITS, _button, _card, _field, _page, _plain, _post_form, _redirect, _reset_form, _return_to, _row,
    _settings_form, _shown, _switch_row, _text_input, e,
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
        f'<p class="support intro">Blank restores the default.</p>{fields}<div class=actions>{_button("Save", "tonal", about="Worker addresses")}</div>',
    )
    return _card(
        "Worker addresses", f'<div data-filter="worker addresses url {e(names.lower())}">{form}</div>',
        attrs=" data-filter-card",
    )


def _switch_rows(session: Session, group: str) -> str:
    """One group's switches, except the platform-dependent ones, which live on
    the Social page."""
    title = registry.SWITCH_GROUP_TITLES[group]
    rows = [
        _switch_row(
            session, sw, group, return_to="/settings",
            filter_text=f"{_plain(sw.label)} {sw.description} {sw.key} {title}",
        )
        for sw in registry.switches(group) if sw.key not in registry.SOCIAL_SWITCH_KEYS
    ]
    if group == "traces":
        rows.insert(0, _thinking_row(session))
    return "".join(rows)


def _cards(session: Session) -> list[str]:
    """Switches, then numbers. A group and a section with one title share a card."""
    cards = {title: _switch_rows(session, group) for group, title in registry.SWITCH_GROUP_TITLES.items()}
    for section in registry.SETTINGS_SECTIONS:
        # The social settings live on the Social page; skip sections left empty.
        keys = [k for k in section.keys if k not in registry.SOCIAL_SETTING_KEYS]
        if keys:
            form = _settings_form(session, section.label, keys, filter_text=section.label)
            cards[section.label] = cards.get(section.label, "") + form
    return [_card(title, inner, attrs=" data-filter-card") for title, inner in cards.items() if inner]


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
    return _page(session, "Settings", "".join([
        # Rendered in place for everyone; admin.css hides it without scripting and
        # admin.js makes it filter, so nothing moves when the script loads.
        '<search class=search data-filter-box><label for=settings-filter>Filter settings</label>'
        '<input type=search id=settings-filter autocomplete=off autocapitalize=none spellcheck=false enterkeyhint=search></search>',
        '<p class=hint id=filter-empty role=status hidden>No settings match that filter.</p>',
        *_cards(session),
        _workers_card(session),
        _reset_form(session),
    ]), current="/settings")


def _save(key: str, text: str) -> str:
    """Save one setting from its field; returns an error line, or ""."""
    if not text:
        registry.clear_setting(key)
        return ""
    if key in _SHOWN_UNITS:
        try:
            text = str(round(float(text) * _SHOWN_UNITS[key][0]))
        except (ValueError, OverflowError):
            pass  # not a number: set_setting says so
    return registry.set_setting(key, text)


async def settings_post(request: web.Request) -> web.Response:
    """Save one card's fields, or reset the one setting named by `reset`."""
    data = await request.post()
    back = _return_to(data, "/settings")
    allowed = [k for s in registry.SETTINGS_SECTIONS for k in s.keys]
    if key := _field(data, "reset"):
        if key in allowed:
            registry.clear_setting(key)
            _flash(request, "ok", f"{registry.describe_setting(key).label} reset to its default.")
        else:
            _flash(request, "error", "Unknown setting.")
        raise _redirect(back)
    saved, errors = [], []
    for key in allowed:
        text = _field(data, f"setting-{key}").strip()
        view = registry.describe_setting(key)
        if f"setting-{key}" not in data or text == _shown(key, view.current):
            continue
        if err := _save(key, text):
            errors.append(err)
        else:
            saved.append(view.label)
    if errors:
        _flash(request, "error", " ".join(errors))
    if saved:
        _flash(request, "ok", f"Saved: {', '.join(saved)}.")
    elif not errors:
        _flash(request, "ok", "Nothing changed.")
    raise _redirect(back)


ROUTES = [
    web.get("/settings", settings_page),
    web.post("/settings", settings_post),
    web.post("/settings/workers", workers_post),
    web.post("/thinking", thinking_post),
]
