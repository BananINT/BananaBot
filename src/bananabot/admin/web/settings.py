"""settings.py — the Settings page: how replies look and behave, limits, and
the technical settings under Advanced."""
from __future__ import annotations

from aiohttp import web

from bananabot.admin import registry
from bananabot.admin.web.auth import REQ_SESSION, Session, _draft, _flash, _refuse
from bananabot.admin.web.layout import (
    _SHOWN_UNITS, Draft, _button, _card, _field, _icon, _page, _plain, _post_form, _redirect, _reset_form, _return_to, _row,
    _settings_form, _shown, _switch_row, _text_area, _text_input, e,
)


def _workers_card(session: Session, draft: Draft) -> str:
    from bananabot.workers import services

    fields = "".join(
        _text_input(
            f"worker_{key}", svc.label, services.get_service_url(key), hint=f"Default: {svc.default}", draft=draft,
            extra=f'maxlength=300 inputmode=url autocapitalize=none spellcheck=false placeholder="{e(svc.default)}"',
        )
        for key, svc in services.SERVICES.items()
    )
    names = " ".join(svc.label for svc in services.SERVICES.values())
    form = _post_form(
        session, "/settings/workers",
        f'<p class="support intro">Where the helper services answer. Blank restores the default.</p>{fields}'
        f'<div class=actions>{_button("Save", "tonal", about="Worker addresses")}</div>',
    )
    return _card(
        "Worker addresses", f'<div data-filter="worker addresses url {e(names.lower())}">{form}</div>',
        attrs=" data-filter-card",
    )


def _proxies_card(session: Session, draft: Draft) -> str:
    from bananabot.network.outbound_proxy import shown_proxies

    form = _post_form(
        session, "/settings/proxies",
        _text_area(
            "proxies", "Proxy addresses, one per line", "\n".join(shown_proxies()), draft=draft,
            hint="The bot reaches the web through these. Blank means directly. A saved password shows as ***; "
                 "leave its line as it is to keep it.",
            extra='class=short maxlength=4000 autocomplete=off autocapitalize=none spellcheck=false '
                  'placeholder="socks5://10.0.0.2:1080"',
        )
        + f'<div class=actions>{_button("Save", "tonal", about="Outbound proxies")}</div>',
    )
    return _card(
        "Outbound proxies", f'<div data-filter="outbound proxies proxy web network">{form}</div>', attrs=" data-filter-card",
    )


def _dashboard_card() -> str:
    from bananabot.admin import web_settings

    return _card("This dashboard", _row(
        "Port", f"{web_settings.port()}. Changing it from here would cut you off: use "
        "<code>python -m bananabot.admin --port 8090</code> where the bot runs.",
        filter_text="this dashboard web admin port address",
    ), attrs=" data-filter-card")


def _switch_rows(session: Session, group: str) -> str:
    """One group's switches, except the ones the Social and Voice pages own."""
    title = registry.SWITCH_GROUP_TITLES[group]
    rows = [
        _switch_row(
            session, sw, group, return_to="/settings",
            filter_text=f"{_plain(sw.label)} {sw.description} {sw.key} {title}",
        )
        for sw in registry.switches(group) if sw.key not in registry.OWNED_ELSEWHERE
    ]
    if group == "traces":
        rows.insert(0, _thinking_row(session))
    return "".join(rows)


def _cards(session: Session, draft: Draft, *, advanced: bool) -> list[str]:
    """Switches, then numbers. A group and a section with one title share a card."""
    cards = {} if advanced else {
        title: _switch_rows(session, group) for group, title in registry.SWITCH_GROUP_TITLES.items()
    }
    for section in registry.SETTINGS_SECTIONS:
        keys = [k for k in section.keys if k not in registry.OWNED_ELSEWHERE]
        if keys and section.advanced == advanced:
            form = _settings_form(session, section.label, keys, filter_text=section.label, draft=draft)
            cards[section.label] = cards.get(section.label, "") + form
    return [_card(title, inner, attrs=" data-filter-card") for title, inner in cards.items() if inner]


def _advanced(session: Session, draft: Draft) -> str:
    """What few people ever change, folded away; open when one of its fields was refused."""
    cards = _cards(session, draft, advanced=True) + [
        _workers_card(session, draft), _proxies_card(session, draft), _dashboard_card(),
    ]
    technical = {f"setting-{k}" for s in registry.SETTINGS_SECTIONS if s.advanced for k in s.keys}
    wrong = any(name in technical or name == "proxies" or name.startswith("worker_") for name in draft.errors)
    return (
        f'<details class=advanced data-filter-fold{" open" if wrong else ""}><summary>{_icon("expand_more")}'
        "<span><span class=label>Advanced</span><span class=support>Timeouts, helper services, proxies and the "
        f'dashboard\'s port</span></span></summary>{"".join(cards)}</details>'
    )


def _thinking_row(session: Session) -> str:
    mode = registry.thinking_mode()
    options = "".join(
        f'<option value="{m}"{" selected" if m == mode else ""}>{m.capitalize()}</option>' for m in registry.THINKING_MODES
    )
    return _row(
        "Thinking mode", "Whether the model reasons before it answers. Auto leaves it to the model.",
        _post_form(session, "/thinking", (
            f"<select id=thinking-mode name=mode>{options}</select>" + _button("Save", "tonal", about="Thinking mode")
        )),
        icon="psychology", label_for="thinking-mode", filter_text="thinking mode reasoning auto on off",
    )


async def thinking_post(request: web.Request) -> web.Response:
    data = await request.post()
    try:
        registry.set_thinking_mode(_field(data, "mode"))
        _flash(request, "ok", f"Thinking mode set to {registry.thinking_mode()}.")
    except ValueError as exc:
        _flash(request, "error", str(exc))
    raise _redirect("/settings")


async def workers_post(request: web.Request) -> web.Response:
    from bananabot.workers import services

    data = await request.post()
    errors = {}
    for key in services.SERVICES:
        value = _field(data, f"worker_{key}").strip()
        if value == services.get_service_url(key):
            continue
        try:
            services.set_service_url(key, value)
        except ValueError as exc:
            errors[f"worker_{key}"] = str(exc)
    if errors:
        raise _refuse(request, "/settings", data, errors)
    _flash(request, "ok", "Worker addresses saved.")
    raise _redirect("/settings")


async def proxies_post(request: web.Request) -> web.Response:
    from bananabot.network.outbound_proxy import set_proxies

    data = await request.post()
    if error := set_proxies(_field(data, "proxies")):
        raise _refuse(request, "/settings", data, {"proxies": error})
    _flash(request, "ok", "Outbound proxies saved.")
    raise _redirect("/settings")


async def settings_page(request: web.Request) -> web.Response:
    session: Session = request[REQ_SESSION]
    draft = _draft(request)
    return _page(session, "Settings", "".join([
        # Rendered in place for everyone; admin.css hides it without scripting and
        # admin.js makes it filter, so nothing moves when the script loads.
        '<search class=search data-filter-box><label for=settings-filter>Filter settings</label>'
        '<input type=search id=settings-filter autocomplete=off autocapitalize=none spellcheck=false enterkeyhint=search></search>',
        '<p class=hint id=filter-empty role=status hidden>No settings match that filter.</p>',
        '<p class="support page-note">Changes apply at once.</p>',
        *_cards(session, draft, advanced=False),
        _advanced(session, draft),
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
    saved, errors = [], {}
    for key in allowed:
        text = _field(data, f"setting-{key}").strip()
        view = registry.describe_setting(key)
        if f"setting-{key}" not in data or text == _shown(key, view.current):
            continue
        if err := _save(key, text):
            errors[f"setting-{key}"] = err
        else:
            saved.append(view.label)
    if errors:
        if saved:
            _flash(request, "ok", f"Saved: {', '.join(saved)}.")
        raise _refuse(request, back, data, errors)
    if saved:
        _flash(request, "ok", f"Saved: {', '.join(saved)}.")
    else:
        _flash(request, "ok", "Nothing changed.")
    raise _redirect(back)


ROUTES = [
    web.get("/settings", settings_page),
    web.post("/settings", settings_post),
    web.post("/settings/workers", workers_post),
    web.post("/settings/proxies", proxies_post),
    web.post("/thinking", thinking_post),
]
