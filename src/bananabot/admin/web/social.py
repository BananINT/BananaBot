"""social.py — the Social page: a card per platform, and how the bot behaves in chat."""
from __future__ import annotations

from typing import Any

from aiohttp import web

from bananabot.admin import registry
from bananabot.admin.web.auth import APP_HOST, REQ_SESSION, Session, _draft, _flash
from bananabot.admin.web.layout import (
    Draft, _button, _card, _chip, _confirm_dialog, _field, _icon, _link_button, _page, _post_form, _redirect, _reset_form, _restart_form,
    _row, _settings_form, _switch_row, _toggle_form, e,
)
from bananabot.log import get_logger

log = get_logger(__name__)


_SOURCE_NOTES = {
    "config": ("Set", "tonal"),
    "legacy": ("Set (from legacy config)", "tonal"),
    "unset": ("Not set", ""),
}


def _credential_rows(session: Session, spec: Any) -> str:
    """One row per credential: whether it is set (never its value), a field to
    replace it and, once set, a button to clear it."""
    from bananabot.platform import catalog

    rows = []
    for cred in spec.credentials:
        source = catalog.credential_source(spec.name, cred.key)
        text, kind = _SOURCE_NOTES[source]
        note = (
            "Comes from the old configuration. Replace it to keep it in config.json."
            if source == "legacy" else "Kept in config.json and never shown again."
        )
        is_set = kind == "tonal"
        about = f"{spec.label} {cred.label}"
        cid = f"cred-{spec.name}-{cred.key}"
        hidden = (
            f'<input type=hidden name=platform value="{e(spec.name)}">'
            f'<input type=hidden name=key value="{e(cred.key)}">'
        )
        controls = _post_form(
            session, "/social/platforms/credential",
            f'{hidden}<input type=password id="{e(cid)}" name=value autocomplete=new-password '
            f'autocapitalize=none spellcheck=false maxlength={catalog.MAX_CREDENTIAL_CHARS} placeholder="New value">'
            + _button("Replace" if is_set else "Save", "tonal", name="action", value="set", about=about),
        )
        if is_set:
            controls += _post_form(
                session, "/social/platforms/credential",
                hidden + _button("Clear", "text", name="action", value="clear", about=about),
                confirm="confirm-clear-credential",
            )
        rows.append(_row(
            cred.label, note, controls,
            icon="lock", label_for=cid, tags=f'<span class=tags>{_chip(text, kind)}</span>',
        ))
    return "".join(rows)


def _account_row(spec: Any) -> str:
    """The account the bot runs as, on a platform that has to be given one."""
    from bananabot.admin.web.accounts import account_path
    from bananabot.platform import accounts

    if spec.accounts is None:
        return ""
    current = accounts.active(spec.name)
    people = len(accounts.people(spec.name))
    support = f"Answers {people} {'person' if people == 1 else 'people'}" if people else "Answers nobody yet"
    return _row(
        f"@{current.name}" if current else "No account chosen", support if current else "",
        _link_button("Manage" if current else "Set up", account_path(spec.name), "tonal" if current else "filled"),
        icon="group",
    )


def _platform_state(spec: Any, status: Any, running: set[str], enabled: set[str]) -> tuple[str, str]:
    """(status chip, one line on what is going on) for one platform."""
    from bananabot.platform import catalog

    state = catalog.platform_state(spec.name)
    if state is not None:
        label = {"needs_setup": "needs setup", "failed": "failed"}.get(state.kind, "stopped")
        return _chip(label, "error" if state.kind == "failed" else ""), e(state.reason)
    if spec.name in running:
        connected = status is not None and status.connected
        note = "" if spec.name in enabled else " Restart to apply: it is turned off."
        return _chip("connected", "tonal") if connected else _chip("offline", "error"), e(status.status if status else "") + note
    if spec.name in enabled:
        if running:
            return _chip("waiting"), "Restart to apply: it starts with the bot."
        return _chip("offline", "error"), "Not connected"  # nothing runs: the bot is starting, or this is only the page
    missing = catalog.missing_credentials(spec.name)
    return "", f"Off. Add {e(' and '.join(missing))} below to turn it on." if missing else "Off"


def _features(status: Any) -> str:
    """What the platform can do, and what happens where it can't."""
    from bananabot.tools import TOOL_FAMILIES
    from bananabot.tools.families import list_families

    family_on = {f.name: f.enabled for f in list_families(TOOL_FAMILIES)}
    items = []
    for capability, info in registry.CAPABILITY_INFO.items():
        families = registry.families_requiring(capability)
        if capability not in status.capabilities:
            icon, note = "remove", f"Not available. {info.fallback}".strip()
        elif families and not any(family_on.get(name) for name in families):
            icon, note = "remove", "Its tools are turned off."
        else:
            icon, note = "check_circle", info.enables
        items.append(
            f'<li>{_icon(icon)}<div><span class=label>{e(info.label)}</span><p class=support>{e(note)}</p></div></li>'
        )
    limits = status.limits
    upload = f"files up to {limits.max_upload_bytes / (1024 * 1024):g} MB" if limits.max_upload_bytes else "no files"
    return (
        '<details class=typed><summary>What works here</summary>'
        f"<p class=support>Messages up to {limits.max_message_len:,} characters, {upload}.</p>"
        f'<ul class=features>{"".join(items)}</ul>'
        f'<div class=actions>{_link_button("Manage tools", "/tools", "text", icon="build")}</div></details>'
    )


def _platform_card(session: Session, spec: Any, status: Any, running: set[str], enabled: set[str]) -> str:
    """One platform: whether it runs, what it needs, what it can do."""
    from bananabot.platform import catalog

    on = spec.name in enabled
    chip, note = _platform_state(spec, status, running, enabled)
    cid = f"enabled-{spec.name}"
    name, toggle = e(spec.label), ""
    if on or not catalog.missing_credentials(spec.name):
        name = f'<label for="{e(cid)}">{name}</label>'
        toggle = "<div class=control>" + _toggle_form(
            session, "/social/platforms/enabled", {"platform": spec.name}, on, cid,
            confirm="confirm-disable-platform" if on else "",
        ) + "</div>"
    head = (
        f'<div class=row><span class=avatar>{_icon("forum")}</span><div class=grow>'
        f"<div class=head><h2>{name}</h2>{chip}</div><p class=support>{note}</p></div>{toggle}</div>"
    )
    return _card("", (
        head + _account_row(spec) + _credential_rows(session, spec) + (_features(status) if status is not None else "")
    ), cls="platform")


def _platforms_footer(session: Session, can_restart: bool) -> str:
    from bananabot.platform import catalog

    restart = _restart_form(session) if can_restart else ""
    defaults = " and ".join(s.label for s in catalog.specs().values() if s.name in catalog.DEFAULT_ENABLED)
    reset = ""
    if set(catalog.enabled_platforms()) != set(catalog.DEFAULT_ENABLED):
        reset = _post_form(
            session, "/social/platforms/enabled",
            f'<input type=hidden name=reset value=1>{_button("Reset which platforms run", "text")}',
            confirm="confirm-reset-platforms",
        )
    return (
        '<p class="support page-note">Changes to platforms apply when the bot restarts. What you type here travels '
        "over this page's own connection: plain HTTP unless you put it behind HTTPS.</p>"
        + (f"<div class=actions>{restart}{reset}</div>" if restart or reset else "")
        + _confirm_dialog(
            "confirm-reset-platforms", "Reset which platforms run?",
            f"From the next restart only {defaults} runs. Credentials and accounts are kept.", "Reset",
        )
        + _confirm_dialog(
            "confirm-clear-credential", "Clear this credential?",
            "The platform will not be able to connect after the next restart until you set it again.", "Clear",
        )
        + _confirm_dialog(
            "confirm-disable-platform", "Turn this platform off?",
            "It stops running at the next restart, and nobody can reach the bot there.", "Turn off",
        )
    )


async def platform_enabled_post(request: web.Request) -> web.Response:
    from bananabot.platform import catalog

    data = await request.post()
    try:
        if _field(data, "reset"):
            catalog.reset_enabled()
            _flash(request, "ok", "Enabled platforms reset to the default. Restart to apply.")
        else:
            name = _field(data, "platform")
            catalog.set_platform_enabled(name, _field(data, "value") == "on")
            verb = "starts" if _field(data, "value") == "on" else "stops"
            _flash(request, "ok", f"{catalog.spec_for(name).label} {verb} at the next restart.")
    except ValueError as exc:
        _flash(request, "error", str(exc))
    raise _redirect("/social")


def _credential_label(platform: str, key: str) -> str:
    from bananabot.platform import catalog

    spec = catalog.spec_for(platform)
    return f"{spec.label} {next(c.label for c in spec.credentials if c.key == key)}"


async def platform_credential_post(request: web.Request) -> web.Response:
    from bananabot.platform import catalog

    data = await request.post()
    platform, key = _field(data, "platform"), _field(data, "key")
    try:
        if _field(data, "action") == "clear":
            catalog.clear_credential(platform, key)
            _flash(request, "ok", f"{_credential_label(platform, key)} cleared. Restart to apply.")
        else:
            catalog.set_credential(platform, key, _field(data, "value"))
            _flash(request, "ok", f"{_credential_label(platform, key)} saved. Restart to apply.")
    except ValueError as exc:
        _flash(request, "error", str(exc))
    raise _redirect("/social")


def _conversation_card(session: Session, platforms: list[Any], draft: Draft) -> str:
    """How the bot behaves in chat, on every platform."""
    rows = ""
    for group in registry.SWITCH_GROUP_TITLES:
        for sw in registry.switches(group):
            if sw.key in registry.SOCIAL_SWITCH_KEYS:
                rows += _switch_row(session, sw, group, return_to="/social", platforms=platforms)
    return _card("Conversation", (
        '<p class="support intro">The same on every platform. Changes here apply at once.</p>' + rows
        + _settings_form(session, "Conversation", registry.SOCIAL_SETTING_KEYS, return_to="/social", draft=draft)
        + "<p class=support>The message record is what the bot reads back where a platform keeps no history.</p>"
    ), icon="chat_bubble")


async def social_page(request: web.Request) -> web.Response:
    from bananabot.platform import catalog, registry as platform_registry

    session: Session = request[REQ_SESSION]
    host = request.app[APP_HOST]
    platforms = host.platforms()
    live = {p.name: p for p in platforms}
    running = {a.name for a in platform_registry.adapters()}
    enabled = set(catalog.enabled_platforms())
    cards = [_platform_card(session, spec, live.get(spec.name), running, enabled) for spec in catalog.specs().values()]
    return _page(session, "Social", (
        "".join(cards) + _platforms_footer(session, host.can_restart()) + _conversation_card(session, platforms, _draft(request))
        + _reset_form(session, return_to="/social")
    ), current="/social")


ROUTES = [
    web.get("/social", social_page),
    web.post("/social/platforms/enabled", platform_enabled_post),
    web.post("/social/platforms/credential", platform_credential_post),
]
