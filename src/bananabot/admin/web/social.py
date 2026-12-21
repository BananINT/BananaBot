"""social.py — the Social page: platforms, conversation settings, capabilities."""
from __future__ import annotations

from typing import Any

from aiohttp import web

from bananabot.admin import registry
from bananabot.admin.web.auth import APP_HOST, REQ_SESSION, Session
from bananabot.admin.web.layout import (
    _button, _card, _chip, _confirm_dialog, _field, _link_button, _page, _post_form, _redirect, _row, _setting_row,
    _switch_row, e,
)
from bananabot.admin.web.auth import _flash
from bananabot.log import get_logger

log = get_logger(__name__)


_SOURCE_NOTES = {
    "config": ("Set", "tonal"),
    "legacy": ("Set (from legacy config)", "tonal"),
    "unset": ("Not set", ""),
}


def _credential_rows(session: Session, spec: Any) -> str:
    """One row per credential: whether it is set (never its value), a field to
    replace it and a button to clear it."""
    from bananabot.platform import catalog

    rows = []
    for cred in spec.credentials:
        text, kind = _SOURCE_NOTES[catalog.credential_source(spec.name, cred.key)]
        cid = f"cred-{spec.name}-{cred.key}"
        hidden = (
            f'<input type=hidden name=platform value="{e(spec.name)}">'
            f'<input type=hidden name=key value="{e(cred.key)}">'
        )
        form = _post_form(
            session, "/social/platforms/credential",
            f'{hidden}<input type=password id="{e(cid)}" name=value autocomplete=new-password '
            f'autocapitalize=none spellcheck=false maxlength={catalog.MAX_CREDENTIAL_CHARS} placeholder="New value">'
            + _button("Set", "filled", name="action", value="set", about=f"{spec.label} {cred.label}"),
        )
        clear = _post_form(
            session, "/social/platforms/credential",
            f'{hidden}' + _button("Clear", "text", name="action", value="clear", about=f"{spec.label} {cred.label}"),
            confirm="confirm-clear-credential",
        )
        rows.append(_row(
            cred.label, "Clearing leaves it unset until you set it again.", form + clear,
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


def _platform_chip_and_facts(spec: Any, status: Any, running: set[str], enabled: set[str]) -> tuple[str, str]:
    """The status chip and the supporting line of one platform's row."""
    from bananabot.platform import catalog

    state = catalog.platform_state(spec.name)
    facts = ""
    if status is not None:
        limits = status.limits
        upload = f"{limits.max_upload_bytes / (1024 * 1024):g} MB" if limits.max_upload_bytes else "none, text only"
        facts = (
            f"{e(status.status)}<br>Message limit {limits.max_message_len:,} characters · "
            f"upload limit {upload} · markdown: {e(limits.markdown)}"
        )
    if state is not None:
        label = {"needs_setup": "needs setup", "failed": "failed"}.get(state.kind, "stopped")
        return _chip(label, "error" if state.kind == "failed" else ""), f"{e(state.reason)}" + (f"<br>{facts}" if facts else "")
    if spec.name in running:
        connected = status is not None and status.connected
        return _chip("connected" if connected else "offline", "tonal" if connected else ""), facts
    if spec.name not in enabled:
        return _chip("disabled"), facts
    # Nothing registered at all (starting, or offline): the page shows Discord
    # as it always has, offline.
    return (_chip("offline") if status is not None else _chip("not running")), facts


def _platform_card(session: Session, platforms: list[Any]) -> str:
    """One row per platform the catalogue knows (status, limits, enable switch),
    each followed by its credential rows."""
    from bananabot.platform import catalog, registry as platform_registry

    live = {p.name: p for p in platforms}
    enabled = set(catalog.enabled_platforms())
    running = {a.name for a in platform_registry.adapters()}
    # A platform that stopped or needs setup is shown with its own state; it
    # does not make the page ask for a restart.
    pending = {n for n in enabled if catalog.platform_state(n) is None}
    rows = []
    for spec in catalog.specs().values():
        chip, facts = _platform_chip_and_facts(spec, live.get(spec.name), running, enabled)
        cid = f"enabled-{spec.name}"
        toggle = _post_form(
            session, "/social/platforms/enabled",
            f'<input type=hidden name=platform value="{e(spec.name)}">'
            f'<input type=checkbox id="{e(cid)}" name=enabled value=1{" checked" if spec.name in enabled else ""}>'
            f'<label for="{e(cid)}">Enabled</label>' + _button("Save", "tonal", about=spec.label),
            confirm="confirm-disable-platform" if spec.name in enabled else "",
        )
        rows.append(_row(spec.label, facts, toggle, icon="forum", avatar=True, tags=f'<span class=tags>{chip}</span>'))
        rows.append(_account_row(spec) + _credential_rows(session, spec))
    note = ""
    if running and pending != running:
        note = '<p class=support role=status>Restart to apply: the enabled platforms differ from the running ones.</p>'
    reset = _post_form(
        session, "/social/platforms/enabled",
        f'<input type=hidden name=reset value=1>{_button("Reset to default", "text")}',
    )
    return (
        _card(
            "Platforms",
            "".join(rows) + note + f'<div class=actions>{reset}</div>'
            "<p class=support>Which platforms run, and their credentials, apply on restart. "
            "A credential is stored in config.json and travels over this page's own connection "
            "(plain HTTP unless you put it behind HTTPS); it is never shown again.</p>",
            icon="forum",
        )
        + _confirm_dialog(
            "confirm-clear-credential", "Clear this credential?",
            "The platform will not be able to connect after the next restart until you set it again.", "Clear",
        )
        + _confirm_dialog(
            "confirm-disable-platform", "Save the enabled platforms?",
            "A platform you leave unchecked stops running after the next restart.", "Save",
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
            catalog.set_platform_enabled(name, bool(_field(data, "enabled")))
            _flash(request, "ok", "Saved. Restart to apply.")
    except ValueError as exc:
        _flash(request, "error", str(exc))
    raise _redirect("/social")


async def platform_credential_post(request: web.Request) -> web.Response:
    from bananabot.platform import catalog

    data = await request.post()
    platform, key = _field(data, "platform"), _field(data, "key")
    try:
        if _field(data, "action") == "clear":
            catalog.clear_credential(platform, key)
            _flash(request, "ok", "Credential cleared. Restart to apply.")
        else:
            catalog.set_credential(platform, key, _field(data, "value"))
            _flash(request, "ok", "Credential saved. Restart to apply.")
    except ValueError as exc:
        _flash(request, "error", str(exc))
    raise _redirect("/social")


def _support_chips(platforms: list[Any], capability: str) -> str:
    chips = "".join(
        _chip(p.label, "tonal", icon="check_circle") if capability in p.capabilities else _chip(f"Not on {p.label}")
        for p in platforms
    )
    return f'<span class=tags>{chips}</span>'


def _capability_card(
    session: Session, capability: str, platforms: list[Any], switches: list[registry.Switch],
    families: list[Any], group_of: dict[str, str],
) -> str:
    info = registry.CAPABILITY_INFO[capability]
    supported = [p for p in platforms if capability in p.capabilities]
    notes = [e(info.enables)]
    if info.fallback and len(supported) < len(platforms):
        notes.append(f"Where it is missing: {e(info.fallback)}")
    if not supported:
        notes.append("No connected platform supports this; the setting is kept for when one does.")
    inner = [f'<div class=row>{_support_chips(platforms, capability)}<div class=grow><p class=support>{" ".join(notes)}</p></div></div>']
    inner += [
        _switch_row(session, sw, group_of[sw.key], return_to="/social", card_title=info.label) for sw in switches
    ]
    for fam in families:
        count = f"{fam.tool_count} tool{'s' if fam.tool_count != 1 else ''}"
        only = registry.family_platforms(fam.name)
        scope = f" · {' / '.join(sorted(n.capitalize() for n in only))} only" if only else ""
        inner.append(_row(fam.name, f"{'On' if fam.enabled else 'Off'} · {count}{scope}", icon="build"))
    if families:
        inner.append(f'<div class=actions>{_link_button("Manage in Tools & MCP", "/tools", "text", icon="build")}</div>')
    return _card(info.label, "".join(inner), icon=info.icon)


async def social_page(request: web.Request) -> web.Response:
    from bananabot.tools import TOOL_FAMILIES
    from bananabot.tools.families import list_families

    session: Session = request[REQ_SESSION]
    back = "/social"
    platforms = request.app[APP_HOST].platforms()
    switches = {sw.key: sw for g in registry.SWITCH_GROUP_TITLES for sw in registry.switches(g)}
    group_of = {sw.key: g for g in registry.SWITCH_GROUP_TITLES for sw in registry.switches(g)}
    family_info = {f.name: f for f in list_families(TOOL_FAMILIES)}

    def switch(key: str) -> str:
        return _switch_row(session, switches[key], group_of[key], return_to=back)

    conversation = (
        switch("bot_replies") + switch("banter")
        + "".join(_setting_row(session, k, return_to=back) for k in ("banter_chance", "banter_min_messages", "banter_cooldown_seconds"))
        + "".join(_setting_row(session, k, return_to=back) for k in ("message_record_per_conversation", "message_record_retention_days"))
        + "<p class=support>The message record is what platforms without history are read from.</p>"
    )
    parts = [_platform_card(session, platforms), _card("Conversation", conversation, icon="chat_bubble")]

    plain: list[str] = []
    for capability, info in registry.CAPABILITY_INFO.items():
        cap_switches = registry.switches_requiring(capability)
        cap_families = [family_info[n] for n in registry.families_requiring(capability) if n in family_info]
        if cap_switches or cap_families:
            parts.append(_capability_card(session, capability, platforms, cap_switches, cap_families, group_of))
        else:
            plain.append(_row(
                info.label, e(info.enables), icon=info.icon, tags=_support_chips(platforms, capability),
            ))
    if plain:
        parts.append(_card("Other capabilities", "".join(plain), icon="tune"))
    return _page(session, "Social", "".join(parts), current="/social")


ROUTES = [
    web.get("/social", social_page),
    web.post("/social/platforms/enabled", platform_enabled_post),
    web.post("/social/platforms/credential", platform_credential_post),
]
