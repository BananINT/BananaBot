"""social.py — the Social page: platforms, conversation settings, capabilities."""
from __future__ import annotations

from typing import Any

from aiohttp import web

from bananabot.admin import registry
from bananabot.admin.web.auth import APP_BOT, REQ_SESSION, Session
from bananabot.admin.web.layout import (
    _card, _chip, _link_button, _page, _row, _setting_row, _switch_row, e,
)


def _platform_card(platforms: list[Any]) -> str:
    rows = []
    for p in platforms:
        limits = p.limits
        facts = (
            f"{e(p.status)}<br>Message limit {limits.max_message_len:,} characters · "
            f"upload limit {limits.max_upload_bytes / (1024 * 1024):g} MB · markdown: {e(limits.markdown)}"
        )
        rows.append(_row(
            p.label, facts, icon="forum", avatar=True,
            tags=f'<span class=tags>{_chip("connected" if p.connected else "offline", "tonal" if p.connected else "")}</span>',
        ))
    return _card("Platforms", "".join(rows))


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
    from bananabot.platform.running import running_platforms
    from bananabot.tools import TOOL_FAMILIES
    from bananabot.tools.families import list_families

    session: Session = request[REQ_SESSION]
    back = "/social"
    platforms = running_platforms(request.app[APP_BOT])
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
    parts = [_platform_card(platforms), _card("Conversation", conversation, icon="chat_bubble")]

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


ROUTES = [web.get("/social", social_page)]
