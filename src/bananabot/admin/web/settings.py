"""settings.py — the Settings page: diagnostics, worker addresses, runtime settings."""
from __future__ import annotations

import asyncio
from typing import Any

from aiohttp import web

from bananabot.admin import registry
from bananabot.admin.web.auth import APP_HOST, REQ_SESSION, Session, _flash
from bananabot.admin.web.layout import (
    _button, _card, _chip, _confirm_dialog, _field, _page, _post_form, _redirect, _return_field, _return_to, _row, _safe_url,
    _setting_row, _text_input, e,
)
from bananabot.log import get_logger

log = get_logger(__name__)


def _uptime(seconds: float) -> str:
    mins, secs = divmod(int(seconds), 60)
    hours, mins = divmod(mins, 60)
    days, hours = divmod(hours, 24)
    return (f"{days}d " if days else "") + (f"{hours}h " if hours or days else "") + f"{mins}m {secs}s"


REACHABILITY_BUDGET_SECONDS = 2.0


async def _worker_states() -> dict[str, bool | None]:
    """Whether each worker answers: checked in parallel, with 2 s in total.
    None means it did not answer in time."""
    from bananabot import services

    tasks = {key: asyncio.ensure_future(services.is_reachable(key)) for key in services.SERVICES}
    if tasks:
        await asyncio.wait(tasks.values(), timeout=REACHABILITY_BUDGET_SECONDS)
    states: dict[str, bool | None] = {}
    for key, task in tasks.items():
        if not task.done():
            task.cancel()
            states[key] = None
        else:
            states[key] = False if task.exception() else bool(task.result())
    return states


async def _diagnostics_card(session: Session, host: Any) -> str:
    import math
    import time

    from bananabot import generation, services
    from bananabot.config import config

    started = getattr(host, "start_time", None)
    uptime = _uptime(time.time() - started) if isinstance(started, (int, float)) else "unknown"
    latency = host.latency()
    ping = f"{latency * 1000:.0f} ms" if isinstance(latency, (int, float)) and math.isfinite(latency) else "not connected"
    ops = len(generation.active_ops)
    try:
        from bananabot.rag import embedding_status

        info = embedding_status()
        if info.get("exists"):
            rag = f"{info.get('total', 0)} chunks in {info.get('collections', 0)} collections"
            if info.get("stale", 0) > 0:
                rag += f", {info['stale']} stale"
        else:
            rag = "empty or not initialised"
    except Exception:
        rag = "unavailable"
    try:
        voice = host.voice_sessions()
    except Exception:
        voice = []
    voice_lines = "; ".join(
        f"{v.guild} / {v.channel}" + (f", playing {v.now_playing}" if v.now_playing else "") for v in voice[:8]
    )
    states = await _worker_states()

    facts = (
        _row("Uptime", e(uptime), icon="monitoring")
        + _row("WebSocket latency", e(ping), icon="cloud")
        + _row("Active operations", e(f"{ops} in flight" if ops else "idle"), icon="build")
        + _row("Knowledge base", e(rag), icon="database")
        + _row("Sandbox", f"<code>{e(_safe_url(config.sandbox_host) if config.sandbox_host else 'not configured')}</code>", icon="memory")
        + _row("Voice channels", e(f"{len(voice)}" + (f": {voice_lines}" if voice_lines else "")), icon="record_voice_over")
    )
    workers = ""
    for key, svc in services.SERVICES.items():
        state = states[key]
        chip = (
            _chip("reachable", "tonal") if state else _chip("no answer", "error") if state is None else _chip("unreachable", "error")
        )
        default = " (default)" if services.is_default(key) else ""
        workers += _row(svc.label, f"<code>{e(_safe_url(services.get_service_url(key)))}</code>{e(default)}", chip, icon="hub")
    abort = _post_form(session, "/settings/abort", _button("Abort all in-flight", "outlined", cls="danger", icon="dangerous"), confirm="confirm-abort")
    leave = _post_form(session, "/settings/leave_voice", _button("Leave all voice channels", "outlined", icon="volume_off"))
    return (
        _card("Diagnostics", facts + workers + f'<div class=actions>{abort}{leave}</div>', icon="monitoring")
        + _confirm_dialog(
            "confirm-abort", "Abort everything in flight?",
            "Every running generation is cancelled now. Users are told it was cancelled by an admin.", "Abort all",
        )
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
    return _card("Worker addresses", _post_form(
        session, "/settings/workers",
        f'<p class=support>Blank restores the default.</p>{fields}<div class=actions>{_button("Save", "filled")}</div>',
    ), icon="hub")


def _admins_card(session: Session) -> str:
    from bananabot import permissions

    legacy = permissions.legacy_admin()
    persisted = permissions.persisted_admins()
    rows = []
    for pid in sorted(permissions.effective_admins()):
        if pid in persisted:
            control = _post_form(
                session, "/settings/admins/remove",
                f'<input type=hidden name=id value="{e(pid)}">{_return_field("/settings")}'
                + _button("Remove", "text", icon="delete"),
                confirm="confirm-remove-admin",
            )
            rows.append(_row(pid, "", control, icon="lock"))
        else:
            rows.append(_row(pid, "From legacy config, can't be removed here.", icon="lock"))
    bad = permissions.invalid_legacy_admin()
    if bad:
        rows.insert(0, _row(
            "Legacy ADMIN_USER_ID ignored",
            f"The value {e(bad)} is not a number, so it grants nothing. Add the admin below instead.",
            _chip("warning", "error"), icon="lock",
        ))
    if not rows:
        rows.append(_row("No admins", "Add one below to use the admin-only commands.", icon="lock"))
    add = _post_form(
        session, "/settings/admins/add",
        f'{_return_field("/settings")}'
        + _text_input(
            "admin_id", "Add an admin", "", hint="A platform and user id, such as discord:123456789.",
            extra='maxlength=200 autocomplete=off autocapitalize=none spellcheck=false placeholder="discord:123456789"',
        )
        + f'<div class=actions>{_button("Add", "filled")}</div>',
    )
    return _card("Admins", "".join(rows) + add, icon="lock") + _confirm_dialog(
        "confirm-remove-admin", "Remove this admin?", "They lose access to the admin-only commands.", "Remove",
    )


async def admin_add_post(request: web.Request) -> web.Response:
    from bananabot import permissions

    data = await request.post()
    back = _return_to(data, "/settings")
    try:
        pid = permissions.add_admin(_field(data, "admin_id"))
    except ValueError as exc:
        _flash(request, "error", str(exc))
    else:
        _flash(request, "ok", f"{pid} added as an admin.")
    raise _redirect(back)


async def admin_remove_post(request: web.Request) -> web.Response:
    from bananabot import permissions

    data = await request.post()
    back = _return_to(data, "/settings")
    try:
        pid = permissions.remove_admin(_field(data, "id"))
    except ValueError as exc:
        _flash(request, "error", str(exc))
    else:
        _flash(request, "ok", f"{pid} is no longer an admin.")
    raise _redirect(back)


async def abort_post(request: web.Request) -> web.Response:
    from bananabot import generation

    cancelled = 0
    for key in list(generation.active_ops):
        if await generation.cancel_active_op(key, "web-admin", "the web admin page"):
            cancelled += 1
    log.info(f"Web admin cancelled {cancelled} in-flight operation(s).")
    _flash(request, "ok", f"Cancelled {cancelled} operation(s).")
    raise _redirect("/settings")


async def leave_voice_post(request: web.Request) -> web.Response:
    try:
        left = await request.app[APP_HOST].leave_all_voice()
    except Exception as exc:
        _flash(request, "error", f"Could not leave voice: {exc}")
    else:
        log.info(f"Web admin left {left} voice channel(s).")
        _flash(request, "ok", f"Left {left} voice channel(s).")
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
        await _diagnostics_card(session, request.app[APP_HOST]),
        _workers_card(session),
        _admins_card(session),
        '<search class=search data-filter-box><label for=settings-filter>Filter settings</label>'
        '<input type=search id=settings-filter autocomplete=off autocapitalize=none spellcheck=false enterkeyhint=search></search>',
        '<p class=hint id=filter-empty role=status hidden>No settings match that filter.</p>',
        '<p class=support>Type a value and press Set, or Clear to restore the default.</p>',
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
    web.post("/settings/abort", abort_post),
    web.post("/settings/leave_voice", leave_voice_post),
    web.post("/settings/workers", workers_post),
    web.post("/settings/admins/add", admin_add_post),
    web.post("/settings/admins/remove", admin_remove_post),
]
