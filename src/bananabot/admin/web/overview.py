"""The Overview page: what needs the admin, whether the bot is
working, and the emergency controls. Settings live on their own page."""
from __future__ import annotations

import asyncio
import math
import time
from pathlib import Path

from aiohttp import web

from bananabot.access import account
from bananabot.admin import registry
from bananabot.admin.web.auth import APP_HOST, REQ_SESSION, Session, _flash
from bananabot.admin.web.layout import (
    e, _button, _card, _chip, _confirm_dialog, _field, _icon, _link_button, _live, _page, _plain, _post_form, _redirect,
    _restart_form, _return_to, _row, _safe_url, _toggle_form,
)
from bananabot.interfaces.admin import AdminProcess
from bananabot.log import get_logger

log = get_logger(__name__)

REACHABILITY_BUDGET_SECONDS = 2.0


def _live_key() -> str:
    """What an open page shows that changes by itself: approvals waiting for an
    answer, which chats are linked, and the bot's overall state."""
    from bananabot.access.authorization import authorization_manager

    waiting = [str(p.message_id) for p in authorization_manager.pending()]
    return "|".join([*waiting, "chats", *sorted(account.chats()), _state()[0]])


async def live(request: web.Request) -> web.Response:
    return web.json_response({"key": _live_key(), "activity": _activity()})


def _approvals_card(session: Session) -> str:
    from bananabot.access.authorization import authorization_manager

    rows = []
    for pending in authorization_manager.pending():
        action = pending.action
        buttons = (
            _button("Approve", "filled", name="answer", value="yes", about=action.description)
            + _button("Deny", "text", name="answer", value="no", about=action.description)
        )
        rows.append(_row(
            action.description, f"<code>{e(action.target)}</code><br>Asked for by {e(action.requester_name or 'someone')}",
            _post_form(session, "/approvals", f'<input type=hidden name=id value="{e(pending.message_id)}">{buttons}'),
            icon="lock",
        ))
    return _card("Waiting for your approval", "".join(rows), icon="lock") if rows else ""


async def approval_post(request: web.Request) -> web.Response:
    from bananabot.access.authorization import authorization_manager

    data = await request.post()
    answer = _field(data, "answer")
    if answer not in ("yes", "no"):
        _flash(request, "error", "Approve or deny it.")
    elif await authorization_manager.answer_from_dashboard(_field(data, "id"), answer == "yes"):
        _flash(request, "ok", "Approved." if answer == "yes" else "Denied.")
    else:
        _flash(request, "error", "That request is no longer waiting for an answer.")
    raise _redirect("/")


def _next_steps_card() -> str:
    """What a new bot still needs; nothing once it is set up."""
    from bananabot.models.model_targets import targets
    from bananabot.platform import registry as platforms

    steps = []
    if not any(platforms.is_connected(a) for a in platforms.adapters()):
        steps.append(("Connect a platform", "No chat platform is running, so nobody can talk to the bot.", "Set up", "/social", "forum"))
    if not targets["chat"].set_up:
        steps.append(("Choose a model", "The bot cannot answer without a chat model.", "Choose", "/models?open=chat", "psychology"))
    if not account.chats():
        steps.append(("Link your chats", "The bot does not know you in chat yet: admin commands and approvals work only here.", "Link", "/account", "person"))
    return _card("Finish setting up", "".join(
        _row(label, e(why), _link_button(action, path, "tonal"), icon=icon) for label, why, action, path, icon in steps
    ), icon="check_circle") if steps else ""


BUILD_DATE_FILE = Path("/app/build-date")  # written by the Dockerfile


def _version() -> str:
    """When the running code was built, to tell whether an update took."""
    try:
        return f"Built {BUILD_DATE_FILE.read_text().strip().replace('T', ' ').replace('Z', ' UTC')}"
    except OSError:
        return "Running from source"


def _uptime(seconds: float) -> str:
    mins, secs = divmod(int(seconds), 60)
    hours, mins = divmod(mins, 60)
    days, hours = divmod(hours, 24)
    return (f"{days}d " if days else "") + (f"{hours}h " if hours or days else "") + f"{mins}m {secs}s"


def _activity() -> str:
    """What the bot is doing now, in a few words; admin.js keeps it current."""
    from bananabot.pipeline import generation

    running = len(generation.active_ops)
    return f"{running} {'request' if running == 1 else 'requests'} in progress" if running else "Idle"


def _voice_calls(host: AdminProcess) -> str:
    try:
        calls = host.voice_sessions()
    except Exception:
        return ""
    return "; ".join(f"{v.guild} / {v.channel}" + (f", playing {v.now_playing}" if v.now_playing else "") for v in calls[:8])


def _state() -> tuple[str, str, str, str]:
    """(headline, why, icon, look) for the whole bot."""
    from bananabot.models.model_targets import targets
    from bananabot.platform import registry as platforms

    if registry.is_locked():
        return "Locked down", "Every new request is refused until you lift the lockdown.", "lock", "bad"
    if not any(platforms.is_connected(a) for a in platforms.adapters()):
        return "Not reachable", "No chat platform is connected, so nobody can talk to the bot.", "cloud", "bad"
    if not targets["chat"].set_up:
        return "Cannot answer", "No chat provider or model is chosen.", "psychology", "bad"
    return "Ready", "Connected and able to answer.", "check_circle", "good"


def _state_card(session: Session, host: AdminProcess) -> str:
    """The answer to "is it working?", and the controls for when it is not."""
    headline, why, icon, look = _state()
    started, latency = host.start_time, host.latency()
    facts = []
    if isinstance(started, (int, float)):
        facts.append(f"Up {_uptime(time.time() - started)}")
    if isinstance(latency, (int, float)) and math.isfinite(latency):
        facts.append(f"{latency * 1000:.0f} ms latency")
    activity = f"<span data-activity>{e(_activity())}</span>" + "".join(f" · {e(fact)}" for fact in facts)
    calls = _voice_calls(host)
    locked = registry.is_locked()
    # Lockdown cancels work in flight, so turning it on asks first (with JS).
    lockdown = _row(
        "Lockdown", "Refuses every new request and cancels the ones in flight.",
        _toggle_form(session, "/lockdown", {}, locked, "sw-lockdown", confirm="" if locked else "confirm-lockdown"),
        icon="lock", label_for="sw-lockdown",
    )
    abort = _post_form(session, "/abort", _button("Abort all in-flight", "outlined", cls="danger", icon="dangerous"), confirm="confirm-abort")
    leave = _post_form(session, "/leave_voice", _button("Leave all voice channels", "outlined", icon="volume_off"), confirm="confirm-leave") if calls else ""
    restart = _restart_form(session) if host.can_restart() else ""
    dialogs = _confirm_dialog(
        "confirm-abort", "Abort everything in flight?",
        "Every running generation is cancelled now. Users are told it was cancelled by an admin.", "Abort all",
    )
    if calls:
        dialogs += _confirm_dialog(
            "confirm-leave", "Leave all voice channels?", "The bot hangs up at once, whoever is talking to it.", "Leave",
        )
    if not locked:
        dialogs += _confirm_dialog(
            "confirm-lockdown", "Engage lockdown?",
            "Every new request will be refused and the ones in flight will be cancelled until you lift it.",
            "Engage lockdown",
        )
    return _card("", (
        f'<div class="state {look}"><span class=avatar>{_icon(icon)}</span>'
        f'<div><h2>{e(headline)}</h2><p>{e(why)}</p><p class=support>{activity}</p>'
        f'<p class=support>{e(_version())}</p></div></div>'
        + (_row("Voice calls", e(calls), icon="call") if calls else "") + lockdown
        + f"<div class=actions>{abort}{leave}{restart}</div>"
    )) + dialogs


def _connections_card(host: AdminProcess) -> str:
    from bananabot.models.model_targets import targets

    rows = [
        _row(p.label, e(p.status), _chip("connected", "tonal") if p.connected else _chip("offline", "error"), icon="forum")
        for p in host.platforms()
    ]
    chat = targets.info("chat")
    rows.append(_row(
        "Chat model", f"{e(chat.model or 'None chosen')}<br>{e(chat.provider.name)}",
        _link_button("Change", "/models?open=chat"), icon="psychology",
    ))
    return _card("Connections", "".join(rows))


async def _worker_states() -> dict[str, bool | None]:
    """Whether each worker answers: checked in parallel, with 2 s in total.
    None means it did not answer in time."""
    from bananabot.workers import services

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


def _knowledge_base() -> str:
    try:
        from bananabot.knowledge.rag import embedding_status

        info = embedding_status()
    except Exception:
        return "unavailable"
    if not info.get("exists"):
        return "empty or not initialised"
    stale = f", {info['stale']} stale" if info.get("stale", 0) > 0 else ""
    return f"{info.get('total', 0)} chunks in {info.get('collections', 0)} collections{stale}"


async def _services_card() -> str:
    from bananabot.workers import services
    from bananabot.settings.config import config

    states = await _worker_states()
    rows = []
    for key, svc in services.SERVICES.items():
        state = states[key]
        chip = _chip("reachable", "tonal") if state else _chip("no answer" if state is None else "unreachable", "error")
        rows.append(_row(svc.label, f"<code>{e(_safe_url(services.get_service_url(key)))}</code>", chip, icon="hub"))
    sandbox = _safe_url(config.sandbox_host) if config.sandbox_host else "not configured"
    rows.append(_row("Sandbox", f"<code>{e(sandbox)}</code>", icon="memory"))
    rows.append(_row("Knowledge base", e(_knowledge_base()), icon="database"))
    return _card("Services", "".join(rows))


async def overview(request: web.Request) -> web.Response:
    session: Session = request[REQ_SESSION]
    host = request.app[APP_HOST]
    return _page(session, "Overview", (
        _live(_live_key()) + _approvals_card(session) + _state_card(session, host) + _next_steps_card()
        + f"<div class=columns>{_connections_card(host)}{await _services_card()}</div>"
    ), current="/")


async def switch_post(request: web.Request) -> web.Response:
    data = await request.post()
    key, value = _field(data, "key"), _field(data, "value")
    back = _return_to(data, "/")
    sw = registry.find_switch(key)
    if sw is None:
        _flash(request, "error", "Unknown switch.")
        raise _redirect(back)
    try:
        sw.setter(value == "on")
    except ValueError as exc:
        _flash(request, "error", f"{_plain(sw.label)}: {exc}")
    else:
        _flash(request, "ok", f"{_plain(sw.label)} turned {'on' if value == 'on' else 'off'}.")
    raise _redirect(back)


async def lockdown_post(request: web.Request) -> web.Response:
    data = await request.post()
    try:
        if _field(data, "value") == "on":
            cancelled = await registry.engage_lockdown(0, "the web admin page")
            log.info(f"Web admin engaged lockdown, cancelling {cancelled} operation(s).")
            _flash(request, "ok", f"Lockdown engaged; {cancelled} operation(s) cancelled.")
        else:
            registry.lift_lockdown()
            log.info("Web admin lifted lockdown.")
            _flash(request, "ok", "Lockdown lifted.")
    except ValueError as exc:
        _flash(request, "error", f"Lockdown: {exc}")
    raise _redirect("/")


async def abort_post(request: web.Request) -> web.Response:
    cancelled = await registry.cancel_all("web-admin", "the web admin page")
    log.info(f"Web admin cancelled {cancelled} in-flight operation(s).")
    _flash(request, "ok", f"Cancelled {cancelled} operation(s).")
    raise _redirect("/")


async def leave_voice_post(request: web.Request) -> web.Response:
    try:
        left = await request.app[APP_HOST].leave_all_voice()
    except Exception as exc:
        _flash(request, "error", f"Could not leave voice: {exc}")
    else:
        log.info(f"Web admin left {left} voice channel(s).")
        _flash(request, "ok", f"Left {left} voice channel(s).")
    raise _redirect("/")


async def restart_post(request: web.Request) -> web.Response:
    """Stops the process, and answers with a page that waits for the next one.
    Not a redirect: nothing may be left to answer it."""
    host = request.app[APP_HOST]
    if not host.can_restart():
        _flash(request, "error", "Nothing would start the bot again here. Restart it where you run it.")
        raise _redirect("/")
    log.info("Web admin asked for a restart.")
    host.restart()
    return _page(request[REQ_SESSION], "Restarting", _card("", (
        '<p data-restarting role=status>The bot is restarting. This takes a few seconds; then you sign in again.</p>'
        f'<div class=actions>{_link_button("Open the dashboard", "/", "tonal")}</div>'
    )))


ROUTES = [
    web.get("/", overview),
    web.get("/live", live),
    web.post("/approvals", approval_post),
    web.post("/switch", switch_post),
    web.post("/lockdown", lockdown_post),
    web.post("/abort", abort_post),
    web.post("/leave_voice", leave_voice_post),
    web.post("/restart", restart_post),
]
