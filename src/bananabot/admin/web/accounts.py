"""accounts.py — connecting a platform the bot runs on as a chosen account.

One page per platform that has an `AccountSetup` (platform/accounts.py), linked
from its row on the Social page: prepare the account on the platform's side,
connect it with its token, choose which account to use, say who is answered,
turn it on. Everything platform-specific comes from the setup's own text.
"""
from __future__ import annotations

from datetime import datetime, timezone

from aiohttp import web

from bananabot.admin.web.auth import REQ_SESSION, Session, _flash
from bananabot.admin.web.layout import (
    _button, _card, _chip, _confirm_dialog, _field, _link_button, _page, _post_form, _redirect, _row, e,
)
from bananabot.platform import accounts, catalog
from bananabot.interfaces.platform_spec import Account, PlatformSpec


def account_path(platform: str) -> str:
    return f"/social/accounts/{platform}"


def _spec(request: web.Request) -> PlatformSpec:
    spec = catalog.spec_for(request.match_info["platform"])
    if spec is None or spec.accounts is None:
        raise web.HTTPNotFound()
    return spec


def _day(timestamp: float) -> str:
    return datetime.fromtimestamp(timestamp, timezone.utc).strftime("%d %b %Y") if timestamp else "unknown"


def _prepare_card(spec: PlatformSpec, connected: bool) -> str:
    rows = []
    for number, step in enumerate(spec.accounts.steps, 1):
        link = (
            f'<a class="btn tonal" href="{e(step.link)}" target=_blank rel="noopener noreferrer">{e(step.link_label or "Open")}</a>'
            if step.link else ""
        )
        rows.append(_row(f"{number}. {step.title}", e(step.text), link))
    notes = "".join(f"<li>{e(note)}</li>" for note in spec.accounts.notes)
    limits = f"<p class=support>Limits set by {e(spec.label)}:</p><ul class=support>{notes}</ul>" if notes else ""
    body = "".join(rows) + limits
    if connected:  # done once already: out of the way, still there for the next account
        body = f"<details class=typed><summary>Show the steps</summary>{body}</details>"
    return _card(f"Prepare your {spec.label} account", body, icon="construction")


def _connect_card(session: Session, spec: PlatformSpec, connected: bool) -> str:
    form = _post_form(
        session, f"{account_path(spec.name)}/connect",
        f'<input type=password id=account-secret name=secret required autocomplete=new-password autocapitalize=none '
        f'spellcheck=false maxlength={accounts.MAX_SECRET_CHARS} placeholder="Paste it here">'
        + _button("Connect", "filled"),
    )
    support = (
        f"It is checked with {e(spec.label)} right away, which tells whose account it is. "
        "It is stored in config.json, sent over this page's own connection (plain HTTP unless you put it behind "
        "HTTPS), and never shown again."
    )
    title = "Connect another account" if connected else "Connect the account"
    return _card(title, _row(spec.accounts.secret_label, support, form, icon="lock", label_for="account-secret"), icon="add")


def _choose_card(session: Session, spec: PlatformSpec, connected: list[Account]) -> str:
    if not connected:
        return _card("Choose the account", "<p class=support>Connected accounts appear here.</p>", icon="group")
    rows = []
    for account in connected:
        hidden = f'<input type=hidden name=account value="{e(account.id)}">'
        use = "" if account.active else _post_form(
            session, f"{account_path(spec.name)}/select", hidden + _button("Use this account", "filled"),
        )
        remove = _post_form(
            session, f"{account_path(spec.name)}/remove", hidden + _button("Remove", "text"), confirm="confirm-remove-account",
        )
        tags = f'<span class=tags>{_chip("In use", "tonal", icon="check_circle")}</span>' if account.active else ""
        rows.append(_row(
            f"@{account.name}", f"Token last renewed {e(_day(account.renewed_at))}", use + remove,
            icon="smart_toy", avatar=True, tags=tags,
        ))
    hint = "" if any(a.active for a in connected) else "<p class=support>Choose the account the bot answers as.</p>"
    return _card("Choose the account", hint + "".join(rows), icon="group")


def _people_card(session: Session, spec: PlatformSpec, people: list[str]) -> str:
    form = _post_form(
        session, f"{account_path(spec.name)}/people",
        '<div class=field><label for=account-people>Usernames, separated by spaces or new lines</label>'
        '<textarea id=account-people name=people class=short autocapitalize=none spellcheck=false '
        f'aria-describedby=account-people-hint>{e(chr(10).join(people))}</textarea>'
        "<p class=hint id=account-people-hint>Anyone can message the account, but only these people get an answer. "
        "They can use the bot's tools and saved memories, so list people you trust. "
        "Applies at once.</p></div>"
        + _button("Save", "tonal", about="Who gets an answer"),
    )
    state = "" if people else "<p class=support>Nobody is listed, so the bot answers nobody.</p>"
    return _card("Who gets an answer", state + form, icon="lock")


def _enable_card(session: Session, spec: PlatformSpec, ready: bool) -> str:
    on = spec.name in catalog.enabled_platforms()
    state = catalog.platform_state(spec.name)
    support = "It is on. Restart the bot to apply a change of account." if on else "Starts at the next restart of the bot."
    if state is not None:
        support += f"<br>{e(state.reason)}"
    if on:
        control = _link_button("See its status", "/social", "tonal")
    elif ready:
        control = _post_form(
            session, "/social/platforms/enabled",
            f'<input type=hidden name=platform value="{e(spec.name)}"><input type=hidden name=value value=on>'
            + _button("Turn on", "filled"),
        )
    else:
        control, support = "", "Connect and choose an account first."
    return _card(f"Turn on {spec.label}", _row("Status", support, control, tags=f'<span class=tags>{_chip("On", "tonal") if on else _chip("Off")}</span>'), icon="toggle_on")


async def account_page(request: web.Request) -> web.Response:
    session: Session = request[REQ_SESSION]
    spec = _spec(request)
    connected = accounts.accounts(spec.name)
    current = next((a for a in connected if a.active), None)
    people = accounts.people(spec.name)
    parts = [
        _prepare_card(spec, bool(connected)),
        _connect_card(session, spec, bool(connected)),
        _choose_card(session, spec, connected),
        _people_card(session, spec, people),
        _enable_card(session, spec, current is not None),
        _confirm_dialog(
            "confirm-remove-account", "Remove this account?",
            "Its token is deleted. To use the account again you need to generate a new one.", "Remove",
        ),
        f'<div class=actions>{_link_button("Back to Social", "/social")}</div>',
    ]
    return _page(session, f"{spec.label} setup", "".join(parts), current="/social")


async def connect_post(request: web.Request) -> web.Response:
    spec = _spec(request)
    data = await request.post()
    try:
        secret = accounts.check_secret(_field(data, "secret"))
        info = await spec.accounts.verify(secret)
        in_use = accounts.connect(spec.name, info, secret)
        _flash(request, "ok", f"Connected @{info.name}." + (
            " It is the account in use." if in_use else " Choose “Use this account” to switch to it."
        ))
    except ValueError as exc:
        _flash(request, "error", str(exc))
    raise _redirect(account_path(spec.name))


async def select_post(request: web.Request) -> web.Response:
    spec = _spec(request)
    try:
        accounts.select(spec.name, _field(await request.post(), "account"))
        _flash(request, "ok", "Account chosen. Restart to apply.")
    except ValueError as exc:
        _flash(request, "error", str(exc))
    raise _redirect(account_path(spec.name))


async def remove_post(request: web.Request) -> web.Response:
    spec = _spec(request)
    try:
        accounts.remove(spec.name, _field(await request.post(), "account"))
        _flash(request, "ok", "Account removed. If it was in use, restart to apply.")
    except ValueError as exc:
        _flash(request, "error", str(exc))
    raise _redirect(account_path(spec.name))


async def people_post(request: web.Request) -> web.Response:
    spec = _spec(request)
    try:
        names = accounts.set_people(spec.name, _field(await request.post(), "people"))
        _flash(request, "ok", "Saved." if names else "Saved. The bot answers nobody here.")
    except ValueError as exc:
        _flash(request, "error", str(exc))
    raise _redirect(account_path(spec.name))


ROUTES = [
    web.get("/social/accounts/{platform}", account_page),
    web.post("/social/accounts/{platform}/connect", connect_post),
    web.post("/social/accounts/{platform}/select", select_post),
    web.post("/social/accounts/{platform}/remove", remove_post),
    web.post("/social/accounts/{platform}/people", people_post),
]
