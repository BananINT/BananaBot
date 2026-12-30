"""account.py — the Account page: the admin's name and password, and the chats
that are theirs (bananabot/access/account.py)."""
from __future__ import annotations

import asyncio

from aiohttp import web

from bananabot.access import account
from bananabot.admin.web.auth import (
    _NAME_ATTRS, APP_THROTTLE, REQ_SESSION, LoginThrottle, Session, _client_id, _draft, _flash, _refuse, _start_session,
)
from bananabot.admin.web.layout import (
    _button, _card, _confirm_dialog, _field, _live, _page, _password_input, _post_form, _redirect, _row, _text_input, e,
)
from bananabot.admin.web.overview import _live_key
from bananabot.platform import catalog
from bananabot.interfaces.messages import split_id


def _chats_card(session: Session) -> str:
    rows = []
    for user_id, name in sorted(account.chats().items()):
        platform, native = split_id(user_id)
        spec = catalog.spec_for(platform)
        rows.append(_row(
            name or native, e(spec.label if spec else platform) + (f" · {e(native)}" if name else ""),
            _post_form(
                session, "/account/unlink",
                f'<input type=hidden name=id value="{e(user_id)}">' + _button("Unlink", "text"), confirm="confirm-unlink",
            ),
            icon="chat", avatar=True,
        ))
    if not rows:
        rows.append(_row("No chat linked", "Admin commands and approvals work only in the dashboard.", icon="chat"))
    code = account.link_code()
    if code:
        rows.append(_row(
            f"!link {code}", "Send this to the bot in a private message, from the chat you want to link. "
            f"It works once, within {account.LINK_CODE_SECONDS // 60} minutes. Don't share it: whoever sends it becomes the admin. "
            "On a platform where you choose who gets an answer, list yourself there first.",
            icon="add",
        ))
    link = _post_form(session, "/account/link", _button("New code" if code else "Link a chat", "tonal" if code else "filled"))
    return _card("Your chats", (
        "<p class=support>In these chats the bot knows you are the admin: you can use admin commands and answer "
        "approvals there, on any platform.</p>" + "".join(rows) + f"<div class=actions>{link}</div>"
    ), icon="forum")


async def account_page(request: web.Request) -> web.Response:
    session: Session = request[REQ_SESSION]
    draft = _draft(request)
    form = _post_form(
        session, "/account",
        _text_input("name", "Name", account.name(), extra=_NAME_ATTRS, draft=draft)
        + _password_input("new_password", "New password", "new-password", required=False, draft=draft,
                          hint=f"At least {account.PASSWORD_MIN_LENGTH} characters. Leave blank to keep the one you have.")
        + _password_input("password", "Current password", "current-password", draft=draft)
        + f'<div class=actions>{_button("Save", "tonal")}</div>',
    )
    return _page(session, "Account", "".join((
        _live(_live_key()), _chats_card(session), _card("Sign-in", form, icon="lock"),
        _confirm_dialog("confirm-unlink", "Unlink this chat?", "The bot stops treating it as yours.", "Unlink"),
    )), current="/account")


async def account_post(request: web.Request) -> web.Response:
    throttle: LoginThrottle = request.app[APP_THROTTLE]
    client = _client_id(request)
    data = await request.post()
    if throttle.retry_after(client):
        _flash(request, "error", "Too many failed attempts. Try again later.")
        raise _redirect("/account")
    if not await asyncio.to_thread(account.verify, account.name(), _field(data, "password")):
        throttle.record_failure(client)
        raise _refuse(request, "/account", data, {"password": "The current password is wrong."})
    try:
        await asyncio.to_thread(account.update, _field(data, "name"), _field(data, "new_password"))
    except ValueError as exc:
        raise _refuse(request, "/account", data, {getattr(exc, "field", ""): str(exc)})
    # A new password ended every session, this one included: start it again.
    raise _start_session(request, "/account", "Password changed." if _field(data, "new_password") else "Name saved.")


async def link_post(request: web.Request) -> web.Response:
    account.new_link_code()
    raise _redirect("/account")


async def unlink_post(request: web.Request) -> web.Response:
    try:
        account.unlink(_field(await request.post(), "id"))
        _flash(request, "ok", "Chat unlinked.")
    except ValueError as exc:
        _flash(request, "error", str(exc))
    raise _redirect("/account")


ROUTES = [
    web.get("/account", account_page),
    web.post("/account", account_post),
    web.post("/account/link", link_post),
    web.post("/account/unlink", unlink_post),
]
