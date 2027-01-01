"""Signing in to an MCP server with OAuth.

The server's page sends the browser back to `callback`, which has no session
(see MCP_CALLBACK_PATH) and only passes the answer on to `finish_get`; the
sign-in is completed by a POST from there, like every other change.
"""
from __future__ import annotations

from typing import TYPE_CHECKING
from urllib.parse import quote, urlsplit

from aiohttp import web

from bananabot.admin.web.auth import MCP_CALLBACK_PATH, REQ_SESSION, _flash
from bananabot.admin.web.layout import (
    _button, _card, _document, _field, _html, _link_button, _page, _post_form, _redirect, _text_input, e,
)
from bananabot.admin.web.tools import _flash_connected

if TYPE_CHECKING:
    from bananabot.admin.web.auth import Session
    from bananabot.interfaces.tools import McpServerConfig

_LOOPBACK = frozenset({"localhost", "127.0.0.1", "::1"})


def _callback_address(request: web.Request) -> tuple[str, bool]:
    """Where the server's page sends the browser back, and whether that reaches
    this page. Sign-in servers only accept https or the browser's own machine, so
    over plain HTTP on a network it is an address that opens nothing, and the
    admin pastes it back."""
    # What the browser says it has open: behind a TLS proxy, our own side is http.
    shown = urlsplit(request.headers.get("Origin") or request.headers.get("Referer") or str(request.url))
    if shown.scheme == "https" or shown.hostname in _LOOPBACK:
        return f"{shown.scheme}://{shown.netloc}{MCP_CALLBACK_PATH}", True
    return f"http://localhost:{shown.port or 80}{MCP_CALLBACK_PATH}", False


def _server(request: web.Request, name: str) -> McpServerConfig:
    from bananabot.mcp_servers import mcp_config

    cfg = mcp_config.server_config(name)
    if cfg is None or not cfg.url:
        _flash(request, "error", "Only an MCP server reached by a URL can be signed in to.")
        raise _redirect("/tools")
    return cfg


def _page_path(name: str) -> str:
    return f"/tools/mcp/sign-in?name={quote(name, safe='')}"


async def sign_in_get(request: web.Request) -> web.Response:
    from bananabot.mcp_servers import mcp_oauth

    session: Session = request[REQ_SESSION]
    name = request.query.get("name", "")
    cfg = _server(request, name)
    callback, returns_here = _callback_address(request)
    content = ""
    if address := mcp_oauth.page_address(name):
        back = (
            "It brings you back here afterwards." if returns_here else
            "Afterwards your browser opens an address starting with http://localhost that does not load: copy it from "
            "the address bar and paste it below."
        )
        paste = _post_form(session, "/tools/mcp/sign-in/finish", (
            _text_input("answer", "Address you were sent back to", hint=(
                "Only if your browser did not come back here by itself." if returns_here else ""
            ), extra=(
                "required maxlength=8000 autocomplete=off autocapitalize=none spellcheck=false"
            ))
            + f'<div class=actions>{_button("Finish", "tonal")}</div>'
        ))
        content += _card("Continue on the server's page", (
            f'<p class=support>{e(back)}</p><div class=actions>'
            + _link_button(f"Continue to {urlsplit(address).hostname}", address, "filled") + f"</div>{paste}"
        ))
    own_id = mcp_oauth.own_client_id(name, cfg.url)
    content += _card("Start again" if address else "", _post_form(session, "/tools/mcp/sign-in", (
        f'<input type=hidden name=name value="{e(name)}">'
        "<p class=support>For a server that asks for a sign-in (OAuth). The bot then acts there as the account you "
        "choose, for everyone who may use this server's tools, and renews the sign-in by itself.</p>"
        + _text_input(
            "client_id", "Client ID (optional)", own_id,
            hint=f"Only if the server can't register the bot itself. Register an app there with the address {callback}",
            extra="maxlength=500 autocomplete=off autocapitalize=none spellcheck=false",
        )
        + _text_input(
            "client_secret", "Client secret (optional)", type="password",
            hint="Blank keeps the saved one." if own_id else "", extra="maxlength=500 autocomplete=off",
        )
        + f'<div class=actions>{_button("Start the sign-in", "tonal" if address else "filled")}'
        '<a class="btn text" href="/tools">Cancel</a></div>'
    )))
    if mcp_oauth.is_signed_in(name, cfg.url):
        content += _card("Signed in", _post_form(
            session, "/tools/mcp/sign-in/forget",
            f'<input type=hidden name=name value="{e(name)}"><p class=support>The bot has a sign-in for this server.</p>'
            f'<div class=actions>{_button("Forget it", "outlined", cls="danger")}</div>',
        ))
    return _page(session, f"Sign in to {name}", content, current="/tools")


async def sign_in_post(request: web.Request) -> web.Response:
    from bananabot.mcp_servers import mcp_oauth

    data = await request.post()
    name = _field(data, "name")
    cfg = _server(request, name)
    try:
        await mcp_oauth.start(
            name, cfg.url, cfg.headers, _callback_address(request)[0],
            _field(data, "client_id").strip(), _field(data, "client_secret").strip(),
        )
    except mcp_oauth.SignInError as exc:
        _flash(request, "error", f"Could not start signing in to {name}: {str(exc)[:500]}")
    raise _redirect(_page_path(name))


async def callback(request: web.Request) -> web.Response:
    # Moving on from a page of our own is what brings the session cookie back.
    target = e(f"/tools/mcp/sign-in/finish?{request.query_string}")
    return _html(_document("Signing in", (
        f'<meta http-equiv=refresh content="0;url={target}">'
        f'<div class=login><main id=main><section class=card><p><a href="{target}">Continue</a></p></section></main></div>'
    )))


async def finish_get(request: web.Request) -> web.Response:
    session: Session = request[REQ_SESSION]
    return _page(session, "Finish signing in", _card("", _post_form(session, "/tools/mcp/sign-in/finish", (
        f'<input type=hidden name=answer value="{e(request.query_string)}">'
        "<p class=support>The server sent you back. Finish to let the bot use this sign-in.</p>"
        f'<div class=actions>{_button("Finish", "filled")}<a class="btn text" href="/tools">Cancel</a></div>'
    ))), current="/tools")


async def finish_post(request: web.Request) -> web.Response:
    from bananabot.mcp_servers import mcp_config, mcp_oauth

    data = await request.post()
    try:
        name = await mcp_oauth.finish(_field(data, "answer").strip())
    except mcp_oauth.SignInError as exc:
        _flash(request, "error", f"Could not sign in: {str(exc)[:500]}")
        raise _redirect("/tools")
    cfg = _server(request, name)
    _flash_connected(request, name, "Signed in to", await mcp_config.reconnect_mcp_server(name, cfg))
    raise _redirect("/tools")


async def forget_post(request: web.Request) -> web.Response:
    from bananabot.mcp_servers import mcp_config, mcp_oauth

    name = _field(await request.post(), "name")
    cfg = _server(request, name)
    mcp_oauth.forget(name)
    await mcp_config.reconnect_mcp_server(name, cfg)  # the open connection still has it
    _flash(request, "ok", f"Forgot the sign-in to {name}.")
    raise _redirect("/tools")


ROUTES = [
    web.get("/tools/mcp/sign-in", sign_in_get),
    web.post("/tools/mcp/sign-in", sign_in_post),
    web.get(MCP_CALLBACK_PATH, callback),
    web.get("/tools/mcp/sign-in/finish", finish_get),
    web.post("/tools/mcp/sign-in/finish", finish_post),
    web.post("/tools/mcp/sign-in/forget", forget_post),
]
