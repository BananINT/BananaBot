"""Creating the admin account in the dashboard, and what needs the admin there."""
from __future__ import annotations

import asyncio
import re

import pytest
from aiohttp.test_utils import TestClient, TestServer

from bananabot.pipeline import core
from bananabot.access import account
from bananabot.admin import web, web_settings
from bananabot.interfaces.authorization import AuthorizableAction
from bananabot.access.authorization import authorization_manager
from bananabot.commands import builtin  # noqa: F401
from bananabot.interfaces.messages import Conversation, Message, MessageRef, User

PASSWORD = "a long enough password"


@pytest.fixture(autouse=True)
def isolated(tmp_path, monkeypatch):
    monkeypatch.setenv("CONFIG_PATH", str(tmp_path / "config.json"))
    web_settings.reset_cache()
    account.reset_cache()
    yield
    account.reset_cache()


@pytest.fixture
async def client():
    async with TestClient(TestServer(web.create_app())) as c:
        yield c


async def _post(c, path, **fields):
    origin = f"http://{c.server.host}:{c.server.port}"
    return await c.post(path, data=fields, headers={"Origin": origin}, allow_redirects=False)


async def _signed_in(c) -> str:
    resp = await _post(c, "/setup", code=account.setup_code(), name="Dana", password=PASSWORD)
    assert resp.status == 303 and resp.headers["Location"] == "/"
    return re.search(r'name=csrf value="([^"]+)"', await (await c.get("/")).text()).group(1)


async def test_a_new_bot_asks_for_the_account_first(client):
    for path in ("/", "/settings", "/login"):
        resp = await client.get(path, allow_redirects=False)
        assert resp.headers["Location"] == "/setup"
    page = await (await client.get("/setup")).text()
    assert account.setup_code() not in page
    assert "autocomplete=new-password" in page and "autocomplete=username" in page


async def test_setup_needs_the_code_and_a_real_password_and_happens_once(client):
    code = account.setup_code()
    assert (await _post(client, "/setup", code="guess", name="Mallory", password=PASSWORD)).status == 401
    resp = await _post(client, "/setup", code=code, name="Dana", password="short")
    assert resp.status == 400 and "at least 12" in await resp.text()
    assert not account.exists()
    await _signed_in(client)
    resp = await _post(client, "/setup", code=code, name="Mallory", password=PASSWORD)
    assert resp.headers["Location"] == "/login" and account.name() == "Dana"
    assert not account.check_setup_code(code)


async def test_setup_code_guesses_are_throttled(client):
    for _ in range(5):
        await _post(client, "/setup", code="guess", name="x", password=PASSWORD)
    assert (await _post(client, "/setup", code=account.setup_code(), name="x", password=PASSWORD)).status == 429


async def test_sign_in_needs_both_name_and_password(client):
    account.create("Dana", PASSWORD)
    assert (await _post(client, "/login", name="Dan", password=PASSWORD)).status == 401
    assert (await _post(client, "/login", name="Dana", password=PASSWORD + " ")).status == 401
    assert (await _post(client, "/login", name=" dana ", password=PASSWORD)).status == 303


async def test_changing_the_password_needs_the_current_one_and_keeps_this_browser(client):
    csrf = await _signed_in(client)
    await _post(client, "/account", csrf=csrf, name="Dana", new_password="x" * 14, password="wrong")
    assert account.verify("Dana", PASSWORD)
    await _post(client, "/account", csrf=csrf, name="Dee", new_password="x" * 14, password=PASSWORD)
    assert account.verify("Dee", "x" * 14)
    assert (await client.get("/account", allow_redirects=False)).status == 200


class Chat:
    name = "matrix"

    def __init__(self) -> None:
        self.self_user = User("matrix:bot", "bot", True)
        self.sent: list[str] = []

    def is_addressed(self, message) -> bool:
        return False

    async def send(self, conversation, content, reply_to=None) -> MessageRef:
        self.sent.append(content.text)
        return MessageRef(f"matrix:s{len(self.sent)}", conversation.id)


def _says(text: str, kind: str = "dm") -> Message:
    from datetime import datetime, timezone

    return Message("matrix:m", Conversation("matrix:c", kind), User("matrix:dana", "Dana"), text, datetime.now(timezone.utc))


async def test_a_chat_is_linked_with_the_code_from_the_page(client):
    csrf = await _signed_in(client)
    before = await (await client.get("/live")).text()
    await _post(client, "/account/link", csrf=csrf)
    code = account.link_code()
    assert f"!link {code}" in await (await client.get("/account")).text()

    chat = Chat()
    await core.handle_message(chat, _says(f"!link {code}", kind="group"))
    assert "private message" in chat.sent[-1] and not account.chats()
    await core.handle_message(chat, _says("!link nope"))
    assert not account.chats()
    await core.handle_message(chat, _says(f"!link {code}"))
    assert account.chats() == {"matrix:dana": "Dana"}

    assert await (await client.get("/live")).text() != before  # the open page reloads
    assert "Dana" in await (await client.get("/account")).text()
    await _post(client, "/account/unlink", csrf=csrf, id="matrix:dana")
    assert not account.chats()


async def test_an_approval_is_shown_and_answered_on_the_overview(client):
    csrf = await _signed_in(client)
    action = AuthorizableAction(
        "sandbox_network", "evil<b>.example", "Let the sandbox contact an uncommon host", "matrix:bob", "Bob",
        "matrix:c", conversation_id="matrix:c",
    )
    task = asyncio.create_task(authorization_manager.authorize_action(action, adapter=Chat(), timeout=5))
    while not authorization_manager.pending():
        await asyncio.sleep(0)
    page = await (await client.get("/")).text()
    assert "Waiting for your approval" in page and "evil&lt;b&gt;.example" in page and "Bob" in page
    key = authorization_manager.pending()[0].message_id
    assert (await _post(client, "/approvals", id=key, answer="yes")).status == 403  # no CSRF token
    await _post(client, "/approvals", csrf=csrf, id=key, answer="yes")
    assert await task is True
    authorization_manager.clear_request_authorizations()
    await _post(client, "/approvals", csrf=csrf, id=key, answer="no")
    assert "no longer waiting" in await (await client.get("/")).text()


def test_polling_does_not_keep_a_session_alive():
    now = [0.0]
    store = web.SessionStore(clock=lambda: now[0])
    sid, _ = store.create()
    now[0] = web.SESSION_IDLE_SECONDS - 1
    assert store.get(sid, touch=False)
    now[0] += 2
    assert store.get(sid) is None


async def test_what_is_left_to_set_up_is_listed(client):
    await _signed_in(client)
    page = await (await client.get("/")).text()
    assert "Connect a platform" in page and "Link your chats" in page
