"""Instagram: the API client against a stand-in server, the adapter's polling,
the account store and the onboarding page."""
from __future__ import annotations

import asyncio
import re
import time
from datetime import datetime, timedelta, timezone
from email.utils import format_datetime

import pytest
from aiohttp import web as aioweb
from aiohttp.test_utils import TestClient, TestServer

from bananabot import bootstrap
from bananabot.settings import persisted_state
from bananabot.access import account as admin_account
from bananabot.admin import web, web_settings
from bananabot.platform import accounts, catalog, record, registry
from bananabot.interfaces.platform_spec import AccountInfo
from bananabot.interfaces.adapter import AdapterNeedsSetup, AdapterStartError, Content, OutgoingFile
from bananabot.platform.instagram import adapter as adapter_module
from bananabot.platform.instagram import api as api_module
from bananabot.platform.instagram.adapter import InstagramAdapter, SendError
from bananabot.platform.instagram.api import ApiError, InstagramApi, parse_time
from bananabot.platform.instagram.convert import conversation_for, split_text

LOGIN = "test-token-0123456789-abcdefghijklmnopqrstuvwxyz"
TOKEN = "IGAAsecrettoken123"
IG_ID, ALICE = "17841400000000001", "5550001"


@pytest.fixture(autouse=True)
def isolated(tmp_path, monkeypatch):
    monkeypatch.setenv("CONFIG_PATH", str(tmp_path / "config.json"))
    web_settings.reset_cache()
    admin_account.reset_cache()
    admin_account.create("admin", LOGIN)
    monkeypatch.setattr(api_module, "READ_SPACING_SECONDS", 0)
    monkeypatch.setattr(adapter_module, "POLL_SECONDS", 0.01)


class Meta:
    """A stand-in for graph.instagram.com."""

    def __init__(self) -> None:
        self.now = datetime(2026, 12, 21, 12, 0, 0, tzinfo=timezone.utc)
        self.token = TOKEN
        self.threads: dict[str, list[dict]] = {}
        self.sent: list[dict] = []
        self.actions: list[dict] = []
        self.error: dict | None = None
        self.send_error: dict | None = None
        self.no_attachments_field = False
        self.reads = 0
        self.calls = 0

    def say(self, sender: str, text: str, *, thread: str = "t1", person: str = ALICE, name: str = "alice", age: int = 0, **extra) -> None:
        rows = self.threads.setdefault(thread, [])
        me, them = {"id": IG_ID, "username": "banana"}, {"id": person, "username": name}
        rows.insert(0, {
            "id": f"{thread}-m{len(rows) + 1}", "message": text,
            "created_time": (self.now - timedelta(seconds=age)).strftime("%Y-%m-%dT%H:%M:%S+0000"),
            "from": me if sender == "me" else them, "to": {"data": [them if sender == "me" else me]}, **extra,
        })

    def app(self) -> aioweb.Application:
        def reply(data, status=200):
            return aioweb.json_response(data, status=status, headers={"Date": format_datetime(self.now, usegmt=True)})

        def refuse(request):
            self.calls += 1
            given = request.query.get("access_token") or request.headers.get("Authorization", "").removeprefix("Bearer ")
            if given != self.token:
                return reply({"error": {"message": f"Bad token {given}", "code": 190}}, 400)
            return reply({"error": self.error}, 400) if self.error else None

        async def me(request):
            return refuse(request) or reply({"data": [{"user_id": IG_ID, "username": "banana"}]})

        async def conversations(request):
            assert request.query["platform"] == "instagram"
            return refuse(request) or reply({"data": [
                {"id": t, "updated_time": rows[0]["created_time"]} for t, rows in self.threads.items()
            ]})

        async def conversation(request):
            self.reads += 1
            if self.no_attachments_field and "attachments" in request.query["fields"]:
                return reply({"error": {"message": "nonexisting field", "code": 100}}, 400)
            return refuse(request) or reply({"messages": {"data": self.threads[request.match_info["id"]][:20]}})

        async def send(request):
            body = await request.json()
            if bad := refuse(request):
                return bad
            if "sender_action" in body:
                self.actions.append(body)
                return reply({"recipient_id": body["recipient"]["id"]})
            if self.send_error:
                return reply({"error": self.send_error}, 400)
            self.sent.append(body)
            return reply({"recipient_id": body["recipient"]["id"], "message_id": f"out{len(self.sent)}"})

        async def refresh(request):
            if bad := refuse(request):
                return bad
            self.token = "IGAArenewed"
            return reply({"access_token": self.token, "expires_in": 5183944})

        app = aioweb.Application()
        v = f"/{api_module.VERSION}"
        app.add_routes([
            aioweb.get(f"{v}/me", me), aioweb.get(f"{v}/me/conversations", conversations),
            aioweb.post(f"{v}/me/messages", send), aioweb.get("/refresh_access_token", refresh),
            aioweb.get(f"{v}/{{id}}", conversation),
        ])
        return app


@pytest.fixture
async def meta(monkeypatch):
    server = Meta()
    async with TestServer(server.app()) as running:
        base = str(running.make_url("")).rstrip("/")
        monkeypatch.setattr(InstagramApi.__init__, "__kwdefaults__", {"base": base})
        yield server


@pytest.fixture
def account():
    accounts.connect("instagram", AccountInfo(IG_ID, "banana"), TOKEN)
    accounts.set_people("instagram", "@Alice")


@pytest.fixture
def handled(monkeypatch):
    got = []

    async def handle(adapter, message):
        got.append(message)

    monkeypatch.setattr("bananabot.pipeline.core.handle_message", handle)
    return got


async def _until(condition, seconds=3.0):
    end = time.monotonic() + seconds
    while not condition():
        assert time.monotonic() < end, "timed out"
        await asyncio.sleep(0.01)


class running:
    """An adapter whose `start` runs for the length of the block."""

    async def __aenter__(self):
        self.adapter = InstagramAdapter()
        self.task = asyncio.ensure_future(self.adapter.start())
        await _until(lambda: self.adapter.connected or self.task.done())
        return self.adapter

    async def __aexit__(self, *_):
        await self.adapter.stop()
        await asyncio.wait_for(self.task, 5)


# ── receiving ─────────────────────────────────────────────────────────────────

async def test_new_messages_are_answered_and_old_ones_are_not(meta, account, handled):
    meta.say("alice", "from yesterday", age=86400)
    async with running() as adapter:
        assert adapter.self_user.name == "banana" and adapter.connected
        await asyncio.sleep(0.05)
        assert handled == []
        meta.now += timedelta(seconds=30)
        meta.say("alice", "hello bot")
        await _until(lambda: handled)
        await asyncio.sleep(0.05)
    assert [m.text for m in handled] == ["hello bot"]  # once, however often it is polled
    message = handled[0]
    assert message.conversation == conversation_for(ALICE, "alice")
    assert message.author.id == f"instagram:{ALICE}" and not message.author.is_bot
    assert adapter.is_addressed(message)
    # The older message is context now, in the bot's own record.
    assert [m.text for m in await record.recent(message.conversation.id, 10)] == ["from yesterday"]


async def test_a_second_message_in_the_same_second_is_not_missed(meta, account, handled):
    async with running():
        meta.now += timedelta(seconds=30)
        meta.say("alice", "one")
        await _until(lambda: len(handled) == 1)
        meta.say("alice", "two")  # same updated_time
        await _until(lambda: len(handled) == 2)
    assert [m.text for m in handled] == ["one", "two"]


async def test_a_quiet_conversation_is_not_read_again(meta, account, handled):
    async with running():
        meta.now += timedelta(seconds=30)
        meta.say("alice", "hi")
        await _until(lambda: handled)
        meta.now += timedelta(seconds=30)
        await asyncio.sleep(0.05)
        reads, calls = meta.reads, meta.calls
        await _until(lambda: meta.calls > calls + 3)
        assert meta.reads == reads


async def test_people_not_on_the_list_are_ignored_and_not_recorded(meta, account, handled):
    async with running():
        meta.now += timedelta(seconds=30)
        meta.say("bob", "let me in", thread="t2", person="777", name="bob")
        meta.say("alice", "hi")
        await _until(lambda: handled)
        await asyncio.sleep(0.05)
        assert [m.author.name for m in handled] == ["alice"]
        assert await record.recent("instagram:777", 10) == []
        accounts.set_people("instagram", "alice bob")  # applies without a restart
        meta.now += timedelta(seconds=30)
        meta.say("bob", "now?", thread="t2", person="777", name="bob")
        await _until(lambda: len(handled) == 2)


async def test_our_own_replies_are_not_read_back(meta, account, handled):
    async with running() as adapter:
        meta.now += timedelta(seconds=30)
        await adapter.send(conversation_for(ALICE, "alice"), Content("my answer"))
        meta.say("me", "my answer")
        meta.say("me", "typed by the owner on the phone")
        await _until(lambda: handled)
        await asyncio.sleep(0.05)
    assert [m.text for m in handled] == ["typed by the owner on the phone"]
    assert handled[0].author.id == adapter.self_user.id  # the core never answers itself


async def test_the_shared_gates_answer_through_the_sink(meta, account, monkeypatch):
    """The real `core.handle_message`, down to a reply being sent and recorded."""
    async def answer(adapter, message, sink):
        assert "Instagram" in sink.environment_note()
        with sink.bind_request() as ctx:
            assert ctx.platform == "instagram"
        await sink.send_first(Content(f"re: {message.text}"))

    monkeypatch.setattr("bananabot.pipeline.answer.answer_message", answer)
    async with running():
        meta.now += timedelta(seconds=30)
        meta.say("alice", "ping")
        await _until(lambda: meta.sent)
        await asyncio.sleep(0.05)
    assert meta.sent == [{"recipient": {"id": ALICE}, "message": {"text": "re: ping"}}]
    assert [m.text for m in await record.recent(f"instagram:{ALICE}", 10)].count("re: ping") == 1


async def test_attachments_are_read_and_the_field_is_optional(meta, account, handled):
    picture = {"data": [{"id": "a", "mime_type": "image/jpeg", "image_data": {"url": "https://cdn.example/x.jpg"}}]}
    async with running():
        meta.now += timedelta(seconds=30)
        meta.say("alice", "", attachments=picture)
        await _until(lambda: handled)
        assert handled[0].attachments[0].url == "https://cdn.example/x.jpg"
        meta.no_attachments_field = True
        meta.now += timedelta(seconds=30)
        meta.say("alice", "still works")
        await _until(lambda: len(handled) == 2)


async def test_an_empty_message_gets_no_answer(meta, account, handled):
    async with running() as adapter:
        meta.now += timedelta(seconds=30)
        meta.say("alice", "")
        await _until(lambda: handled)
        assert not adapter.is_addressed(handled[0])


# ── failures ──────────────────────────────────────────────────────────────────

async def test_no_account_needs_setup():
    with pytest.raises(AdapterNeedsSetup, match="Social page"):
        await InstagramAdapter().start()


async def test_a_rejected_token_ends_the_platform_without_leaking_it(meta, account):
    meta.token = "other"
    with pytest.raises(AdapterStartError, match="Connect the account again") as caught:
        await InstagramAdapter().start()
    assert TOKEN not in str(caught.value) and TOKEN not in str(caught.value.__cause__)


async def test_an_outage_is_retried_and_loses_nothing(meta, account, handled):
    async with running() as adapter:
        meta.error = {"message": "Service temporarily unavailable", "code": 2}
        await _until(lambda: not adapter.connected)
        meta.now += timedelta(seconds=30)
        meta.say("alice", "during the outage")
        meta.error = None
        await _until(lambda: handled)
    assert handled[0].text == "during the outage"


async def test_network_errors_do_not_carry_the_token():
    api = InstagramApi(TOKEN, base="http://127.0.0.1:1")
    with pytest.raises(ApiError) as caught:
        await api.me()
    await api.close()
    assert TOKEN not in repr(caught.value) and caught.value.__cause__ is None


async def test_the_token_is_renewed_and_stored(meta, account):
    persisted = persisted_state.load_dict("platform_accounts")
    persisted["instagram"]["accounts"][IG_ID]["renewed_at"] = time.time() - 8 * 86400
    persisted_state.save_dict("platform_accounts", persisted)
    async with running() as adapter:
        await _until(lambda: accounts.active_secret("instagram") == "IGAArenewed")
        await asyncio.sleep(0.05)
        assert adapter.connected
    assert accounts.active("instagram").renewed_at > time.time() - 60


def test_a_renewal_never_overwrites_a_replaced_token(account):
    accounts.connect("instagram", AccountInfo(IG_ID, "banana"), "IGAAreplaced")
    assert accounts.renew("instagram", IG_ID, TOKEN, "IGAArenewed") is False
    assert accounts.active_secret("instagram") == "IGAAreplaced"


def test_platform_reasons_are_scrubbed_of_account_tokens(account):
    assert TOKEN not in bootstrap._scrub("instagram", f"failed with {TOKEN}")


# ── sending ───────────────────────────────────────────────────────────────────

async def test_long_text_is_split_by_bytes(meta, account):
    async with running() as adapter:
        text = "é" * 700 + " " + "🍌" * 300
        await adapter.send(conversation_for(ALICE), Content(text))
    pieces = [s["message"]["text"] for s in meta.sent]
    assert len(pieces) >= 3 and all(len(p.encode()) <= 1000 for p in pieces)
    assert "".join(pieces).replace(" ", "") == text.replace(" ", "")


def test_split_text_prefers_line_ends():
    assert split_text("a" * 600 + "\n" + "b" * 600) == ["a" * 600, "b" * 600]
    assert split_text("  ") == []


async def test_files_are_named_and_a_closed_window_is_explained(meta, account):
    async with running() as adapter:
        await adapter.send(conversation_for(ALICE), Content("\u200b", (OutgoingFile("cat.png", b"x"),)))
        assert "cat.png" in meta.sent[0]["message"]["text"]
        meta.send_error = {"message": "outside of allowed window", "code": 10, "error_subcode": 2534022}
        with pytest.raises(SendError, match="24 hours"):
            await adapter.send(conversation_for(ALICE), Content("late"))
        await adapter.reply_sink(_message()).notice_private("does not raise")


def _message():
    from bananabot.interfaces.messages import Message, User

    return Message("instagram:1", conversation_for(ALICE, "alice"), User(f"instagram:{ALICE}", "alice"), "hi",
                   datetime.now(timezone.utc))


def test_parse_time():
    want = datetime(2022, 7, 12, 19, 11, 7, tzinfo=timezone.utc)
    assert parse_time("2022-07-12T19:11:07+0000") == want
    assert parse_time(int(want.timestamp())) == want == parse_time(str(int(want.timestamp() * 1000)))
    assert parse_time("nonsense") is None and parse_time(None) is None


# ── accounts ──────────────────────────────────────────────────────────────────

def test_choosing_between_accounts():
    assert accounts.connect("instagram", AccountInfo("1", "one"), "s1") is True  # the first is used
    assert accounts.connect("instagram", AccountInfo("2", "two"), "s2") is False
    assert accounts.active("instagram").name == "one"
    accounts.select("instagram", "2")
    assert accounts.active_secret("instagram") == "s2"
    accounts.remove("instagram", "2")
    assert accounts.active("instagram") is None  # never switched to another by itself
    with pytest.raises(ValueError):
        accounts.select("instagram", "2")


def test_enabling_needs_an_account():
    with pytest.raises(ValueError, match="an account"):
        catalog.set_platform_enabled("instagram", True)
    accounts.connect("instagram", AccountInfo("1", "one"), "s1")
    catalog.set_platform_enabled("instagram", True)
    assert catalog.enabled_platforms() == ["discord", "instagram"]


def test_people_are_validated_and_nobody_is_the_default():
    assert not accounts.is_allowed("instagram", "alice")
    assert accounts.set_people("instagram", "@Alice, bob.b\nalice") == ["alice", "bob.b"]
    assert accounts.is_allowed("instagram", "ALICE") and not accounts.is_allowed("instagram", "")
    with pytest.raises(ValueError):
        accounts.set_people("instagram", "<script>")
    assert accounts.people("instagram") == ["alice", "bob.b"]


def test_a_hand_edited_entry_does_not_break_reading():
    persisted_state.save_dict("platform_accounts", {"instagram": {"active": 5, "accounts": {"1": "x"}, "people": "all"}})
    assert accounts.accounts("instagram") == [] and accounts.people("instagram") == []


# ── onboarding page ───────────────────────────────────────────────────────────

@pytest.fixture
async def client():
    async with TestClient(TestServer(web.create_app())) as c:
        yield c


def _origin(c):
    return {"Origin": f"http://{c.server.host}:{c.server.port}"}


async def _login(c) -> str:
    await c.post("/login", data={"name": "admin", "password": LOGIN}, headers=_origin(c), allow_redirects=False)
    return re.search(r'name=csrf value="([^"]+)"', await (await c.get("/")).text()).group(1)


async def _post(c, path, **fields):
    resp = await c.post(path, data=fields, headers=_origin(c), allow_redirects=False)
    return resp.status


PAGE = "/social/accounts/instagram"


async def test_onboarding_from_nothing_to_enabled(client, meta):
    csrf = await _login(client)
    social = await (await client.get("/social")).text()
    assert f'href="{PAGE}"' in social and "No account chosen" in social
    page = await (await client.get(PAGE)).text()
    assert "Generate a token" in page and "Turn on</button>" not in page

    assert await _post(client, f"{PAGE}/connect", csrf=csrf, secret="wrong") == 303
    page = await (await client.get(PAGE)).text()
    assert "rejected this token" in page and accounts.accounts("instagram") == []

    await _post(client, f"{PAGE}/connect", csrf=csrf, secret=f" {TOKEN} ")
    page = await (await client.get(PAGE)).text()
    assert "Connected @banana" in page and "In use" in page and "Turn on</button>" in page
    await _post(client, f"{PAGE}/people", csrf=csrf, people="alice")
    await _post(client, "/social/platforms/enabled", csrf=csrf, platform="instagram", value="on")
    assert "instagram" in catalog.enabled_platforms()
    social = await (await client.get("/social")).text()
    assert "@banana" in social and "Answers 1 person" in social
    for path in (PAGE, "/social", "/settings", "/"):
        assert TOKEN not in await (await client.get(path)).text()


async def test_switching_and_removing_accounts_on_the_page(client):
    accounts.connect("instagram", AccountInfo("1", "one"), "s1")
    accounts.connect("instagram", AccountInfo("2", "<b>two"), "s2")
    csrf = await _login(client)
    page = await (await client.get(PAGE)).text()
    assert page.count("Use this account</button>") == 1 and "<b>two" not in page
    await _post(client, f"{PAGE}/select", csrf=csrf, account="2")
    assert accounts.active("instagram").id == "2"
    await _post(client, f"{PAGE}/remove", csrf=csrf, account="2")
    assert [a.id for a in accounts.accounts("instagram")] == ["1"]


async def test_onboarding_is_guarded(client):
    assert (await client.get(PAGE, allow_redirects=False)).status in (302, 303)  # signed out
    csrf = await _login(client)
    for action in ("connect", "select", "remove", "people"):
        assert await _post(client, f"{PAGE}/{action}", secret="x", account="1", people="x") in (400, 403)
    assert (await client.get("/social/accounts/discord")).status == 404  # has no accounts
    assert (await client.get("/social/accounts/nope")).status == 404
    assert await _post(client, "/social/accounts/nope/connect", csrf=csrf) == 404


def test_the_running_label_comes_from_the_catalogue(account):
    from bananabot.platform.running import running_platforms

    registry.register(InstagramAdapter())
    assert [(p.label, p.connected) for p in running_platforms()] == [("Instagram", False)]
