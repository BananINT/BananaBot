"""Signing in to an MCP server with OAuth, against a real HTTP server that is
both the MCP server and its sign-in server."""
from __future__ import annotations

import asyncio
import re
import time
from types import SimpleNamespace
from urllib.parse import parse_qs, urlsplit

import pytest
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer

from bananabot.access import account
from bananabot.admin import web as admin_web
from bananabot.admin import web_settings
from bananabot.interfaces.tools import McpServerConfig
from bananabot.mcp_servers import mcp_client, mcp_config, mcp_oauth
from bananabot.mcp_servers.mcp_client import McpManager
from bananabot.settings import persisted_state

PASSWORD = "test-token-0123456789-abcdefghijklmnopqrstuvwxyz"


@pytest.fixture
async def remote():
    """The server: `valid` are the access tokens it takes, `renewals` the renewal tokens."""
    state = SimpleNamespace(valid=set(), renewals=set(), grants=[], registered=[], count=0, register=True, token_status=200)

    async def mcp(request):
        if request.headers.get("Authorization", "").removeprefix("Bearer ") not in state.valid:
            return web.Response(status=401, headers={
                "WWW-Authenticate": f'Bearer resource_metadata="{state.url}/.well-known/oauth-protected-resource"',
            })
        if request.method != "POST":
            return web.Response(status=405)
        message = await request.json()
        answers = {
            "initialize": lambda: {
                "protocolVersion": message["params"]["protocolVersion"], "capabilities": {"tools": {}},
                "serverInfo": {"name": "r", "version": "1"}, "instructions": "be nice",
            },
            "tools/list": lambda: {"tools": [{"name": "remote_tool", "inputSchema": {"type": "object"}}]},
            "tools/call": lambda: {"content": [{"type": "text", "text": "done"}]},
        }
        if "id" not in message:
            return web.Response(status=202)
        return web.json_response({"jsonrpc": "2.0", "id": message["id"], "result": answers[message["method"]]()})

    async def resource(request):
        return web.json_response({"resource": f"{state.url}/mcp", "authorization_servers": [state.url]})

    async def metadata(request):
        return web.json_response({
            "issuer": state.url, "authorization_endpoint": f"{state.url}/login", "token_endpoint": f"{state.url}/tok",
            "registration_endpoint": f"{state.url}/reg", "code_challenge_methods_supported": ["S256"],
        })

    async def register(request):
        if not state.register:
            return web.json_response({"error": "access_denied"}, status=403)
        state.registered.append(await request.json())
        return web.json_response({**state.registered[-1], "client_id": "auto"}, status=201)

    async def token(request):
        form = dict(await request.post())
        state.grants.append(form)
        if state.token_status != 200:
            return web.Response(status=state.token_status)
        if form["grant_type"] == "refresh_token":
            if form["refresh_token"] not in state.renewals:
                return web.json_response({"error": "invalid_grant"}, status=400)
            state.renewals.discard(form["refresh_token"])
        state.count += 1
        state.valid = {f"access{state.count}"}
        state.renewals.add(f"renew{state.count}")
        return web.json_response({
            "access_token": f"access{state.count}", "token_type": "bearer", "expires_in": 3600,
            "refresh_token": f"renew{state.count}",
        })

    app = web.Application()
    app.add_routes([
        web.route("*", "/mcp", mcp), web.get("/.well-known/oauth-protected-resource", resource),
        web.get("/.well-known/oauth-authorization-server", metadata), web.post("/reg", register), web.post("/tok", token),
    ])
    async with TestServer(app) as server:
        state.url = str(server.make_url("")).rstrip("/")
        yield state


@pytest.fixture
async def manager(monkeypatch):
    manager = McpManager()
    monkeypatch.setattr(mcp_client, "mcp_manager", manager)
    yield manager
    for name in list(mcp_oauth._under_way):
        mcp_oauth._cancel(name)
    await manager.shutdown()


def _config(remote) -> McpServerConfig:
    return McpServerConfig(url=f"{remote.url}/mcp")


async def _sign_in(remote, **client) -> dict[str, list[str]]:
    await mcp_oauth.start("r", f"{remote.url}/mcp", {}, "http://localhost:8090/tools/mcp/callback", **client)
    query = parse_qs(urlsplit(mcp_oauth.page_address("r")).query)
    assert await mcp_oauth.finish(f"http://localhost:8090/tools/mcp/callback?code=abc&state={query['state'][0]}") == "r"
    return query


async def test_sign_in_then_use_then_survive_a_restart(remote, manager):
    error = await mcp_config.add_or_update_mcp_server("r", _config(remote))
    assert "asks for a sign-in" in error and mcp_config.needs_sign_in("r") and not manager._retries
    query = await _sign_in(remote)
    assert query["code_challenge_method"] == ["S256"] and query["resource"] == [f"{remote.url}/mcp"]
    assert remote.grants[0]["code"] == "abc" and remote.grants[0]["code_verifier"]
    assert await mcp_config.reconnect_mcp_server("r", _config(remote)) is None
    assert not mcp_config.needs_sign_in("r") and manager.cached_guidance("r") == "be nice"
    assert await manager.call_tool("remote_tool", {}) == "done"

    # A restart finds the sign-in ended: renewed where the server said, not at a guessed address.
    stored = persisted_state.load_dict("mcp_sign_ins")
    stored["r"]["expires_at"] = time.time() - 5
    persisted_state.save_dict("mcp_sign_ins", stored)
    remote.valid.clear()
    assert await mcp_config.reconnect_mcp_server("r", _config(remote)) is None
    assert remote.grants[-1]["grant_type"] == "refresh_token"
    kept = persisted_state.load_dict("mcp_sign_ins")["r"]
    assert kept["tokens"]["refresh_token"] == "renew2" and kept["expires_at"] > time.time()


async def test_a_token_refused_early_is_renewed_within_the_call(remote, manager):
    await mcp_config.add_or_update_mcp_server("r", _config(remote))
    await _sign_in(remote)
    await mcp_config.reconnect_mcp_server("r", _config(remote))
    remote.valid.clear()
    assert await manager.call_tool("remote_tool", {}) == "done"
    assert [g["grant_type"] for g in remote.grants] == ["authorization_code", "refresh_token"]


async def test_a_sign_in_that_ended_says_so(remote, manager):
    await mcp_config.add_or_update_mcp_server("r", _config(remote))
    await _sign_in(remote)
    await mcp_config.reconnect_mcp_server("r", _config(remote))
    remote.valid.clear()
    remote.renewals.clear()
    with pytest.raises(RuntimeError, match="sign-in has ended"):
        await manager.call_tool("remote_tool", {})
    assert mcp_config.needs_sign_in("r")


async def test_a_sign_in_server_that_is_down_does_not_end_the_sign_in(remote, manager):
    await mcp_config.add_or_update_mcp_server("r", _config(remote))
    await _sign_in(remote)
    await mcp_config.reconnect_mcp_server("r", _config(remote))
    remote.valid.clear()
    remote.token_status = 503
    with pytest.raises(ConnectionError, match="answered 503"):
        await manager.call_tool("remote_tool", {})
    assert not mcp_config.needs_sign_in("r")
    remote.token_status = 200
    assert await manager.call_tool("remote_tool", {}) == "done"


async def test_an_own_client_id_is_used_where_the_bot_cannot_register(remote, manager):
    remote.register = False
    await mcp_config.add_or_update_mcp_server("r", _config(remote))
    with pytest.raises(mcp_oauth.SignInError):
        await _sign_in(remote)
    query = await _sign_in(remote, client_id="mine", client_secret="hush")
    assert query["client_id"] == ["mine"] and remote.grants[0]["client_secret"] == "hush"
    assert mcp_oauth.own_client_id("r", f"{remote.url}/mcp") == "mine"


async def test_answers_that_do_not_belong_are_refused(remote, manager):
    await mcp_config.add_or_update_mcp_server("r", _config(remote))
    await mcp_oauth.start("r", f"{remote.url}/mcp", {}, "http://localhost/cb")
    for answer in ("", "code=x", "code=x&state=", "code=x&state=wrong", "http://localhost/cb?code=x&state=é"):
        with pytest.raises(mcp_oauth.SignInError, match="no sign-in under way"):
            await mcp_oauth.finish(answer)
    state = parse_qs(urlsplit(mcp_oauth.page_address("r")).query)["state"][0]
    with pytest.raises(mcp_oauth.SignInError, match="said no"):
        await mcp_oauth.finish(f"error=access_denied&error_description=said+no&state={state}")
    assert not remote.grants and not mcp_oauth.is_signed_in("r", f"{remote.url}/mcp")


async def test_a_token_does_not_follow_the_name_to_another_address(remote, manager):
    await mcp_config.add_or_update_mcp_server("r", _config(remote))
    await _sign_in(remote)
    assert not mcp_oauth.is_signed_in("r", "http://127.0.0.1:9/mcp")
    await mcp_config.add_or_update_mcp_server("r", McpServerConfig(url="http://127.0.0.1:9/mcp"))
    assert "r" not in persisted_state.load_dict("mcp_sign_ins")


async def test_deleting_a_server_drops_its_sign_in(remote, manager):
    await mcp_config.add_or_update_mcp_server("r", _config(remote))
    await _sign_in(remote)
    await mcp_config.delete_mcp_server("r")
    assert persisted_state.load_dict("mcp_sign_ins") == {}


@pytest.mark.parametrize("server, address, allowed", [
    ("https://8.8.8.8/mcp", "https://8.8.8.8/token", True),
    ("https://8.8.8.8/mcp", "https://1.1.1.1/token", True),
    ("https://8.8.8.8/mcp", "http://1.1.1.1/token", False),
    ("https://8.8.8.8/mcp", "https://127.0.0.1/token", False),
    ("http://192.168.1.5/mcp", "http://192.168.1.6/token", True),
])
async def test_a_public_server_cannot_point_the_bot_inside(server, address, allowed):
    if allowed:
        await mcp_oauth._check_address(server, address)
    else:
        with pytest.raises(mcp_oauth.SignInError):
            await mcp_oauth._check_address(server, address)


async def test_the_admin_signs_in_from_the_page(remote, manager, tmp_path, monkeypatch):
    web_settings.reset_cache()
    account.reset_cache()
    account.create("admin", PASSWORD)
    await mcp_config.add_or_update_mcp_server("r", _config(remote))
    async with TestClient(TestServer(admin_web.create_app())) as client:
        origin = f"http://{client.server.host}:{client.server.port}"

        async def post(path, **fields):
            return await client.post(path, data=fields, headers={"Origin": origin}, allow_redirects=False)

        # Back from the server without a session: passed on, nothing done, nothing unescaped.
        page = await (await client.get('/tools/mcp/callback?code=a&state="><script>')).text()
        assert "/tools/mcp/sign-in/finish?code=a" in page and "<script>" not in page
        assert (await client.get("/tools/mcp/sign-in?name=r", allow_redirects=False)).status == 303

        await post("/login", name="admin", password=PASSWORD)
        tools = await (await client.get("/tools")).text()
        assert "sign-in needed" in tools and "/tools/mcp/sign-in?name=r" in tools
        csrf = re.search(r'name=csrf value="([^"]+)"', tools).group(1)
        assert (await post("/tools/mcp/sign-in", name="r")).status == 403
        resp = await post("/tools/mcp/sign-in", csrf=csrf, name="r")
        page = await (await client.get(resp.headers["Location"])).text()
        assert f"{remote.url}/login?" in page
        assert remote.registered[0]["redirect_uris"] == [f"{origin}/tools/mcp/callback"]
        state = parse_qs(urlsplit(mcp_oauth.page_address("r")).query)["state"][0]
        page = await (await client.get(f"/tools/mcp/sign-in/finish?code=abc&state={state}")).text()
        assert "Finish" in page and not remote.grants  # a GET changes nothing
        await post("/tools/mcp/sign-in/finish", csrf=csrf, answer=f"code=abc&state={state}")
        page = await (await client.get("/tools")).text()
        assert "Signed in to r and connected (1 tools)" in page and "sign-in needed" not in page
        assert "access1" not in page

        await post("/tools/mcp/reconnect", csrf=csrf, name="r")
        assert "Reloaded r and connected" in await (await client.get("/tools")).text()
        assert "Forget it" in await (await client.get("/tools/mcp/sign-in?name=r")).text()
        await post("/tools/mcp/sign-in/forget", csrf=csrf, name="r")
        assert mcp_config.needs_sign_in("r") and not mcp_oauth.is_signed_in("r", f"{remote.url}/mcp")


@pytest.mark.parametrize("origin, address", [
    ("https://bot.example", "https://bot.example/tools/mcp/callback"),
    ("http://localhost:8090", "http://localhost:8090/tools/mcp/callback"),
    ("http://192.168.1.9:8090", "http://localhost:8090/tools/mcp/callback"),
])
def test_the_address_to_come_back_to_is_one_sign_in_servers_accept(origin, address):
    from aiohttp.test_utils import make_mocked_request

    from bananabot.admin.web.mcp_sign_in import _callback_address

    request = make_mocked_request("POST", "/tools/mcp/sign-in", headers={"Origin": origin})
    assert _callback_address(request)[0] == address


async def test_a_damaged_sign_in_is_asked_for_again(remote, manager):
    url = f"{remote.url}/mcp"
    persisted_state.save_dict("mcp_sign_ins", {"r": {"url": url, "tokens": {"nope": 1}, "client": {}}})
    async with asyncio.timeout(5):
        assert "asks for a sign-in" in await mcp_config.reconnect_mcp_server("r", _config(remote))
