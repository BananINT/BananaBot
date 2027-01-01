"""
Tests for the web admin page (admin/web/) and the neutral registry the
Discord panel shares with it. The page is LAN-exposed over plain HTTP, so most
of these exercise the security surface: login throttling, sessions, CSRF.
"""
from __future__ import annotations

import re
from types import SimpleNamespace

import pytest
from aiohttp.test_utils import TestClient, TestServer

from bananabot.interfaces.tools import tool_metadata
from bananabot.settings import persisted_state, runtime_settings
from bananabot.access import account
from bananabot.admin import registry, web, web_settings
from bananabot.interfaces.errors import SaveFailed

TOKEN = "test-token-0123456789-abcdefghijklmnopqrstuvwxyz"


@pytest.fixture(autouse=True)
def isolated(tmp_path, monkeypatch):
    """A private config file and personas dir, and a known login token."""
    monkeypatch.setenv("CONFIG_PATH", str(tmp_path / "config.json"))
    monkeypatch.setattr("bananabot.knowledge.persona_manager.PERSONAS_DIR", str(tmp_path / "personas"))
    web_settings.reset_cache()
    account.reset_cache()
    account.create("admin", TOKEN)
    yield
    for key in ("tool_timeout_seconds", "default_context_messages"):
        runtime_settings.clear_setting(key)


@pytest.fixture
async def client():
    app = web.create_app()
    async with TestClient(TestServer(app)) as c:
        yield c


def _origin(client: TestClient) -> dict[str, str]:
    return {"Origin": f"http://{client.server.host}:{client.server.port}"}


async def _login(client: TestClient) -> str:
    resp = await client.post("/login", data={"name": "admin", "password": TOKEN}, headers=_origin(client), allow_redirects=False)
    assert resp.status == 303
    page = await (await client.get("/")).text()
    return re.search(r'name=csrf value="([^"]+)"', page).group(1)


async def _post(client, path, csrf, **fields):
    return await client.post(
        path, data={"csrf": csrf, **fields}, headers=_origin(client), allow_redirects=False
    )


# ── Login, throttle, sessions ─────────────────────────────────────────────────

async def test_unauthenticated_get_redirects_to_login(client):
    resp = await client.get("/", allow_redirects=False)
    assert resp.status == 303
    assert resp.headers["Location"] == "/login"
    assert (await client.get("/settings", allow_redirects=False)).headers["Location"] == "/login"


async def test_wrong_token_is_rejected(client):
    resp = await client.post("/login", data={"name": "admin", "password": "nope"}, headers=_origin(client))
    assert resp.status == 401
    assert COOKIE not in resp.cookies


COOKIE = web.COOKIE_NAME


async def test_throttle_after_five_failures(client):
    for _ in range(5):
        assert (await client.post("/login", data={"token": "bad"}, headers=_origin(client))).status == 401
    resp = await client.post("/login", data={"token": "bad"}, headers=_origin(client))
    assert resp.status == 429
    assert int(resp.headers["Retry-After"]) > 0
    # Even the right token is refused while throttled: no guessing oracle.
    assert (await client.post("/login", data={"name": "admin", "password": TOKEN}, headers=_origin(client))).status == 429


def test_throttle_window_expires():
    now = [0.0]
    throttle = web.LoginThrottle(clock=lambda: now[0])
    for _ in range(web.THROTTLE_PER_CLIENT):
        throttle.record_failure("1.2.3.4")
    assert throttle.retry_after("1.2.3.4") > 0
    assert throttle.retry_after("5.6.7.8") == 0
    now[0] += web.THROTTLE_WINDOW_SECONDS + 1
    assert throttle.retry_after("1.2.3.4") == 0


def test_global_throttle_cap():
    throttle = web.LoginThrottle(clock=lambda: 0.0)
    for i in range(web.THROTTLE_GLOBAL):
        throttle.record_failure(f"10.0.0.{i}")
    assert throttle.retry_after("192.168.1.1") > 0


async def test_login_sets_strict_httponly_cookie_and_never_echoes_token(client):
    resp = await client.post("/login", data={"name": "admin", "password": TOKEN}, headers=_origin(client), allow_redirects=False)
    cookie = resp.cookies[COOKIE]
    assert cookie["httponly"] and cookie["samesite"] == "Strict" and cookie["path"] == "/"
    assert TOKEN not in resp.headers.get("Location", "")
    assert TOKEN not in await resp.text()
    for path in ("/", "/social", "/settings", "/tools", "/personas", "/models", "/providers", "/login"):
        body = await (await client.get(path)).text()
        assert TOKEN not in body, path


async def test_idle_session_expires():
    now = [0.0]
    store = web.SessionStore(clock=lambda: now[0])
    sid, _ = store.create()
    assert store.get(sid) is not None
    now[0] += web.SESSION_IDLE_SECONDS + 1
    assert store.get(sid) is None


async def test_changing_the_password_invalidates_sessions(client):
    await _login(client)
    assert (await client.get("/", allow_redirects=False)).status == 200
    account.update("admin", "another long password")
    assert (await client.get("/", allow_redirects=False)).status == 303


async def test_logout_drops_session(client):
    csrf = await _login(client)
    assert (await _post(client, "/logout", csrf)).status == 303
    assert (await client.get("/", allow_redirects=False)).status == 303


# ── CSRF & origin ─────────────────────────────────────────────────────────────

async def test_post_requires_csrf_token(client):
    await _login(client)
    no_token = await client.post("/switch", data={"key": "footer", "value": "off"}, headers=_origin(client))
    assert no_token.status == 403
    bad = await client.post("/switch", data={"key": "footer", "value": "off", "csrf": "wrong"}, headers=_origin(client))
    assert bad.status == 403


async def test_cross_site_origin_is_refused(client):
    csrf = await _login(client)
    resp = await client.post(
        "/switch", data={"csrf": csrf, "key": "footer", "value": "off"},
        headers={"Origin": "http://evil.example"}, allow_redirects=False,
    )
    assert resp.status == 403
    resp = await client.post(
        "/switch", data={"csrf": csrf, "key": "footer", "value": "off"},
        headers={"Referer": "http://evil.example/x"}, allow_redirects=False,
    )
    assert resp.status == 403
    # An opaque origin (sandboxed frame, data: URL) is refused too — which is
    # why the page must not use "no-referrer": that makes browsers send
    # `Origin: null` on the page's own forms and locks everyone out.
    resp = await client.post(
        "/switch", data={"csrf": csrf, "key": "footer", "value": "off"},
        headers={"Origin": "null"}, allow_redirects=False,
    )
    assert resp.status == 403


async def test_get_does_not_change_state(client):
    await _login(client)
    before = [sw.getter() for g in registry.SWITCH_GROUP_TITLES for sw in registry.switches(g)]
    await client.get("/switch?key=footer&value=off")
    await client.get("/lockdown?value=on")
    after = [sw.getter() for g in registry.SWITCH_GROUP_TITLES for sw in registry.switches(g)]
    assert before == after and not registry.is_locked()


async def test_security_headers_on_every_response(client):
    pages = [await client.get("/login"), await client.get("/", allow_redirects=False)]
    await _login(client)
    pages.append(await client.get("/settings"))
    pages.append(await client.get("/nope"))
    pages.append(await client.get("/static/admin.js"))
    expected_csp = (
        "default-src 'none'; script-src 'self'; "
        "connect-src 'self'; style-src 'self' 'unsafe-inline'; "
        "img-src 'self' data:; form-action 'self'; frame-ancestors 'none'; base-uri 'none'; object-src 'none'"
    )
    for resp in pages:
        h = resp.headers
        assert h["Content-Security-Policy"] == expected_csp
        assert h["X-Frame-Options"] == "DENY"
        assert h["Referrer-Policy"] == "same-origin"
        assert h["X-Content-Type-Options"] == "nosniff"
        assert h["Cache-Control"] == "no-store"


async def test_static_assets_are_public_with_security_headers(client):
    for path, ctype in (("/static/admin.js", "text/javascript; charset=utf-8"), ("/static/admin.css", "text/css; charset=utf-8")):
        resp = await client.get(path, allow_redirects=False)
        assert resp.status == 200
        assert resp.headers["Content-Type"] == ctype
        assert resp.headers["X-Content-Type-Options"] == "nosniff"
        assert "Content-Security-Policy" in resp.headers
        assert len(await resp.read()) > 100


async def test_only_the_two_static_files_are_served(client):
    for path in ("/static/", "/static", "/static/web.py", "/static/..%2fweb.py", "/static/%2e%2e/web.py",
                 "/static/admin.js/", "/static/admin.js.map", "/static/sub/admin.css"):
        resp = await client.get(path, allow_redirects=False)
        assert resp.status in (404, 301, 303, 308) and resp.status != 200, path
        assert b"CSRF" not in await resp.read()
    # Anything under /static/ other than the two files is a hard 404, logged in or not.
    for path in ("/static/web.py", "/static/..%2fweb.py", "/static/"):
        assert (await client.get(path, allow_redirects=False)).status == 404, path
    # Everything else still needs a login.
    assert (await client.get("/settings", allow_redirects=False)).headers["Location"] == "/login"
    assert (await client.get("/personas", allow_redirects=False)).status == 303


async def test_static_post_is_not_allowed(client):
    resp = await client.post("/static/admin.js", data={}, headers=_origin(client), allow_redirects=False)
    assert resp.status == 405


async def _all_pages(client):
    from bananabot.knowledge.persona_manager import save_custom_persona
    from bananabot.models.provider_manager import save_custom_provider

    save_custom_persona("pg1", "Pg", "d", "prompt", "🎭")
    save_custom_provider(id="pg_box", name="PgBox", engine="openai", host="http://10.0.0.5:1234", api_key="")
    paths = ["/", "/social", "/settings", "/tools", "/personas", "/personas/edit", "/personas/edit?id=pg1",
             "/models", "/providers", "/providers/edit", "/providers/edit?id=pg_box"]
    return {path: await (await client.get(path)).text() for path in paths}


async def test_every_post_form_carries_csrf(client, fresh_targets):
    csrf = await _login(client)
    pages = await _all_pages(client)
    seen = 0
    for path, page in pages.items():
        for form in re.findall(r"<form method=post.*?</form>", page, re.S):
            seen += 1
            assert f'<input type=hidden name=csrf value="{csrf}">' in form, (path, form[:120])
        assert page.count("<form method=post") == len(re.findall(r"<form method=post.*?</form>", page, re.S)), path
    assert seen > 20


async def test_pages_have_no_inline_script(client, fresh_targets):
    login_page = await (await client.get("/login")).text()
    await _login(client)
    pages = {**await _all_pages(client), "/login": login_page}
    for path, page in pages.items():
        tags = re.findall(r"<script[^>]*>", page)
        assert tags == ['<script type=module blocking=render src="/static/admin.js">'], path
        assert not re.search(r"\son\w+\s*=", page), path  # no inline event handlers
        assert 'rel=stylesheet href="/static/admin.css"' in page


async def test_nav_marks_current_page_and_dialogs_are_closed_and_labelled(client, fresh_targets):
    await _login(client)
    pages = await _all_pages(client)
    assert 'href="/settings" aria-current=page' in pages["/settings"]
    assert pages["/settings"].count("aria-current=page") == 1
    for path in ("/personas/edit?id=pg1", "/providers/edit?id=pg_box"):
        assert re.search(r'<dialog id="confirm-delete" aria-labelledby="confirm-delete-title">', pages[path])
        assert 'data-confirm="confirm-delete"' in pages[path]
        assert "<dialog open" not in pages[path]
    assert 'data-confirm="confirm-lockdown"' in pages["/"]


async def test_login_form_is_autofill_friendly(client):
    page = await (await client.get("/login")).text()
    assert "<label for=" in page and "autocomplete=username" in page and "autocomplete=current-password" in page
    assert "python -m bananabot.admin" in page


async def test_oversized_body_is_refused(client):
    csrf = await _login(client)
    resp = await _post(client, "/settings", csrf, key="tool_timeout_seconds", value="x" * (web.MAX_BODY_BYTES + 10))
    assert resp.status == 413


# ── Behaviour shared with the Discord panel ───────────────────────────────────

async def test_switch_toggle_uses_registry_setter(client):
    switch = next(sw for sw in registry.switches("formatting") if sw.key == "footer")
    original = switch.getter()
    try:
        csrf = await _login(client)
        resp = await _post(client, "/switch", csrf, key="footer", value="off" if original else "on")
        assert resp.status == 303
        assert switch.getter() is (not original)
    finally:
        switch.setter(original)


async def test_unknown_switch_is_reported(client):
    csrf = await _login(client)
    resp = await _post(client, "/switch", csrf, key="bogus", value="on")
    assert resp.status == 303
    assert "Unknown switch" in await (await client.get("/")).text()


async def test_runtime_setting_range_error_and_clear(client):
    csrf = await _login(client)
    default = runtime_settings._DEFAULTS_BY_ATTR["tool_timeout_seconds"]
    await _post(client, "/settings", csrf, **{"setting-tool_timeout_seconds": "99999"})
    page = await (await client.get("/settings")).text()
    assert "must be between" in page
    assert runtime_settings.current("tool_timeout_seconds") != 99999

    await _post(client, "/settings", csrf, **{"setting-tool_timeout_seconds": "77"})
    assert runtime_settings.current("tool_timeout_seconds") == 77
    await _post(client, "/settings", csrf, reset="tool_timeout_seconds")
    assert runtime_settings.current("tool_timeout_seconds") == default


async def test_one_save_covers_a_card_and_touches_only_what_changed(client, monkeypatch):
    csrf = await _login(client)
    saved = []
    real = registry.set_setting
    monkeypatch.setattr(registry, "set_setting", lambda key, raw: (saved.append(key), real(key, raw))[1])
    page = await (await client.get("/settings")).text()
    fields = dict(re.findall(r'name="(setting-[a-z_]+)" value="([^"]*)"', page))
    assert "reset=" not in page and ">Reset<" not in page  # everything is at its default
    try:
        fields["setting-tool_timeout_seconds"] = "77"
        await _post(client, "/settings", csrf, **fields)
        assert saved == ["tool_timeout_seconds"] and runtime_settings.current("tool_timeout_seconds") == 77
        page = await (await client.get("/settings")).text()
        assert "Saved: Tool timeout (s)." in page
        assert re.findall(r"name=reset value=(\w+)", page) == ["tool_timeout_seconds"]
        # Reset belongs to a form of its own, so Enter in a field saves.
        assert all("form=reset-setting" in b for b in re.findall(r"<button[^>]*name=reset[^>]*>", page))
        assert page.count("<form id=reset-setting") == 1
        await _post(client, "/settings", csrf, **{"setting-tool_timeout_seconds": ""})  # blank: the default
        assert runtime_settings.current("tool_timeout_seconds") == 30
        await _post(client, "/settings", csrf, **{"setting-tool_timeout_seconds": "30"})
        assert "Nothing changed." in await (await client.get("/settings")).text()
    finally:
        runtime_settings.clear_setting("tool_timeout_seconds")


async def test_attachment_limit_is_edited_in_megabytes(client):
    csrf = await _login(client)
    key, field = "max_attachment_bytes", "setting-max_attachment_bytes"
    try:
        page = await (await client.get("/settings")).text()
        assert f'name="{field}" value="100"' in page and "Default 100 MB" in page
        await _post(client, "/settings", csrf, **{field: "1.5"})
        assert runtime_settings.current(key) == 1572864
        assert f'name="{field}" value="1.5"' in await (await client.get("/settings")).text()
        for bad in ("inf", "nan", "lots", "-1"):
            await _post(client, "/settings", csrf, **{field: bad})
            assert "banner err" in await (await client.get("/settings")).text(), bad
        assert runtime_settings.current(key) == 1572864
    finally:
        runtime_settings.clear_setting(key)


async def test_web_admin_port_not_editable_from_page(client):
    csrf = await _login(client)
    before = runtime_settings.current("web_admin_port")
    await _post(client, "/settings", csrf, **{"setting-web_admin_port": "9999"})
    assert runtime_settings.current("web_admin_port") == before


async def test_thinking_mode_and_lockdown(client):
    csrf = await _login(client)
    original = registry.thinking_mode()
    try:
        await _post(client, "/thinking", csrf, mode="off")
        assert registry.thinking_mode() == "off"
        await _post(client, "/thinking", csrf, mode="bogus")
        assert registry.thinking_mode() == "off"
        await _post(client, "/lockdown", csrf, value="on")
        assert registry.is_locked()
    finally:
        registry.set_thinking_mode(original)
        registry.lift_lockdown()
    assert not registry.is_locked()


async def test_persona_prompt_is_escaped(client):
    from bananabot.knowledge.persona_manager import save_custom_persona

    save_custom_persona("xss", "<b>Name</b>", "<i>d</i>", "<script>alert(1)</script>", "🎭")
    await _login(client)
    for path in ("/personas/edit?id=xss", "/personas"):
        body = await (await client.get(path)).text()
        assert "<script>alert(1)</script>" not in body
        assert "<b>Name</b>" not in body
    assert "&lt;script&gt;alert(1)&lt;/script&gt;" in await (await client.get("/personas/edit?id=xss")).text()


async def test_persona_create_default_delete(client):
    from bananabot.knowledge import persona_manager as pm

    csrf = await _login(client)
    await _post(client, "/personas/save", csrf, id="web1", name="Web", description="d", system_prompt="be web", icon="🕸️")
    assert pm.get_persona("web1").system_prompt == "be web"
    await _post(client, "/personas/use", csrf, chat="web1")
    assert pm.get_global_default_persona_id() == "web1"
    await _post(client, "/personas/save", csrf, id="serious", name="x", system_prompt="y")
    assert "built-in" in await (await client.get("/personas")).text()
    await _post(client, "/personas/delete", csrf, id="web1")
    assert pm.get_persona("web1") is None


async def test_provider_blank_api_key_keeps_old_and_never_rendered(client, fresh_targets):
    from bananabot.models.provider_manager import get_provider, save_custom_provider

    secret = "sk-very-secret-key-123"
    save_custom_provider(id="lan_box", name="LAN", engine="openai", host="http://10.0.0.5:1234", api_key=secret)
    csrf = await _login(client)
    for path in ("/providers", "/providers/edit?id=lan_box"):
        assert secret not in await (await client.get(path)).text()

    await _post(client, "/providers/save", csrf, id="lan_box", editing="1", name="LAN 2", engine="openai",
                host="http://10.0.0.6:1234", api_key="", icon="🔌")
    saved = get_provider("lan_box")
    assert saved.name == "LAN 2" and saved.host == "10.0.0.6:1234" and saved.api_key == secret

    await _post(client, "/providers/save", csrf, id="lan_box", editing="1", name="LAN 2", engine="openai",
                host="http://10.0.0.6:1234", api_key="new-key", icon="🔌")
    assert get_provider("lan_box").api_key == "new-key"

    await _post(client, "/providers/save", csrf, id="lan_box", editing="1", name="LAN 2", engine="openai",
                host="http://10.0.0.6:1234", api_key="", clear_api_key="1", icon="🔌")
    assert get_provider("lan_box").api_key == ""

    await _post(client, "/providers/delete", csrf, id="lan_box")
    assert get_provider("lan_box") is None


async def test_builtin_provider_cannot_be_overwritten(client):
    csrf = await _login(client)
    await _post(client, "/providers/save", csrf, id="omniroute", name="x", engine="openai", host="evil:1")
    assert "built-in" in await (await client.get("/providers")).text()


# ── Models page (targets, providers, voices) ──────────────────────────────────

async def test_nav_order_and_providers_redirects_to_models(client):
    await _login(client)
    page = await (await client.get("/models")).text()
    nav = re.search(r"<nav.*?</nav>", page, re.S).group(0)
    labels = re.findall(r"<span class=label>([^<]*)</span>", nav)
    assert labels == ["Overview", "Social", "Models", "Voice", "Tools", "Personas", "Settings"]
    resp = await client.get("/providers", allow_redirects=False)
    assert resp.status == 303 and resp.headers["Location"] == "/models#providers"
    assert "<title>Models" in page and 'id=providers' in page
    edit = await (await client.get("/providers/edit")).text()
    assert 'href="/models" aria-current=page' in edit and 'name=default_model' in edit


async def test_provider_assign_calls_targets_and_validates(client, fresh_targets, monkeypatch):
    calls = []

    async def fake_assign(kind, provider_id):
        calls.append((kind, provider_id))
        return (True, "Assigned!")

    monkeypatch.setattr(fresh_targets, "assign_provider", fake_assign)
    csrf = await _login(client)
    resp = await _post(client, "/models/provider", csrf, kind="image", provider="inherit")
    assert resp.status == 303 and resp.headers["Location"] == "/models?open=image"
    assert calls == [("image", "inherit")]
    assert "Assigned!" in await (await client.get("/models")).text()

    await _post(client, "/models/provider", csrf, kind="nope", provider="inherit")
    await _post(client, "/models/provider", csrf, kind="image", provider="no-such-provider")
    await _post(client, "/models/provider", csrf, kind="chat", provider="inherit")  # chat can't inherit
    await _post(client, "/models/provider", csrf, kind="chat", provider="piper")  # piper is speech only
    assert len(calls) == 1
    resp = await client.post("/models/provider", data={"kind": "image", "provider": "inherit"}, headers=_origin(client))
    assert resp.status == 403 and len(calls) == 1


async def test_speech_provider_sets_backend(client, fresh_targets, monkeypatch):
    from bananabot.audio import audio_state

    calls, backends = [], []

    async def fake_assign(kind, provider_id):
        calls.append((kind, provider_id))
        return (True, "ok")

    monkeypatch.setattr(fresh_targets, "assign_provider", fake_assign)
    monkeypatch.setattr(audio_state, "set_speech_backend", backends.append)
    csrf = await _login(client)
    await _post(client, "/models/provider", csrf, kind="speech", provider="piper")
    assert backends == ["piper"] and calls == []
    await _post(client, "/models/provider", csrf, kind="speech", provider="inherit")
    assert backends == ["piper", "provider"] and calls == [("speech", "inherit")]


def _fake_groups(monkeypatch, current="openai/gpt-4o"):
    from bananabot.models.model_cache import model_cache

    models = ["openai/gpt-4o", "openai/gpt-4o-mini", "anthropic/claude-x", "local-combo"]
    monkeypatch.setattr(model_cache, "get_cached_available_sync", lambda kind="chat", client=None: models)
    monkeypatch.setattr(model_cache, "get_model_groups", lambda kind="chat", client=None: {
        "⭐ Active Model": [current], "openai": ["openai/gpt-4o", "openai/gpt-4o-mini"],
        "anthropic": ["anthropic/claude-x"], "combos / custom": ["local-combo"],
    })


async def test_model_picker_renders_optgroups_and_marks_current(client, fresh_targets, monkeypatch):
    from bananabot.models.model_targets import Binding

    _fake_groups(monkeypatch)
    fresh_targets._bindings["chat"] = Binding("default", "openai/gpt-4o")
    await _login(client)
    page = await (await client.get("/models")).text()
    chat = re.search(r'<select id="model-chat" name=model>.*?</select>', page, re.S).group(0)
    assert '<optgroup label="Loaded">' in chat and '<optgroup label="openai">' in chat
    assert chat.count(" selected>") == 1 and '<option value="openai/gpt-4o" selected>' in chat
    assert "data-model-filter" in page and "<datalist" not in page
    assert 'name=custom_model' in page and "<details class=typed>" in page
    assert '<option value="">Automatic (the server chooses)</option>' in chat


async def test_no_model_chosen_shows_automatic_and_what_the_server_runs(client, fresh_targets, monkeypatch):
    from bananabot.models.model_targets import Binding

    _fake_groups(monkeypatch)
    fresh_targets._bindings["chat"] = Binding("default", "openai/gpt-4o")
    csrf = await _login(client)
    await _post(client, "/models/select", csrf, kind="chat", model="", custom_model="")
    assert fresh_targets["chat"].automatic
    fresh_targets._found["chat"] = ("local-combo", 0.0)
    page = await (await client.get("/models")).text()
    row = re.search(r'<details class=target id="chat".*?</summary>', page, re.S).group(0)
    assert ">Automatic<" in row and "local-combo · " in row
    chat = re.search(r'<select id="model-chat" name=model>.*?</select>', page, re.S).group(0)
    assert '<option value="" selected>Automatic' in chat and chat.count(" selected>") == 1
    assert "Settings for" not in page and "name=temperature" not in page


async def test_empty_catalog_shows_text_input_and_typed_name_wins(client, fresh_targets, monkeypatch):
    from bananabot.models.model_cache import model_cache

    monkeypatch.setattr(model_cache, "get_cached_available_sync", lambda kind="chat", client=None: [])
    csrf = await _login(client)
    page = await (await client.get("/models")).text()
    assert 'id="model-chat"' not in page and "No model list yet" in page
    assert page.count("Blank lets the server choose.") == 3  # chat, images, music

    seen = []

    async def fake_select(kind, model, *, client=None):
        seen.append((kind, model))
        return (True, f"now {model}")

    monkeypatch.setattr(fresh_targets, "select_model", fake_select)
    await _post(client, "/models/select", csrf, kind="chat", model="from/list", custom_model=" typed-name ")
    await _post(client, "/models/select", csrf, kind="chat", model="from/list", custom_model="")
    await _post(client, "/models/select", csrf, kind="chat", model="", custom_model="")
    assert seen == [("chat", "typed-name"), ("chat", "from/list")]


async def test_test_connection_flashes_result(client, fresh_targets, monkeypatch):
    from bananabot.models import model_targets

    async def fake_test(kind):
        return (kind != "music", f"{kind} says hi <b>")

    monkeypatch.setattr(model_targets, "test_target", fake_test)
    csrf = await _login(client)
    await _post(client, "/models/test", csrf, kind="chat")
    page = await (await client.get("/models")).text()
    assert 'class="banner ok"><span role=status>chat says hi &lt;b&gt;' in page
    await _post(client, "/models/test", csrf, kind="music")
    assert 'class="banner err"><span role=alert>music says hi' in await (await client.get("/models")).text()
    await _post(client, "/models/test", csrf, kind="bogus")
    assert "Unknown job" in await (await client.get("/models")).text()


async def test_provider_save_keeps_old_provider_when_save_fails(client, fresh_targets, monkeypatch):
    from bananabot.models import provider_manager
    from bananabot.models.provider_manager import get_provider, save_custom_provider

    save_custom_provider(id="keep_me", name="Keep", engine="openai", host="http://10.0.0.5:1", default_model="m1")
    csrf = await _login(client)

    def boom(**kwargs):
        raise ValueError("disk on fire")

    with monkeypatch.context() as patch:
        patch.setattr(provider_manager, "save_custom_provider", boom)
        resp = await _post(client, "/providers/save", csrf, id="keep_me", editing="1", name="New", engine="openai", host="h:1")
        assert resp.headers["Location"] == "/providers/edit?id=keep_me"
        page = await (await client.get("/providers/edit?id=keep_me")).text()
        assert "disk on fire" in page and 'value="New"' in page
        assert get_provider("keep_me").name == "Keep"
    # default_model: absent keeps, present replaces, blank clears.
    await _post(client, "/providers/save", csrf, id="keep_me", editing="1", name="Keep", engine="openai", host="h:1")
    assert get_provider("keep_me").default_model == "m1"
    await _post(client, "/providers/save", csrf, id="keep_me", editing="1", name="Keep", engine="openai", host="h:1", default_model="m2")
    assert get_provider("keep_me").default_model == "m2"
    await _post(client, "/providers/save", csrf, id="keep_me", editing="1", name="Keep", engine="openai", host="h:1", default_model="")
    assert get_provider("keep_me").default_model is None
    assert (await _post(client, "/providers/delete", csrf, id="keep_me")).headers["Location"] == "/models#providers"


async def test_each_job_is_one_row_and_the_one_just_used_stays_open(client, fresh_targets, monkeypatch):
    from bananabot.models import model_targets

    async def fake_test(kind):
        return (True, "Works at http://x")

    monkeypatch.setattr(model_targets, "test_target", fake_test)
    csrf = await _login(client)

    def opened(page):
        rows = re.findall(r'<details class=target id="(\w+)"( open)?>', page)
        assert [kind for kind, _ in rows] == list(model_targets.TARGET_KINDS)
        return [kind for kind, is_open in rows if is_open]

    assert opened(await (await client.get("/models")).text()) == []
    resp = await _post(client, "/models/test", csrf, kind="image")
    page = await (await client.get(resp.headers["Location"])).text()
    assert opened(page) == ["image"]
    assert ">Works at http://x<" in page
    assert opened(await (await client.get("/models?open=<b>nope")).text()) == []
    assert (await _post(client, "/models/clear", csrf, kind="bogus")).headers["Location"] == "/models"


async def test_models_rows_say_what_serves_each_job(client, fresh_targets, monkeypatch):
    from bananabot.audio import audio_state
    from bananabot.models.model_targets import Binding
    from bananabot.models.provider_manager import save_custom_provider

    save_custom_provider(id="lan_box", name="LAN", engine="openai", host="http://10.0.0.5:1")
    fresh_targets._bindings["music"] = Binding("lan_box", None)
    fresh_targets._bindings["chat"] = Binding("default", "m<1>")
    audio_state.set_speech_backend("piper")
    await _login(client)
    page = await (await client.get("/models")).text()
    rows = dict(re.findall(r'<details class=target id="(\w+)"[^>]*>(<summary.*?</summary>)', page, re.S))
    assert "m&lt;1&gt;" in rows["chat"] and "No model" not in rows["chat"]
    assert ">Automatic<" in rows["image"] and "Same provider as chat" in rows["image"]
    assert "Piper, local voices" in rows["speech"]
    assert ">LAN<" in rows["music"] and page.count("Used for music") == 1


async def test_speech_voice_routes(client, fresh_targets):
    from bananabot.audio import audio_state

    csrf = await _login(client)
    audio_state.set_speech_backend("piper")
    page = await (await client.get("/voice")).text()
    assert 'id=default-voice name=voice' in page and 'href="/models?open=speech"' in page and 'id=provider-voice' not in page
    await _post(client, "/voice/voice", csrf, voice="ryan")
    assert audio_state.get_default_voice() == "ryan"
    await _post(client, "/voice/voice", csrf, voice="not-a-voice")
    assert audio_state.get_default_voice() == "ryan"
    assert "Unknown voice" in await (await client.get("/voice")).text()
    audio_state.set_speech_backend("provider")
    page = await (await client.get("/voice")).text()
    assert 'id=provider-voice' in page and 'id=default-voice' not in page
    await _post(client, "/voice/provider_voice", csrf, voice=" nova ")
    assert audio_state.get_provider_voice() == "nova"
    await _post(client, "/voice/provider_voice", csrf, voice="")
    assert audio_state.get_provider_voice() == audio_state.DEFAULT_PROVIDER_VOICE
    audio_state.set_speech_backend("piper")
    audio_state.set_default_voice("")


# ── Registry parity with the Discord panel ────────────────────────────────────

EXPECTED_SWITCHES = {
    "formatting": ["footer", "mermaid", "math", "table"],
    "traces": ["show_thinking", "show_artifacts", "show_tools"],
    "sandbox": ["sandbox_open"],
    "moderation": ["banter", "bot_replies", "auto_memory", "short_tool_list", "external_web_fallback", "external_chart_fallback"],
    "audio": ["transcription", "voice_replies", "live_transcript"],
}


@pytest.mark.parametrize("group", EXPECTED_SWITCHES)
def test_switch_groups(group):
    switches = registry.switches(group)
    assert [s.key for s in switches] == EXPECTED_SWITCHES[group]
    assert all(s.label and s.description for s in switches)


def test_every_setting_has_a_section_and_an_explanation():
    labels = [s.label for s in registry.SETTINGS_SECTIONS]
    assert labels == ["Context & limits", "Timeouts", "Rate limits", "How replies look", "Banter", "Voice messages",
                      "Voice calls", "Message record"]
    for section in registry.SETTINGS_SECTIONS:
        assert all(k in runtime_settings.SETTINGS for k in section.keys)
    shown = [k for section in registry.SETTINGS_SECTIONS for k in section.keys]
    assert sorted(shown) == sorted(set(runtime_settings.SETTINGS) - {"web_admin_port"})
    assert all(registry.describe_setting(k).help for k in shown)


# ── Web admin settings & server lifecycle ─────────────────────────────────────

def test_bind_host_default(monkeypatch):
    monkeypatch.setattr(web_settings, "_is_container", lambda: True)
    assert web_settings.bind_host() == "0.0.0.0"
    monkeypatch.setattr(web_settings, "_is_container", lambda: False)
    assert web_settings.bind_host() == "127.0.0.1"


def test_web_admin_port_default_and_range():
    assert runtime_settings._DEFAULTS_BY_ATTR["web_admin_port"] == 8090
    assert runtime_settings.set_setting("web_admin_port", "80")
    assert runtime_settings.set_setting("web_admin_port", "70000")


async def test_server_follows_enable_flag_and_port(monkeypatch):
    import socket

    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    monkeypatch.setattr(web_settings, "bind_host", lambda: "127.0.0.1")
    monkeypatch.setattr(web_settings, "port", lambda: port)
    state = {"on": True}
    monkeypatch.setattr(web_settings, "is_enabled", lambda: state["on"])

    server = web.WebAdminServer()
    await server.reconcile()
    try:
        assert server.running
        import aiohttp

        async with aiohttp.ClientSession() as http:
            async with http.get(f"http://127.0.0.1:{port}/login") as resp:
                assert resp.status == 200
        state["on"] = False
        await server.reconcile()
        assert not server.running
        with pytest.raises(aiohttp.ClientConnectionError):
            async with aiohttp.ClientSession() as http:
                await http.get(f"http://127.0.0.1:{port}/login")
    finally:
        await server.stop()


# ── Social page, icons, return_to ─────────────────────────────────────────────

async def test_social_requires_login(client):
    resp = await client.get("/social", allow_redirects=False)
    assert resp.status == 303 and resp.headers["Location"] == "/login"


async def test_social_page_without_client_shows_static_discord_limits(client):
    await _login(client)
    page = await (await client.get("/social")).text()
    assert "Not connected" in page and "Connected as" not in page
    assert "2,000" in page and "25 MB" in page
    assert "offline" in page and "Live replies" in page  # capabilities of the class, no client needed
    assert 'href="/social" aria-current=page' in page and page.count("aria-current=page") == 1
    for key in registry.SOCIAL_SWITCH_KEYS + registry.SOCIAL_SETTING_KEYS:
        assert (f'id="sw-{key}"' in page) or (f'id="setting-{key}"' in page), key
    assert len(re.findall(r'name="?return_to"? value="/social"', page)) == len(registry.SOCIAL_SWITCH_KEYS) + 2  # and the settings card, and Reset


async def test_social_page_lists_what_works_on_the_platform(client, monkeypatch):
    from bananabot.admin.web import e

    await _login(client)
    page = await (await client.get("/social")).text()
    features = re.search(r"<ul class=features>.*?</ul>", page, re.S).group(0)
    labels = re.findall(r"<span class=label>([^<]*)</span>", features)
    assert labels == [e(info.label) for info in registry.CAPABILITY_INFO.values()]
    assert "Not available" not in features and "turned off" not in features and 'href="/tools"' in page
    monkeypatch.setattr("bananabot.tools.families.list_families", lambda families: [])
    page = await (await client.get("/social")).text()
    assert "Its tools are turned off." in page


async def test_each_switch_is_on_one_page_and_overview_keeps_only_lockdown(client):
    await _login(client)
    pages = {path: await (await client.get(path)).text() for path in ("/", "/social", "/voice", "/settings")}
    voice = registry.VOICE_MESSAGE_SWITCH_KEYS + registry.VOICE_CALL_SWITCH_KEYS
    for group in registry.SWITCH_GROUP_TITLES:
        for sw in registry.switches(group):
            home = "/social" if sw.key in registry.SOCIAL_SWITCH_KEYS else "/voice" if sw.key in voice else "/settings"
            assert [p for p, page in pages.items() if f'id="sw-{sw.key}"' in page] == [home], sw.key
    assert 'id="sw-lockdown"' in pages["/"] and "id=thinking-mode" in pages["/settings"]


async def test_repeated_buttons_say_what_they_act_on(client):
    await _login(client)
    for path in ("/settings", "/social", "/models", "/personas"):
        page = await (await client.get(path)).text()
        names = re.findall(r'<button class="btn[^>]*aria-label="([^"]+)"', page)
        assert names and len(names) == len(set(names)), path
        for text in ("Set", "Clear", "Apply", "Use this model", "Test connection"):
            bare = [b for b in re.findall(rf'<button class="btn[^>]*>{text}</button>', page) if "aria-label" not in b]
            assert not [b for b in bare if "value=confirm" not in b], (path, text)


async def test_a_built_in_persona_can_be_copied_not_edited(client):
    from bananabot.knowledge import persona_manager as pm

    await _login(client)
    page = await (await client.get("/personas")).text()
    assert 'href="/personas/edit?from=serious"' in page and 'href="/personas/edit?id=serious"' not in page
    serious = pm.get_persona("serious")
    form = await (await client.get("/personas/edit?from=serious")).text()
    assert f'value="{serious.name} copy"' in form and serious.system_prompt[:40] in form
    assert "name=editing" not in form and "confirm-delete" not in form  # a new one, under an ID of its own


async def test_overview_state_follows_lockdown_platform_and_model(client, fresh_targets, monkeypatch):
    from bananabot.admin.web import overview
    from bananabot.platform import registry as platforms

    assert overview._state()[0] == "Not reachable"
    monkeypatch.setattr(platforms, "adapters", lambda: [object()])
    monkeypatch.setattr(platforms, "is_connected", lambda adapter: True)
    assert overview._state()[0] == "Cannot answer"
    fresh_targets._found["chat"] = ("some-model", 0.0)
    assert overview._state()[0] == "Ready"
    monkeypatch.setattr(registry, "is_locked", lambda: True)
    assert overview._state()[0] == "Locked down"


async def test_live_reports_activity_apart_from_the_reload_key(client, monkeypatch):
    from bananabot.pipeline import generation

    await _login(client)
    before = await (await client.get("/live")).json()
    monkeypatch.setattr(generation, "active_ops", {"a": object()})
    after = await (await client.get("/live")).json()
    assert before["activity"] == "Idle" and after["activity"] == "1 request in progress"
    assert after["key"] == before["key"]  # a busy bot does not keep reloading the page


async def test_unsupported_capability_says_so_and_its_switch_still_posts(client, monkeypatch):
    from dataclasses import replace

    from bananabot.platform import running

    real = running.running_platforms()[0]
    bare = replace(real, capabilities=frozenset(real.capabilities - {"Voice", "Threads"}))
    monkeypatch.setattr("bananabot.platform.running.running_platforms", lambda: [bare])
    csrf = await _login(client)
    page = await (await client.get("/social")).text()
    assert "Not available. Replies are text only." in page
    assert "No connected platform supports this" in page
    page = await (await client.get("/voice")).text()
    assert "No connected platform supports this" in page and 'id="sw-voice_replies"' in page
    resp = await _post(client, "/switch", csrf, key="voice_replies", group="audio", value="on", return_to="/voice")
    assert resp.status == 303 and resp.headers["Location"] == "/voice"


async def test_a_switch_says_which_platforms_it_does_not_reach(client, monkeypatch):
    from dataclasses import replace

    from bananabot.platform import running

    real = running.running_platforms()[0]
    bare = replace(real, name="plain", label="Plain", capabilities=frozenset())
    monkeypatch.setattr("bananabot.platform.running.running_platforms", lambda: [real, bare])
    await _login(client)
    page = await (await client.get("/social")).text() + await (await client.get("/voice")).text()
    assert page.count("Not on Plain.") == 3 and "No connected platform supports this" not in page


def test_what_depends_on_a_platform_is_on_social_or_voice():
    dependent = {sw.key for g in registry.SWITCH_GROUP_TITLES for sw in registry.switches(g) if sw.requires}
    assert dependent <= registry.OWNED_ELSEWHERE
    owners = (registry.SOCIAL_SWITCH_KEYS, registry.VOICE_MESSAGE_SWITCH_KEYS, registry.VOICE_CALL_SWITCH_KEYS,
              registry.SOCIAL_SETTING_KEYS, registry.VOICE_MESSAGE_SETTING_KEYS, registry.VOICE_CALL_SETTING_KEYS)
    assert sum(map(len, owners)) == len(registry.OWNED_ELSEWHERE)  # one owner each


def test_make_switch_rejects_unknown_capability():
    with pytest.raises(ValueError, match="Nope"):
        registry.make_switch("x", "X", "d", lambda: True, lambda v: None, requires=("Nope",))
    sw = registry.make_switch("x", "X", "d", lambda: True, lambda v: None, requires=("Threads",))
    assert sw.requires == frozenset({"Threads"})


def test_families_requiring_is_derived_from_tool_marks():
    from bananabot.tools import TOOL_FAMILIES

    assert "polls" in registry.families_requiring("Polls")
    assert "voice_channel" in registry.families_requiring("VoiceChannels")
    assert {"search"} <= set(registry.families_requiring("History")) & set(registry.families_requiring("Directory"))
    for fam in registry.families_requiring("Polls"):
        assert any("Polls" in tool_metadata(t).requires for t in TOOL_FAMILIES[fam])


async def test_social_page_with_ready_client_escapes_the_bot_name():
    from bananabot.platform import registry as platforms
    from bananabot.platform.discord.adapter import DiscordAdapter

    stub = SimpleNamespace(user=SimpleNamespace(id=1, display_name="<b>Bot</b>", name="x"), is_ready=lambda: True)
    platforms.register(DiscordAdapter(stub))
    try:
        async with TestClient(TestServer(web.create_app())) as c:
            await _login(c)
            page = await (await c.get("/social")).text()
    finally:
        platforms.unregister("discord")
    assert "Connected as &lt;b&gt;Bot&lt;/b&gt;" in page and "<b>Bot</b>" not in page


async def test_switch_return_to_is_allowlisted(client):
    csrf = await _login(client)
    resp = await _post(client, "/switch", csrf, key="banter", value="off", return_to="/social")
    assert resp.status == 303 and resp.headers["Location"] == "/social"
    for bad in ("https://evil.example", "//evil.example", "/social/../x", "/personas", ""):
        resp = await _post(client, "/switch", csrf, key="banter", value="off", return_to=bad)
        assert resp.headers["Location"] == "/", bad
    resp = await _post(client, "/settings", csrf, reset="banter_chance", return_to="/social")
    assert resp.headers["Location"] == "/social"
    resp = await _post(client, "/settings", csrf, reset="banter_chance", return_to="//evil.example")
    assert resp.headers["Location"] == "/settings"


async def test_social_keys_appear_only_on_the_social_page(client):
    await _login(client)
    overview = await (await client.get("/")).text()
    settings = await (await client.get("/settings")).text()
    for key in registry.SOCIAL_SWITCH_KEYS:
        assert f'id="sw-{key}"' not in overview
    for key in registry.SOCIAL_SETTING_KEYS:
        assert f'id="setting-{key}"' not in settings
    assert 'id="setting-max_tool_calls"' in settings
    assert "Message record" not in settings  # its section is now empty and skipped


async def test_no_icon_font_no_online_chip_no_emoji_chrome(client, fresh_targets):
    await _login(client)
    pages = await _all_pages(client)
    for path, page in pages.items():
        assert "Material+Symbols" not in page and "material-symbols" not in page, path
        assert "Online" not in page, path
        assert "<svg class=icon" in page
    overview = pages["/"]
    assert "📝" not in pages["/settings"] and "🍌" not in overview and "Footer" in pages["/settings"]
    assert "Lockdown" not in re.search(r"<header.*?</header>", overview, re.S).group(0)
    try:
        registry.set_thinking_mode(registry.thinking_mode())
        csrf = await _login(client)
        await _post(client, "/lockdown", csrf, value="on")
        header = re.search(r"<header.*?</header>", await (await client.get("/")).text(), re.S).group(0)
        assert 'class="chip error"' in header and "Lockdown" in header
    finally:
        registry.lift_lockdown()


async def test_no_duplicated_headings_or_emoji_avatars(client, fresh_targets):
    await _login(client)
    pages = await _all_pages(client)
    assert "<h2>Personas</h2>" not in pages["/personas"] and "<h2>Providers</h2>" not in pages["/providers"]
    assert "<h2>Lockdown</h2>" not in pages["/"] and "<h2>Thinking</h2>" not in pages["/"]
    assert "<h2>Connections</h2>" in pages["/"] and "<h2>Services</h2>" in pages["/"]
    for path in ("/personas/edit", "/personas/edit?id=pg1", "/providers/edit", "/providers/edit?id=pg_box"):
        assert "<h2>" not in pages[path], path
    assert pages["/personas"].count("class=label>Pg<") == 1  # name once; the emoji is not repeated
    assert "💬" not in pages["/models"] and "<h2 class=with-icon>" in pages["/models"]


async def test_native_controls_and_reserved_space(client, fresh_targets):
    await _login(client)
    pages = await _all_pages(client)
    for path, page in pages.items():
        assert "data-md" not in page and "md-outlined" not in page, path
    assert "<search class=search data-filter-box>" in pages["/settings"]
    assert re.search(r"<search[^>]* hidden", pages["/settings"]) is None
    edit = pages["/personas/edit?id=pg1"]
    assert re.search(r'<div class=counter id=counter-system_prompt data-counter-for=f-system_prompt[^>]*>Up to 20,000', edit)
    assert 'aria-describedby="counter-system_prompt"' in edit


def test_icon_helper_never_crashes_and_every_used_icon_exists():
    assert "<svg class=icon" in web._icon("definitely-not-an-icon")
    from bananabot.admin.icons import ICON

    used = {i for _, _, i in web._NAV} | set(web._SWITCH_ICONS.values()) | set(web._KIND_ICONS.values())
    used |= {"lock", "add", "cloud", "theater_comedy", "forum", "smart_toy", "psychology", "build", "dns", "toggle_on"}
    assert used <= set(ICON)


def test_plain_label_strips_leading_symbols():
    assert web._plain("📝 Footer") == "Footer"
    assert web._plain("🗣️ Spoken replies") == "Spoken replies"
    assert web._plain("Footer") == "Footer"


# ── Tools & MCP, diagnostics ──────────────────────────────────────────────────

@pytest.fixture
def mcp(monkeypatch):
    from bananabot.mcp_servers import mcp_client

    mgr = mcp_client.mcp_manager
    monkeypatch.setattr(mgr, "configs", {})
    monkeypatch.setattr(mgr, "sessions", {})
    monkeypatch.setattr(mgr, "tool_map", {})
    monkeypatch.setattr(mgr, "last_errors", {})
    monkeypatch.setattr(mgr, "needs_sign_in", set())
    state = SimpleNamespace(ok=True)

    async def connect(name, cfg):
        mgr.configs[name] = cfg
        if state.ok:
            mgr.sessions[name] = object()
        else:
            mgr.last_errors[name] = "Connection refused"

    monkeypatch.setattr(mgr, "connect_to_server", connect)
    return SimpleNamespace(mgr=mgr, state=state)


def _stored(name):
    return persisted_state.load_dict("mcp_servers")[name]


async def _flash_text(client, path="/tools"):
    return await (await client.get(path)).text()


async def test_mcp_add_command_server(client, mcp):
    csrf = await _login(client)
    resp = await _post(client, "/tools/mcp/save", csrf, name="sqlite", transport="command", command="npx",
                       args="-y\n@mcp/server sqlite\n", env="TOKEN=abc123\nOTHER=x", admin_only="1")
    assert resp.status == 303 and resp.headers["Location"] == "/tools"
    assert _stored("sqlite") == {"command": "npx", "args": ["-y", "@mcp/server sqlite"],
                                 "env": {"TOKEN": "abc123", "OTHER": "x"}, "url": None, "headers": {}, "adminOnly": True}
    page = await _flash_text(client)
    assert "Saved sqlite and connected" in page and "admin-only" in page and "stdio" in page
    assert "npx -y @mcp/server sqlite" in page
    assert "abc123" not in page


async def test_mcp_add_url_server_and_connect_failure(client, mcp):
    csrf = await _login(client)
    mcp.state.ok = False
    await _post(client, "/tools/mcp/save", csrf, name="remote", transport="url",
                url="https://user:pw@mcp.example/api?key=SECRETQ", headers="Authorization: Bearer tok123")
    stored = _stored("remote")
    assert stored["url"].startswith("https://user:pw@mcp.example/api") and stored["command"] is None
    assert stored["headers"] == {"Authorization": "Bearer tok123"} and stored["env"] == {}
    page = await _flash_text(client)
    assert "Saved remote, but could not connect: Connection refused" in page and "not connected" in page
    for secret in ("tok123", "SECRETQ", "user:pw", "pw@"):
        assert secret not in page
    assert "https://mcp.example/api?…" in page


async def test_mcp_edit_keeps_secrets_when_blank_and_never_renders_them(client, mcp):
    csrf = await _login(client)
    await _post(client, "/tools/mcp/save", csrf, name="srv", transport="url",
                url="https://m.example/mcp?k=QSECRET", headers="X-Api-Key: HDRSECRET")
    edit = await (await client.get("/tools/mcp/edit?name=srv")).text()
    assert "X-Api-Key" in edit and "HDRSECRET" not in edit and "QSECRET" not in edit
    assert "name=editing value=1" in edit and "<code>srv</code>" in edit
    # Blank secrets and the unchanged display URL keep the stored values.
    await _post(client, "/tools/mcp/save", csrf, name="srv", editing="1", transport="url",
                url="https://m.example/mcp?…", headers="")
    stored = _stored("srv")
    assert stored["headers"] == {"X-Api-Key": "HDRSECRET"} and stored["url"] == "https://m.example/mcp?k=QSECRET"
    # New keys merge in; "remove all" clears.
    await _post(client, "/tools/mcp/save", csrf, name="srv", editing="1", transport="url",
                url="https://m.example/mcp", headers="Other=1")
    assert _stored("srv")["headers"] == {"X-Api-Key": "HDRSECRET", "Other": "1"}
    await _post(client, "/tools/mcp/save", csrf, name="srv", editing="1", transport="url",
                url="https://m.example/mcp", clear_headers="1")
    assert _stored("srv")["headers"] == {}


async def test_mcp_new_server_cannot_overwrite_existing(client, mcp):
    csrf = await _login(client)
    await _post(client, "/tools/mcp/save", csrf, name="srv", transport="command", command="a", env="K=v")
    await _post(client, "/tools/mcp/save", csrf, name="srv", transport="command", command="b")
    assert _stored("srv")["command"] == "a"
    page = await _flash_text(client, "/tools/mcp/edit")
    assert "already exists" in page and "aria-invalid=true" in page and 'value="b"' in page


@pytest.mark.parametrize("fields", [
    {"name": "bad name!", "transport": "command", "command": "x"},
    {"name": "ok", "transport": "command", "command": ""},
    {"name": "ok", "transport": "command", "command": "http://x.example"},
    {"name": "ok", "transport": "url", "url": "ftp://x.example"},
    {"name": "ok", "transport": "command", "command": "x", "env": "no separator SECRETLINE"},
    {"name": "ok", "transport": "command", "command": "x", "env": "1BAD=v"},
])
async def test_mcp_validation_errors_save_nothing(client, mcp, fields):
    csrf = await _login(client)
    resp = await _post(client, "/tools/mcp/save", csrf, **fields)
    assert resp.status == 303
    assert persisted_state.load_dict("mcp_servers") == {}
    page = await _flash_text(client)
    assert 'class="banner err"' in page and "SECRETLINE" not in page


async def test_mcp_delete_and_unknown(client, mcp):
    csrf = await _login(client)
    await _post(client, "/tools/mcp/save", csrf, name="gone", transport="command", command="x")
    page = await _flash_text(client, "/tools/mcp/edit?name=gone")
    assert 'data-confirm="confirm-delete"' in page and '<dialog id="confirm-delete"' in page
    await _post(client, "/tools/mcp/delete", csrf, name="nope")
    assert "Unknown MCP server" in await _flash_text(client)
    await _post(client, "/tools/mcp/delete", csrf, name="gone")
    assert "gone" not in persisted_state.load_dict("mcp_servers") and "gone" not in mcp.mgr.configs
    assert "Deleted gone" in await _flash_text(client)


async def test_mcp_routes_require_csrf(client, mcp):
    await _login(client)
    for path, fields in [("/tools/mcp/save", {"name": "x", "transport": "command", "command": "c"}),
                         ("/tools/mcp/delete", {"name": "x"}), ("/tools/voice", {}), ("/tools/families", {}), ("/tools/proxies", {"proxies": ""}),
                         ("/tools/music", {"choice": "local"}), ("/abort", {}),
                         ("/leave_voice", {}), ("/settings/workers", {})]:
        resp = await client.post(path, data=fields, headers=_origin(client), allow_redirects=False)
        assert resp.status == 403, path
    assert persisted_state.load_dict("mcp_servers") == {}


async def test_mcp_edit_unknown_server_redirects(client, mcp):
    await _login(client)
    resp = await client.get("/tools/mcp/edit?name=zzz", allow_redirects=False)
    assert resp.status == 303 and resp.headers["Location"] == "/tools"
    assert 'name=name' in await (await client.get("/tools/mcp/edit")).text()


async def test_a_tool_group_is_switched_for_chat_and_for_calls(client, mcp):
    from bananabot.tools import TOOL_FAMILIES
    from bananabot.tools.families import is_family_enabled, set_family_enabled, set_voice_families, voice_families

    before = voice_families()
    csrf = await _login(client)
    page = await _flash_text(client)
    for name in TOOL_FAMILIES:
        assert page.count(f'id="chat-{name}"') == 1 and page.count(f'id="voice-{name}"') == 1, name
    try:
        resp = await _post(client, "/tools/family", csrf, name="polls", where="voice", value="on")
        assert resp.status == 303 and resp.headers["Location"] == "/tools"
        assert voice_families() == before | {"polls"} and is_family_enabled("polls")
        assert "Polls turned on in voice calls." in await _flash_text(client)
        await _post(client, "/tools/family", csrf, name="polls", where="chat", value="off")
        assert not is_family_enabled("polls") and "polls" in voice_families()  # the choice for calls is kept
        page = await _flash_text(client)
        assert "Polls turned off." in page
        assert re.search(r'id="voice-polls" role=switch aria-checked=false aria-label="Voice: Polls" disabled', page)
        for bad in ({"name": "bogus", "where": "chat"}, {"name": "polls", "where": "moon"}):
            await _post(client, "/tools/family", csrf, value="on", **bad)
            assert "Unknown tool group." in await _flash_text(client)
    finally:
        set_family_enabled("polls", True)
        set_voice_families(before)


async def test_a_tool_group_says_where_it_cannot_work(client, mcp, monkeypatch):
    from dataclasses import replace

    from bananabot.platform import running

    real = running.running_platforms()[0]
    bare = replace(real, name="plain", label="Plain", capabilities=frozenset())
    monkeypatch.setattr("bananabot.platform.running.running_platforms", lambda: [real, bare])
    await _login(client)
    page = await _flash_text(client)
    assert "Creates a poll. Not on Plain" in page and "Calculates exactly</p>" in page


async def test_proxies_save_error_and_masking(client, mcp):
    from bananabot.network.outbound_proxy import proxies

    csrf = await _login(client)
    await _post(client, "/settings/proxies", csrf, proxies="not a proxy")
    page = await _flash_text(client, "/settings")
    assert "Not a proxy URL" in page and proxies() == []
    await _post(client, "/settings/proxies", csrf, proxies="http://bob:hunter2@proxy.example:8080\nsocks5://10.0.0.2:1080")
    assert proxies() == ["http://bob:hunter2@proxy.example:8080", "socks5://10.0.0.2:1080"]
    page = await _flash_text(client, "/settings")
    assert "hunter2" not in page and "http://bob:***@proxy.example:8080" in page
    # Re-saving the masked text keeps the real password; an unknown masked line is refused.
    await _post(client, "/settings/proxies", csrf, proxies="http://bob:***@proxy.example:8080")
    assert proxies() == ["http://bob:hunter2@proxy.example:8080"]
    await _post(client, "/settings/proxies", csrf, proxies="http://eve:***@other.example:8080")
    assert proxies() == ["http://bob:hunter2@proxy.example:8080"]
    assert "masked password" in await _flash_text(client, "/settings")
    await _post(client, "/settings/proxies", csrf, proxies="")
    assert proxies() == []


async def test_music_library_choices(client, mcp):
    from bananabot.settings.config import DEFAULT_MUSIC_MANIFEST_URL
    from bananabot.tools.music_tools import LOCAL, get_music_library

    csrf = await _login(client)
    await _post(client, "/tools/music", csrf, choice="local")
    assert get_music_library() == LOCAL
    assert '<option value="local" selected>' in await _flash_text(client)
    await _post(client, "/tools/music", csrf, choice="custom", music_url="https://x.example/m.json")
    assert get_music_library() == "https://x.example/m.json"
    page = await _flash_text(client)
    assert '<option value="custom" selected>' in page and 'value="https://x.example/m.json"' in page
    await _post(client, "/tools/music", csrf, choice="custom", music_url="ftp://bad")
    assert get_music_library() == "https://x.example/m.json" and "http(s) URL" in await _flash_text(client)
    await _post(client, "/tools/music", csrf, choice="custom", music_url="")
    assert "Enter the address of the list" in await _flash_text(client)
    await _post(client, "/tools/music", csrf, choice="default")
    assert get_music_library() == DEFAULT_MUSIC_MANIFEST_URL


@pytest.fixture
def workers(monkeypatch):
    from bananabot.workers import services

    async def reachable(key):
        return key != "ocr"

    monkeypatch.setattr(services, "is_reachable", reachable)


class FakeHost:
    """A host with no chat platform behind it: the admin app must not need one."""

    def __init__(self, start_time=None, latency=None, left=0):
        self.start_time, self._latency, self._left = start_time, latency, left
        self.left_voice = self.restarts = 0
        self.supervised = False

    def llm_client(self):
        return None

    def platforms(self):
        from bananabot.platform.running import running_platforms

        return running_platforms()

    def latency(self):
        return self._latency

    def voice_sessions(self):
        return []

    def can_restart(self):
        return self.supervised

    def restart(self):
        self.restarts += 1

    async def leave_all_voice(self):
        self.left_voice += 1
        return self._left


async def test_diagnostics_with_fake_bot(workers, monkeypatch):
    from bananabot.pipeline import generation

    monkeypatch.setattr(generation, "active_ops", {"c1": object(), "c2": object()})
    host = FakeHost(start_time=__import__("time").time() - 3700, latency=0.0421)
    async with TestClient(TestServer(web.create_app(host))) as c:
        await _login(c)
        page = await (await c.get("/")).text()
        settings = await (await c.get("/settings")).text()
    assert "1h 1m" in page and "42 ms" in page and "2 requests in progress" in page
    assert "OCR worker" in page and "http://ocr:8000" in page
    assert page.count(">unreachable<") == 1 and page.count(">reachable<") == 3
    assert 'data-confirm="confirm-abort"' in page and "Leave all voice channels" not in page  # not in a call
    assert 'name=worker_ocr value="http://ocr:8000"' in settings


async def test_diagnostics_with_unready_bot(workers):
    host = FakeHost(start_time=None, latency=float("nan"))
    async with TestClient(TestServer(web.create_app(host))) as c:
        await _login(c)
        resp = await c.get("/")
        page = await resp.text()
    assert resp.status == 200 and "Not reachable" in page and "latency" not in page and "Up " not in page


async def test_diagnostics_is_capped_when_a_worker_hangs(monkeypatch):
    import asyncio
    import time

    from bananabot.workers import services
    from bananabot.admin.web import overview as overview_module

    async def hang(key):
        await asyncio.sleep(30)

    monkeypatch.setattr(services, "is_reachable", hang)
    monkeypatch.setattr(overview_module, "REACHABILITY_BUDGET_SECONDS", 0.2)
    async with TestClient(TestServer(web.create_app())) as c:
        await _login(c)
        start = time.monotonic()
        page = await (await c.get("/")).text()
    assert time.monotonic() - start < 3 and page.count(">no answer<") == len(services.SERVICES)


async def test_abort_all_cancels_each_operation(client, monkeypatch):
    from bananabot.pipeline import generation

    calls = []

    async def fake_cancel(key, by_id, by_name):
        calls.append(key)
        return True

    monkeypatch.setattr(generation, "active_ops", {"a": object(), "b": object()})
    monkeypatch.setattr(generation, "cancel_active_op", fake_cancel)
    csrf = await _login(client)
    resp = await _post(client, "/abort", csrf)
    assert resp.status == 303 and resp.headers["Location"] == "/"
    assert calls == ["a", "b"] and "Cancelled 2 operation(s)" in await _flash_text(client, "/")


async def test_leave_all_voice_goes_through_the_host():
    host = FakeHost(left=3)
    async with TestClient(TestServer(web.create_app(host))) as c:
        csrf = await _login(c)
        await _post(c, "/leave_voice", csrf)
        page = await (await c.get("/settings")).text()
    assert host.left_voice == 1 and "Left 3 voice channel(s)" in page


async def test_admin_app_works_with_no_platform_and_no_discord(monkeypatch):
    """A fake host with nothing registered: every page renders."""
    async with TestClient(TestServer(web.create_app(FakeHost()))) as c:
        await _login(c)
        for path in ("/", "/social", "/settings", "/models", "/voice", "/tools", "/personas"):
            resp = await c.get(path)
            assert resp.status == 200, path


async def test_worker_urls_set_and_clear(client, workers):
    from bananabot.workers import services

    csrf = await _login(client)
    await _post(client, "/settings/workers", csrf, worker_ocr="http://10.0.0.9:9000/", worker_browser="ws://b:1/",
                worker_piper=services.SERVICES["piper"].default)
    assert services.get_service_url("ocr") == "http://10.0.0.9:9000"
    assert services.get_service_url("browser") == "ws://b:1/" and services.is_default("piper")
    assert "Worker addresses saved" in await _flash_text(client, "/settings")
    await _post(client, "/settings/workers", csrf, worker_ocr="", worker_browser="http://wrong", worker_piper="")
    assert services.is_default("ocr")  # blank restored the default
    assert services.get_service_url("browser") == "ws://b:1/"  # the bad one was refused
    assert "must be a ws://" in await _flash_text(client, "/settings")


async def test_new_pages_and_icons_are_covered(client, mcp):
    from bananabot.admin.icons import ICON

    await _login(client)
    await _post(client, "/tools/mcp/save", await _csrf_of(client), name="p", transport="command", command="x")
    page = await (await client.get("/tools/mcp/edit?name=p")).text()
    assert "<script>" not in page and not re.search(r"\son\w+\s*=", page)
    assert {"edit", "delete", "monitoring", "dangerous", "volume_off"} <= set(ICON)


async def _csrf_of(client):
    return re.search(r'name=csrf value="([^"]+)"', await (await client.get("/")).text()).group(1)


# ── Refused forms keep what was typed ─────────────────────────────────────────

async def _refused(client, csrf, path, form, **fields):
    """Post `fields`; the page the admin lands on, which must be `form`."""
    resp = await _post(client, path, csrf, **fields)
    assert resp.status == 303 and resp.headers["Location"] == form
    return await (await client.get(form)).text()


async def test_a_refused_persona_comes_back_with_its_text(client):
    from bananabot.knowledge import persona_manager as pm

    csrf = await _login(client)
    page = await _refused(client, csrf, "/personas/save", "/personas/edit",
                          id="draft_1", name=" ", description="mine <3", system_prompt="a long prompt")
    assert "a long prompt</textarea>" in page and 'value="mine &lt;3"' in page and 'value="draft_1"' in page
    assert re.search(r'id="f-name" name=name value=" " aria-describedby="f-name-error" aria-invalid=true autofocus', page)
    assert '<p class=field-error id="f-name-error">Enter a name.</p>' in page and "Not saved." in page
    assert pm.get_persona("draft_1") is None
    # Shown once: the next visit is a fresh form.
    assert "a long prompt" not in await (await client.get("/personas/edit")).text()


async def test_a_new_persona_or_provider_cannot_replace_one_with_its_id(client, fresh_targets):
    from bananabot.knowledge import persona_manager as pm
    from bananabot.models.provider_manager import get_provider, save_custom_provider

    pm.save_custom_persona("taken", "Old", "d", "old prompt", "🎭")
    save_custom_provider(id="taken", name="Old", engine="openai", host="http://10.0.0.5:1")
    csrf = await _login(client)
    page = await _refused(client, csrf, "/personas/save", "/personas/edit", id="taken", name="New", system_prompt="new")
    assert "already exists" in page and pm.get_persona("taken").system_prompt == "old prompt"
    page = await _refused(client, csrf, "/providers/save", "/providers/edit", id="taken", name="New", engine="openai", host="h:1")
    assert "already exists" in page and get_provider("taken").name == "Old"
    await _post(client, "/personas/save", csrf, id="taken", editing="1", name="Old", system_prompt="newer")
    assert pm.get_persona("taken").system_prompt == "newer"


async def test_a_refused_provider_says_which_field_and_never_returns_the_key(client, fresh_targets):
    from bananabot.models.provider_manager import get_provider

    csrf = await _login(client)
    page = await _refused(client, csrf, "/providers/save", "/providers/edit",
                          id="box", name="Box", engine="ollama", host="not a url", api_key="sk-typed-once")
    assert 'value="not a url"' in page and 'id="f-host-error">Enter an address like' in page
    assert '<option value="ollama" selected>' in page and "Enter the key again" in page
    assert "sk-typed-once" not in page and get_provider("box") is None


async def test_a_refused_mcp_server_and_setting_say_which_field(client, mcp):
    csrf = await _login(client)
    page = await _refused(client, csrf, "/tools/mcp/save", "/tools/mcp/edit",
                          name="srv", transport="command", command="npx", args="-y\nthing", env="broken line")
    assert 'id="f-env-error"' in page and "-y\nthing</textarea>" in page and "broken line</textarea>" in page
    page = await _refused(client, csrf, "/settings", "/settings",
                          **{"setting-rate_limit_requests": "-5", "setting-tool_timeout_seconds": "77"})
    assert 'id="setting-rate_limit_requests-error"' in page and 'value="-5"' in page
    assert runtime_settings.current("tool_timeout_seconds") == 77  # the valid field is saved
    assert "Saved: Tool timeout" in page and "data-filter-fold>" in page
    page = await _refused(client, csrf, "/settings/proxies", "/settings", proxies="nope")
    assert "data-filter-fold open>" in page and "nope</textarea>" in page


async def test_a_draft_is_only_for_the_page_of_its_form(client):
    csrf = await _login(client)
    await _post(client, "/personas/save", csrf, id="other", name="", system_prompt="kept nowhere")
    assert "aria-invalid" not in await (await client.get("/settings")).text()
    assert "kept nowhere" not in await (await client.get("/personas/edit")).text()


async def test_the_account_form_says_what_happened(client):
    csrf = await _login(client)
    page = await _refused(client, csrf, "/account", "/account", name="Someone", password="wrong", new_password="")
    assert 'value="Someone"' in page and 'id="f-password-error">The current password is wrong.' in page
    resp = await _post(client, "/account", csrf, name="Someone", password=TOKEN, new_password="")
    assert resp.status == 303 and "Name saved." in await (await client.get("/account")).text()


# ── Voice page, tool groups, restart ──────────────────────────────────────────

async def test_personas_in_chat_and_in_calls_are_chosen_together(client):
    from bananabot.knowledge import persona_manager as pm

    csrf = await _login(client)
    try:
        await _post(client, "/personas/use", csrf, chat="rizzbot", calls="serious")
        assert (pm.get_global_default_persona_id(), pm.get_voice_persona_id()) == ("rizzbot", "serious")
        page = await (await client.get("/personas")).text()
        assert '<option value="rizzbot" selected>' in page and '<option value="serious" selected>' in page
        assert page.count(">in chat<") == page.count(">in calls<") == 1
        voice = await (await client.get("/voice")).text()
        assert pm.get_persona("serious").name in voice and "persona-calls" not in voice  # shown there, changed here
        # Neither is saved when one of them is unknown.
        await _post(client, "/personas/use", csrf, chat="default", calls="no-such")
        await _post(client, "/personas/use", csrf, chat="no-such", calls="default")
        assert (pm.get_global_default_persona_id(), pm.get_voice_persona_id()) == ("rizzbot", "serious")
    finally:
        await _post(client, "/personas/use", csrf, chat="default", calls="")
    assert (pm.get_global_default_persona_id(), pm.get_voice_persona_id()) == ("default", None)


def test_every_tool_group_is_described():
    from bananabot.tools import TOOL_FAMILIES
    from bananabot.tools.families import FAMILY_TEXT

    assert set(FAMILY_TEXT) == set(TOOL_FAMILIES)
    assert len({text.label for text in FAMILY_TEXT.values()}) == len(FAMILY_TEXT)


async def test_restart_is_offered_only_where_something_starts_the_bot_again():
    host = FakeHost()
    async with TestClient(TestServer(web.create_app(host))) as c:
        csrf = await _login(c)
        assert 'action="/restart"' not in await (await c.get("/")).text()
        assert (await _post(c, "/restart", csrf)).status == 303 and host.restarts == 0
        host.supervised = True
        for path in ("/", "/social"):
            page = await (await c.get(path)).text()
            assert 'action="/restart" data-confirm="confirm-restart"' in page and '<dialog id="confirm-restart"' in page
        resp = await _post(c, "/restart", csrf)
        assert resp.status == 200 and "data-restarting" in await resp.text() and host.restarts == 1
        assert (await _post(c, "/restart", "wrong")).status == 403 and host.restarts == 1


async def test_host_restart_ends_the_process_the_way_docker_does(monkeypatch):
    import asyncio
    import signal

    from bananabot.admin.web import host as host_module

    sent = []
    monkeypatch.setattr(host_module, "RESTART_DELAY_SECONDS", 0)
    monkeypatch.setattr(host_module.os, "kill", lambda pid, sig: sent.append((pid, sig)))
    host_module.AdminHost().restart()
    assert sent == []  # the answer goes out first
    await asyncio.sleep(0.02)
    assert sent == [(host_module.os.getpid(), signal.SIGTERM)]


# ── Skills ────────────────────────────────────────────────────────────────────

async def test_skills_card_add_edit_switch_and_delete(client):
    from bananabot.knowledge import skills

    csrf = await _login(client)
    assert "None added yet." in await (await client.get("/tools")).text()
    assert 'action="/tools/skill/save"' in await (await client.get("/tools/skill/edit")).text()

    fields = {"name": "recap", "description": "<script>x</script>", "instructions": "a\r\n</textarea><b>"}
    assert (await _post(client, "/tools/skill/save", csrf, **fields)).headers["Location"] == "/tools"
    assert skills.get_skill("recap").instructions == "a\n</textarea><b>"
    for path in ("/tools", "/tools/skill/edit?name=recap"):
        page = await (await client.get(path)).text()
        assert "<script>x" not in page and "&lt;script&gt;x" in page and "</textarea><b>" not in page

    await _post(client, "/tools/skill", csrf, name="recap", value="off")
    assert not skills.get_skill("recap").enabled
    await _post(client, "/tools/skill/save", csrf, editing="1", name="recap", description="d", instructions="new")
    assert skills.get_skill("recap") == skills.Skill("recap", "d", "new", False)

    for path, extra in (("/tools/skill", {"value": "on"}), ("/tools/skill/save", fields), ("/tools/skill/delete", {})):
        assert (await _post(client, path, "wrong", **{"name": "recap", **extra})).status == 403
    page = await (await client.get("/tools/skill/edit?name=recap")).text()
    assert 'data-confirm="confirm-delete"' in page and '<dialog id="confirm-delete"' in page
    await _post(client, "/tools/skill/delete", csrf, name="recap")
    assert skills.list_skills() == []


async def test_skills_refused_form_keeps_what_was_typed(client, monkeypatch):
    from bananabot.knowledge import skills

    csrf = await _login(client)
    typed = {"name": "help", "description": "Mine", "instructions": "Long text"}
    resp = await _post(client, "/tools/skill/save", csrf, **typed)
    assert resp.headers["Location"] == "/tools/skill/edit"
    page = await (await client.get("/tools/skill/edit")).text()
    assert "!help is a command of the bot" in page and "Long text" in page and 'value="Mine"' in page

    def fail(*_a, **_k):
        raise SaveFailed("Disk is full.")

    monkeypatch.setattr(skills, "modify_checked", fail)
    await _post(client, "/tools/skill/save", csrf, **{**typed, "name": "recap"})
    page = await (await client.get("/tools/skill/edit")).text()
    assert "Disk is full." in page and "Long text" in page
    await _post(client, "/tools/skill/delete", csrf, name="recap")
    assert "Disk is full." in await (await client.get("/tools")).text()
