"""Persisted admins, enabled platforms and platform credentials: the catalogue
(platform/catalog.py), permissions, and their web admin forms."""
from __future__ import annotations

import re
from types import SimpleNamespace

import pytest
from aiohttp.test_utils import TestClient, TestServer

from bananabot import bootstrap, permissions, persisted_state
from bananabot.admin import web, web_settings
from bananabot.config import config
from bananabot.platform import catalog, registry
from bananabot.platform.adapter import AdapterNeedsSetup
from bananabot.platform.catalog import CredentialSpec, PlatformSpec

TOKEN = "test-token-0123456789-abcdefghijklmnopqrstuvwxyz"
SECRET = "SECRET-bot-token-abc123.xyz"


@pytest.fixture(autouse=True)
def isolated(tmp_path, monkeypatch):
    monkeypatch.setenv("CONFIG_PATH", str(tmp_path / "config.json"))
    monkeypatch.delenv("DISCORD_TOKEN", raising=False)
    persisted_state.save_str("web_admin_token", TOKEN)
    web_settings.reset_cache()
    monkeypatch.setattr(config, "admin_user_id", None, raising=False)
    yield


@pytest.fixture
def telegram(monkeypatch):
    spec = PlatformSpec("telegram", "Telegram", lambda: None, (CredentialSpec("token", "Bot token"),))
    monkeypatch.setitem(catalog.specs(), "telegram", spec)
    return spec


# ── Admins ────────────────────────────────────────────────────────────────────

def test_no_admins_by_default():
    assert permissions.effective_admins() == set()
    assert not permissions.is_admin(1) and not permissions.is_admin("discord:1")


def test_the_legacy_admin_still_counts_and_cannot_be_removed(monkeypatch):
    monkeypatch.setattr(config, "admin_user_id", 4242, raising=False)
    assert permissions.effective_admins() == {"discord:4242"}
    assert permissions.is_admin(4242) and permissions.is_admin("discord:4242")
    assert not permissions.is_admin(4243)
    with pytest.raises(ValueError, match="legacy"):
        permissions.remove_admin("discord:4242")
    with pytest.raises(ValueError, match="already an admin"):
        permissions.add_admin("discord:4242")


def test_add_remove_and_non_discord_admin(telegram):
    assert permissions.add_admin("  Telegram:456 ") == "telegram:456"
    permissions.add_admin("discord:123")
    assert permissions.effective_admins() == {"telegram:456", "discord:123"}
    assert permissions.is_admin("telegram:456") and permissions.is_admin("TELEGRAM:456")
    assert permissions.is_admin(123) and permissions.is_admin("discord:123")
    assert not permissions.is_admin("telegram:123") and not permissions.is_admin("456")
    with pytest.raises(ValueError, match="already"):
        permissions.add_admin("telegram:456")
    permissions.remove_admin("telegram:456")
    assert not permissions.is_admin("telegram:456")
    with pytest.raises(ValueError, match="not an admin"):
        permissions.remove_admin("telegram:456")


@pytest.mark.parametrize("bad", ["", "123", ":123", "discord:", "discord: ", "dis cord:1", "discord:1 2", "a/b:1", None])
def test_admin_ids_are_validated(bad, telegram):
    with pytest.raises(ValueError):
        permissions.add_admin(bad)
    assert permissions.persisted_admins() == []


def test_admin_add_needs_a_known_platform_and_normalizes_discord_ids():
    with pytest.raises(ValueError, match="Unknown platform 'nope'"):
        permissions.add_admin("nope:1")
    with pytest.raises(ValueError, match="number"):
        permissions.add_admin("discord:abc")
    with pytest.raises(ValueError, match="number"):
        permissions.add_admin("discord:12x")
    assert permissions.add_admin("discord:00123") == "discord:123"
    assert permissions.is_admin("discord:000123") and permissions.is_admin(123)


def test_stored_admins_of_an_unknown_platform_are_kept():
    persisted_state.save_disabled_set("admin_ids", {"gone:7"})
    assert permissions.persisted_admins() == ["gone:7"]
    assert permissions.is_admin("gone:7")


def test_is_admin_does_not_reparse_the_file_each_call(monkeypatch):
    permissions.add_admin("discord:5")
    parses = []
    real = persisted_state._load_all
    monkeypatch.setattr(persisted_state, "_load_all", lambda: parses.append(1) or real())
    for _ in range(20):
        assert permissions.is_admin(5)
    assert len(parses) <= 1
    # A change made elsewhere (another process, the page) still applies.
    permissions.remove_admin("discord:5")
    assert not permissions.is_admin(5)


def test_a_failed_save_is_reported_not_swallowed(monkeypatch, telegram):
    persisted_state.save_disabled_set("admin_ids", {"telegram:2"})
    monkeypatch.setattr(persisted_state, "_write_atomic", lambda path, data: None)  # the write is lost
    for call in (
        lambda: permissions.add_admin("telegram:1"),
        lambda: catalog.set_credential("discord", "token", SECRET),
        lambda: catalog.clear_credential("discord", "token"),
        lambda: catalog.set_platform_enabled("discord", True),
    ):
        with pytest.raises(persisted_state.SaveFailed):
            call()
    with pytest.raises(persisted_state.SaveFailed):
        permissions.remove_admin("telegram:2")


def test_invalid_legacy_admin_is_reported(monkeypatch):
    monkeypatch.setenv("ADMIN_USER_ID", "abc")
    assert permissions.invalid_legacy_admin() == "abc"
    monkeypatch.setattr(config, "admin_user_id", 12, raising=False)
    assert permissions.invalid_legacy_admin() == ""


def test_invalid_persisted_entries_are_skipped():
    persisted_state.save_disabled_set("admin_ids", {"discord:1", "nonsense", ":x"})
    assert permissions.persisted_admins() == ["discord:1"]


def test_legacy_admin_env_is_optional(monkeypatch):
    from bananabot import config as config_module

    monkeypatch.delenv("ADMIN_USER_ID", raising=False)
    assert config_module._legacy_admin_id() is None
    monkeypatch.setenv("ADMIN_USER_ID", "55")
    assert config_module._legacy_admin_id() == 55
    monkeypatch.setenv("ADMIN_USER_ID", "abc")
    assert config_module._legacy_admin_id() is None  # ignored with a warning, not a crash
    assert not hasattr(config, "discord_token")  # no secret is held by config


# ── Enabled platforms ─────────────────────────────────────────────────────────

@pytest.fixture
def fake_platform(monkeypatch):
    spec = PlatformSpec("fake", "Fake", lambda: None, (CredentialSpec("key", "API key"),))
    monkeypatch.setitem(catalog.specs(), "fake", spec)
    return spec


def test_enabled_platforms_default_is_discord():
    assert catalog.enabled_platforms() == ["discord"]


def test_enabled_platforms_persisted_and_unknown_skipped(fake_platform):
    persisted_state.save_disabled_set("enabled_platforms", {"discord", "fake", "nope"})
    assert catalog.enabled_platforms() == ["discord", "fake"]
    persisted_state.save_disabled_set("enabled_platforms", {"fake", "nope"})
    assert catalog.enabled_platforms() == ["fake"]


def test_empty_or_all_unknown_falls_back_to_the_default(caplog):
    persisted_state.save_disabled_set("enabled_platforms", set())
    assert catalog.enabled_platforms() == ["discord"]
    persisted_state.save_disabled_set("enabled_platforms", {"nope"})
    assert catalog.enabled_platforms() == ["discord"]


def test_set_platform_enabled_and_reset(fake_platform):
    catalog.set_credential("fake", "key", "abc")
    catalog.set_platform_enabled("fake", True)
    assert catalog.enabled_platforms() == ["discord", "fake"]
    catalog.set_platform_enabled("discord", False)
    assert catalog.enabled_platforms() == ["fake"]
    with pytest.raises(ValueError, match="At least one"):
        catalog.set_platform_enabled("fake", False)
    with pytest.raises(ValueError, match="Unknown"):
        catalog.set_platform_enabled("nope", True)
    catalog.reset_enabled()
    assert catalog.enabled_platforms() == ["discord"]
    assert not persisted_state.has_key("enabled_platforms")


def test_run_adapters_reads_the_effective_enabled_list(monkeypatch, fake_platform):
    built: list[str] = []
    monkeypatch.setitem(
        catalog.specs(), "fake", PlatformSpec("fake", "Fake", lambda: built.append("fake") or None, ())
    )
    monkeypatch.setattr(bootstrap, "run", lambda adapters: _noop())
    persisted_state.save_disabled_set("enabled_platforms", {"fake", "nope"})
    bootstrap.run_adapters()
    assert built == ["fake"]


async def _noop():
    return None


# ── Credentials ───────────────────────────────────────────────────────────────

def test_credential_resolution_persisted_then_legacy_env_then_missing(monkeypatch):
    assert catalog.credential("discord", "token") is None
    assert catalog.credential_source("discord", "token") == "unset"
    monkeypatch.setenv("DISCORD_TOKEN", "legacy-token")
    assert catalog.credential("discord", "token") == "legacy-token"  # never written: legacy
    assert catalog.credential_source("discord", "token") == "legacy"
    catalog.set_credential("discord", "token", f"  {SECRET} ")
    assert catalog.credential("discord", "token") == SECRET
    assert catalog.credential_source("discord", "token") == "config"


def test_clear_restores_the_code_default_without_reading_the_environment(monkeypatch):
    monkeypatch.setenv("DISCORD_TOKEN", "legacy-token")
    catalog.set_credential("discord", "token", SECRET)
    catalog.clear_credential("discord", "token")
    assert catalog.credential("discord", "token") is None  # unset, not the legacy value
    assert catalog.credential_source("discord", "token") == "unset"
    assert persisted_state.load_dict("platform_credentials") == {"discord": {"token": ""}}
    # Even a clear on a never-written key stops the environment from counting.
    persisted_state.save_dict("platform_credentials", {})
    assert catalog.credential("discord", "token") == "legacy-token"
    catalog.clear_credential("discord", "token")
    assert catalog.credential("discord", "token") is None


def test_the_legacy_environment_table_is_closed():
    """Legacy only, never extend (AGENTS.md): exactly Discord's token."""
    assert catalog._LEGACY_ENV == {("discord", "token"): "DISCORD_TOKEN"}
    assert not hasattr(CredentialSpec("k", "K"), "legacy_env")


def test_enabling_needs_the_required_credentials(fake_platform):
    with pytest.raises(ValueError, match="API key"):
        catalog.set_platform_enabled("fake", True)
    catalog.set_credential("fake", "key", "abc")
    catalog.set_platform_enabled("fake", True)
    assert catalog.enabled_platforms() == ["discord", "fake"]


def test_credential_validation():
    for bad in ("", "   ", "a\nb", "x" * 2000):
        with pytest.raises(ValueError):
            catalog.set_credential("discord", "token", bad)
    with pytest.raises(ValueError, match="Unknown"):
        catalog.set_credential("discord", "nope", "x")
    with pytest.raises(ValueError, match="Unknown"):
        catalog.credential("nope", "token")


async def test_discord_start_uses_the_persisted_token_over_the_environment(monkeypatch):
    from bananabot.platform.discord.adapter import DiscordAdapter

    seen: list[str] = []

    async def start(token):
        seen.append(token)

    async def close(): ...

    client = SimpleNamespace(start=start, close=close, is_closed=lambda: False)
    monkeypatch.setenv("DISCORD_TOKEN", "legacy-token")
    await DiscordAdapter(client).start()  # type: ignore[arg-type]
    catalog.set_credential("discord", "token", SECRET)
    await DiscordAdapter(client).start()  # type: ignore[arg-type]
    assert seen == ["legacy-token", SECRET]


async def test_discord_start_without_a_token_says_where_to_set_it():
    from bananabot.platform.discord.adapter import DiscordAdapter

    async def start(token):  # pragma: no cover
        raise AssertionError("must not connect")

    client = SimpleNamespace(start=start, close=None, is_closed=lambda: True)
    with pytest.raises(AdapterNeedsSetup, match="Social page"):
        await DiscordAdapter(client).start()  # type: ignore[arg-type]


# ── Web admin forms ───────────────────────────────────────────────────────────

@pytest.fixture
async def client():
    async with TestClient(TestServer(web.create_app())) as c:
        yield c


def _origin(c):
    return {"Origin": f"http://{c.server.host}:{c.server.port}"}


async def _login(c) -> str:
    resp = await c.post("/login", data={"token": TOKEN}, headers=_origin(c), allow_redirects=False)
    assert resp.status == 303
    page = await (await c.get("/")).text()
    return re.search(r'name=csrf value="([^"]+)"', page).group(1)


async def _post(c, path, csrf, **fields):
    return await c.post(path, data={"csrf": csrf, **fields}, headers=_origin(c), allow_redirects=False)


async def test_settings_page_lists_admins_and_marks_the_legacy_one(client, monkeypatch, telegram):
    monkeypatch.setattr(config, "admin_user_id", 7, raising=False)
    permissions.add_admin("telegram:9")
    await _login(client)
    page = await (await client.get("/settings")).text()
    assert "discord:7" in page and "telegram:9" in page
    assert "can't be removed here" in page
    assert page.count('action="/settings/admins/remove"') == 1  # only the persisted one
    assert 'action="/settings/admins/add"' in page
    assert len(re.findall(r'name=return_to value="/settings"', page)) >= 2


async def test_admin_add_and_remove_forms(client, telegram):
    csrf = await _login(client)
    resp = await _post(client, "/settings/admins/add", csrf, admin_id="Telegram:55", return_to="/settings")
    assert resp.status == 303 and resp.headers["Location"] == "/settings"
    assert permissions.is_admin("telegram:55")
    resp = await _post(client, "/settings/admins/add", csrf, admin_id="bad id", return_to="/settings")
    assert permissions.persisted_admins() == ["telegram:55"]
    assert "namespaced id" in await (await client.get("/settings")).text()
    await _post(client, "/settings/admins/remove", csrf, id="telegram:55", return_to="/settings")
    assert not permissions.is_admin("telegram:55")


async def test_admin_and_platform_forms_need_the_csrf_token(client):
    await _login(client)
    for path, fields in (
        ("/settings/admins/add", {"admin_id": "telegram:1"}),
        ("/settings/admins/remove", {"id": "telegram:1"}),
        ("/social/platforms/enabled", {"platform": "discord"}),
        ("/social/platforms/credential", {"platform": "discord", "key": "token", "value": SECRET}),
    ):
        resp = await client.post(path, data=fields, headers=_origin(client), allow_redirects=False)
        assert resp.status in (400, 403), path
    assert permissions.persisted_admins() == []
    assert catalog.credential("discord", "token") is None


async def test_social_page_has_one_platforms_card_with_a_row_per_platform(client, fake_platform):
    await _login(client)
    page = await (await client.get("/social")).text()
    assert page.count("<h2") and page.count(">Platforms</h2>") == 1 and "Platform setup" not in page
    assert page.count("<span class=label>Discord</span>") == 1 and page.count("<span class=label>Fake</span>") == 1  # one row each
    assert "2,000" in page  # the limits line is in the same row
    assert 'action="/social/platforms/enabled"' in page
    assert re.search(r'type=checkbox id="enabled-discord" name=enabled value=1 checked', page)
    assert 'id="enabled-fake" name=enabled value=1>' in page
    assert "disabled" in page and "Not set" in page
    assert re.search(r'<input type=password id="cred-discord-token"[^>]*autocomplete=new-password', page)
    assert "autocomplete=off" not in page.split("cred-discord-token")[1].split(">")[0]
    assert 'data-confirm="confirm-clear-credential"' in page
    assert 'data-confirm="confirm-disable-platform"' in page  # discord is enabled
    assert 'id="confirm-clear-credential"' in page and 'id="confirm-disable-platform"' in page
    assert "config.json" in page
    assert "Restart to apply" not in page


async def test_platform_row_shows_state_and_reason_never_the_secret(client):
    class Running:
        name = "discord"
        limits = SimpleNamespace(max_message_len=2000, max_upload_bytes=1, markdown="discord")

    await _login(client)
    catalog.set_credential("discord", "token", SECRET)
    registry.set_state("discord", "failed", f"Discord rejected the bot token.")
    page = await (await client.get("/social")).text()
    assert ">failed</span>" in page and "rejected the bot token" in page and SECRET not in page
    registry.set_state("discord", "needs_setup", "No Discord bot token is configured")
    page = await (await client.get("/social")).text()
    assert ">needs setup</span>" in page and "No Discord bot token" in page


async def test_enabling_a_platform_shows_the_restart_note(client, fake_platform):
    class Running:
        name = "discord"
        limits = SimpleNamespace(max_message_len=2000, max_upload_bytes=1, markdown="discord")

    csrf = await _login(client)
    catalog.set_credential("fake", "key", "abc")
    registry._ADAPTERS["discord"] = Running()  # what a running Discord looks like
    try:
        resp = await _post(client, "/social/platforms/enabled", csrf, platform="fake", enabled="1")
        assert resp.status == 303
        assert catalog.enabled_platforms() == ["discord", "fake"]
        page = await (await client.get("/social")).text()
        assert "Restart to apply" in page
    finally:
        registry._ADAPTERS.pop("discord", None)


async def test_enabling_without_credentials_is_refused_with_a_message(client, fake_platform):
    csrf = await _login(client)
    await _post(client, "/social/platforms/enabled", csrf, platform="fake", enabled="1")
    assert catalog.enabled_platforms() == ["discord"]
    assert "before enabling" in await (await client.get("/social")).text()


async def test_disabling_the_last_platform_is_refused(client):
    csrf = await _login(client)
    await _post(client, "/social/platforms/enabled", csrf, platform="discord")  # no `enabled`: off
    assert catalog.enabled_platforms() == ["discord"]
    assert not persisted_state.has_key("enabled_platforms")
    assert "At least one platform" in await (await client.get("/social")).text()


async def test_credential_form_never_renders_the_secret(client, monkeypatch):
    csrf = await _login(client)
    resp = await _post(client, "/social/platforms/credential", csrf, platform="discord", key="token", action="set", value=SECRET)
    assert resp.status == 303 and resp.headers["Location"] == "/social"
    assert catalog.credential("discord", "token") == SECRET
    for path in ("/", "/social", "/settings", "/tools", "/personas", "/models"):
        page = await (await client.get(path)).text()
        assert SECRET not in page, path
        assert "SECRET-bot" not in page, path
    social = await (await client.get("/social")).text()
    assert ">Set</span>" in social and "Not set" not in social

    # An empty value is an error, not a clear; and the error does not echo input.
    await _post(client, "/social/platforms/credential", csrf, platform="discord", key="token", action="set", value="")
    assert catalog.credential("discord", "token") == SECRET
    # Clear restores the default (unset), even when a legacy variable exists.
    monkeypatch.setenv("DISCORD_TOKEN", "legacy-secret-value")
    await _post(client, "/social/platforms/credential", csrf, platform="discord", key="token", action="clear")
    assert catalog.credential("discord", "token") is None
    social = await (await client.get("/social")).text()
    assert "Not set" in social and "legacy-secret-value" not in social


async def test_legacy_token_is_shown_as_set_from_legacy_config(client, monkeypatch):
    monkeypatch.setenv("DISCORD_TOKEN", "legacy-secret-value")
    await _login(client)
    social = await (await client.get("/social")).text()
    assert "Set (from legacy config)" in social and "legacy-secret-value" not in social


async def test_a_credential_that_cannot_be_saved_is_an_error_not_a_success(client, monkeypatch):
    csrf = await _login(client)
    monkeypatch.setattr(persisted_state, "_write_atomic", lambda path, data: None)
    await _post(client, "/social/platforms/credential", csrf, platform="discord", key="token", action="set", value=SECRET)
    page = await (await client.get("/social")).text()
    assert "could not be saved" in page and "Credential saved" not in page and SECRET not in page


async def test_credential_form_rejects_unknown_platform_and_key(client):
    csrf = await _login(client)
    for fields in ({"platform": "nope", "key": "token"}, {"platform": "discord", "key": "nope"}):
        resp = await _post(client, "/social/platforms/credential", csrf, action="set", value=SECRET, **fields)
        assert resp.status == 303
    assert persisted_state.load_dict("platform_credentials") == {}
    assert SECRET not in await (await client.get("/social")).text()


async def test_settings_page_warns_about_an_invalid_legacy_admin(client, monkeypatch):
    monkeypatch.setenv("ADMIN_USER_ID", "not-a-number")
    await _login(client)
    page = await (await client.get("/settings")).text()
    assert "Legacy ADMIN_USER_ID ignored" in page and "not-a-number" in page


# ── config.json handling ──────────────────────────────────────────────────────

def test_config_json_is_written_owner_only(tmp_path):
    import os
    import stat

    catalog.set_credential("discord", "token", SECRET)
    mode = stat.S_IMODE(os.stat(persisted_state._config_path()).st_mode)
    assert mode == 0o600


def test_the_signature_changes_with_every_write():
    before = persisted_state.config_signature()
    persisted_state.save_str("x", "1")
    mid = persisted_state.config_signature()
    persisted_state.save_str("x", "1")
    assert before != mid != persisted_state.config_signature()


def test_an_unparseable_config_is_never_overwritten(telegram):
    path = persisted_state._config_path()
    open(path, "w").write("{ not json")
    assert persisted_state.load_str("anything", "dflt") == "dflt"  # reads keep their defaults
    for call in (
        lambda: permissions.add_admin("telegram:1"),
        lambda: catalog.set_credential("discord", "token", SECRET),
        lambda: persisted_state.save_checked("k", "v"),
    ):
        with pytest.raises(persisted_state.SaveFailed):
            call()
    persisted_state.save_str("k", "v")  # the unchecked saves refuse too (logged)
    assert open(path).read() == "{ not json"


def test_stored_admin_ids_are_canonicalized_with_the_platforms_form():
    persisted_state.save_disabled_set("admin_ids", {"discord:00123", "gone:7", "discord:abc"})
    assert sorted(permissions.persisted_admins()) == ["discord:123", "gone:7"]
    assert permissions.is_admin(123)
    assert permissions.remove_admin("discord:0123") == "discord:123"


async def test_the_restart_note_ignores_platforms_with_a_state(client, fake_platform):
    class Running:
        name = "discord"
        limits = SimpleNamespace(max_message_len=2000, max_upload_bytes=1, markdown="discord")

    await _login(client)
    persisted_state.save_disabled_set("enabled_platforms", {"discord", "fake"})
    registry._ADAPTERS["discord"] = Running()
    try:
        assert "Restart to apply" in await (await client.get("/social")).text()
        registry.set_state("fake", "needs_setup", "No key")
        assert "Restart to apply" not in await (await client.get("/social")).text()
    finally:
        registry._ADAPTERS.pop("discord", None)


def test_an_empty_config_file_still_takes_saves(tmp_path):
    (tmp_path / "config.json").write_text("")
    persisted_state.save_checked("some_key", "v")
    assert persisted_state.has_key("some_key")


def test_remove_checked_fails_on_an_unreadable_file(tmp_path):
    persisted_state.save_checked("some_key", "v")
    (tmp_path / "config.json").write_text("{not json")
    with pytest.raises(persisted_state.SaveFailed):
        persisted_state.remove_checked("some_key")
    assert (tmp_path / "config.json").read_text() == "{not json"
