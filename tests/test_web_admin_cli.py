"""The `python -m bananabot.admin` command and how the running page follows it."""
from __future__ import annotations

import json
import os
import re
from types import SimpleNamespace

import pytest
from aiohttp.test_utils import TestClient, TestServer

from bananabot import persisted_state
from bananabot.admin import cli, web, web_settings

TOKEN = "cli-test-token-0123456789-abcdefghijklmnopqrstuvwxyz"
PASSWORD = "correct horse battery staple"


@pytest.fixture(autouse=True)
def isolated(tmp_path, monkeypatch):
    monkeypatch.setenv("CONFIG_PATH", str(tmp_path / "config.json"))
    monkeypatch.setattr(cli, "_is_container", lambda: False)
    persisted_state.save_str("web_admin_token", TOKEN)
    web_settings.reset_cache()
    yield tmp_path / "config.json"
    web_settings.reset_cache()


@pytest.fixture
async def client():
    app = web.create_app(SimpleNamespace(client=None))
    async with TestClient(TestServer(app)) as c:
        yield c


def _origin(client):
    return {"Origin": f"http://{client.server.host}:{client.server.port}"}


async def _signin(client, secret):
    return await client.post("/login", data={"token": secret}, headers=_origin(client), allow_redirects=False)


def _passwords(monkeypatch, *answers):
    it = iter(answers)
    monkeypatch.setattr(cli.getpass, "getpass", lambda prompt="": next(it))


def _touch_later(path):
    st = os.stat(path)
    os.utime(path, ns=(st.st_atime_ns, st.st_mtime_ns + 5_000_000_000))


def test_status_shows_token_and_url(capsys):
    assert cli.main([]) == 0
    out = capsys.readouterr().out
    assert TOKEN in out
    assert "http://localhost:" in out
    assert "enabled" in out


def test_status_in_container_does_not_invent_an_ip(capsys, monkeypatch):
    monkeypatch.setattr(cli, "_is_container", lambda: True)
    monkeypatch.setattr(cli.os, "geteuid", lambda: 1000)
    assert cli.main([]) == 0
    out = capsys.readouterr().out
    assert "<this machine's LAN address>" in out
    assert "localhost" not in out


def test_reset_prints_a_new_token(capsys):
    assert cli.main(["--reset"]) == 0
    new = capsys.readouterr().out.strip()
    assert new and new != TOKEN
    assert web_settings.get_token() == new


async def test_cli_reset_signs_out_a_running_session(client):
    assert (await _signin(client, TOKEN)).status == 303
    assert (await client.get("/", allow_redirects=False)).status == 200
    assert cli.main(["--reset"]) == 0
    assert (await client.get("/", allow_redirects=False)).status == 303


def test_set_password_stores_only_a_hash(monkeypatch, isolated, capsys):
    _passwords(monkeypatch, PASSWORD, PASSWORD)
    assert cli.main(["--set-password"]) == 0
    assert PASSWORD not in isolated.read_text()
    assert PASSWORD not in capsys.readouterr().out
    stored = json.loads(isolated.read_text())["web_admin_password_hash"]
    assert stored.startswith("scrypt$16384$8$1$")
    assert web_settings.has_password()
    assert web_settings.verify_password(PASSWORD)
    assert not web_settings.verify_password(PASSWORD + "x")


def test_short_password_and_mismatch_are_rejected(monkeypatch, capsys):
    _passwords(monkeypatch, "short", "short")
    assert cli.main(["--set-password"]) != 0
    _passwords(monkeypatch, PASSWORD, PASSWORD + "!")
    assert cli.main(["--set-password"]) != 0
    assert not web_settings.has_password()
    assert capsys.readouterr().err.count("error:") == 2


async def test_password_login_works_and_signs_out_old_sessions(client, monkeypatch):
    assert (await _signin(client, TOKEN)).status == 303
    _passwords(monkeypatch, PASSWORD, PASSWORD)
    assert cli.main(["--set-password"]) == 0
    assert (await client.get("/", allow_redirects=False)).status == 303  # fingerprint changed
    assert (await _signin(client, PASSWORD)).status == 303
    assert (await client.get("/", allow_redirects=False)).status == 200
    # The token keeps working beside the password.
    assert (await _signin(client, TOKEN)).status == 303


async def test_password_with_edge_spaces_signs_in_exactly_as_typed(client, monkeypatch):
    spaced = "  " + PASSWORD + " "
    _passwords(monkeypatch, spaced, spaced)
    assert cli.main(["--set-password"]) == 0
    assert (await _signin(client, PASSWORD)).status == 401
    assert (await _signin(client, spaced)).status == 303
    # A pasted token with stray whitespace still works.
    assert (await _signin(client, " " + TOKEN + "\n")).status == 303


async def test_wrong_password_counts_toward_the_throttle(client, monkeypatch):
    _passwords(monkeypatch, PASSWORD, PASSWORD)
    cli.main(["--set-password"])
    for _ in range(5):
        assert (await _signin(client, "wrong password here")).status == 401
    assert (await _signin(client, "wrong password here")).status == 429
    assert (await _signin(client, PASSWORD)).status == 429


async def test_clear_password_disables_password_login(client, monkeypatch):
    _passwords(monkeypatch, PASSWORD, PASSWORD)
    cli.main(["--set-password"])
    assert cli.main(["--clear-password"]) == 0
    assert not web_settings.has_password()
    assert (await _signin(client, PASSWORD)).status == 401
    assert (await _signin(client, TOKEN)).status == 303


def test_enable_disable_flip_the_flag():
    assert web_settings.is_enabled()
    assert cli.main(["--disable"]) == 0
    assert not web_settings.is_enabled()
    assert cli.main(["--enable"]) == 0
    assert web_settings.is_enabled()


def test_changes_by_another_writer_are_seen(isolated):
    assert web_settings.is_enabled()
    assert web_settings.get_token() == TOKEN
    before = web_settings.config_signature()
    data = json.loads(isolated.read_text())
    data.update(web_admin_enabled=False, web_admin_token="other-writer-token")
    isolated.write_text(json.dumps(data))
    _touch_later(isolated)
    assert web_settings.config_signature() != before
    assert not web_settings.is_enabled()
    assert web_settings.get_token() == "other-writer-token"


def test_refuses_to_run_as_root_in_a_container(monkeypatch, capsys):
    monkeypatch.setattr(cli, "_is_container", lambda: True)
    monkeypatch.setattr(cli.os, "geteuid", lambda: 0)
    assert cli.main(["--reset"]) != 0
    assert "-u bananabot" in capsys.readouterr().err
    assert web_settings.get_token() == TOKEN


def test_writes_go_through_os_replace(isolated, monkeypatch):
    calls = []
    real = os.replace
    monkeypatch.setattr(persisted_state.os, "replace", lambda a, b: (calls.append((a, b)), real(a, b))[1])
    persisted_state.save_str("k", "v")
    persisted_state.replace_keys({"k2": "v2"}, removed=("k",))
    assert len(calls) == 2
    assert all(dst == str(isolated) for _, dst in calls)
    assert json.loads(isolated.read_text())["k2"] == "v2"
    assert sorted(p.name for p in isolated.parent.iterdir()) == ["config.json", "config.json.lock"]  # no temp left


def test_failed_write_keeps_old_file_and_leaves_no_temp(isolated, monkeypatch):
    persisted_state.save_str("k", "old")
    monkeypatch.setattr(persisted_state.os, "replace", lambda a, b: (_ for _ in ()).throw(OSError("boom")))
    persisted_state.save_str("k", "new")  # failure-soft
    assert json.loads(isolated.read_text())["k"] == "old"
    assert sorted(p.name for p in isolated.parent.iterdir()) == ["config.json", "config.json.lock"]  # no temp left


def _fail_writes(monkeypatch):
    def boom(path, data):
        raise OSError("read-only file system")

    monkeypatch.setattr(persisted_state, "_write_atomic", boom)


def test_reset_reports_a_failed_save_instead_of_a_dead_token(monkeypatch, capsys):
    _fail_writes(monkeypatch)
    assert cli.main(["--reset"]) == 1
    captured = capsys.readouterr()
    assert captured.out == ""  # no token printed that would not sign in
    assert "could not be saved" in captured.err
    web_settings.reset_cache()
    assert web_settings.get_token() == TOKEN


def test_password_and_switches_report_a_failed_save(monkeypatch, capsys):
    _fail_writes(monkeypatch)
    _passwords(monkeypatch, PASSWORD, PASSWORD)
    assert cli.main(["--set-password"]) == 1
    assert cli.main(["--disable"]) == 1
    assert "Password set" not in capsys.readouterr().out


def test_concurrent_saves_keep_every_key(isolated):
    import threading

    def writer(prefix):
        for i in range(25):
            persisted_state.save_str(f"{prefix}{i}", "x")

    threads = [threading.Thread(target=writer, args=(p,)) for p in ("a", "b", "c")]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    data = json.loads(isolated.read_text())
    assert all(f"{p}{i}" in data for p in "abc" for i in range(25))


def test_port_warning_only_in_a_container_off_the_published_port(monkeypatch, capsys):
    from bananabot.config import config

    monkeypatch.setattr(web_settings, "_is_container", lambda: True)
    monkeypatch.setattr(config, "web_admin_port", web_settings.COMPOSE_PORT)
    assert web_settings.port_warning() == ""
    monkeypatch.setattr(config, "web_admin_port", 9000)
    assert "compose.yaml" in web_settings.port_warning()
    assert cli.main([]) == 0
    assert "9000" in capsys.readouterr().err
    monkeypatch.setattr(web_settings, "_is_container", lambda: False)
    assert web_settings.port_warning() == ""


def test_reset_prints_only_the_token_on_stdout(monkeypatch, capsys):
    import logging
    import sys

    root = logging.getLogger()
    handler = logging.StreamHandler(sys.stdout)
    root.addHandler(handler)
    old_level = root.level
    root.setLevel(logging.INFO)
    try:
        assert cli.main(["--reset"]) == 0
    finally:
        root.removeHandler(handler)
        root.setLevel(old_level)
    out = capsys.readouterr().out
    assert out.strip() == web_settings.get_token()
