"""The `python -m bananabot.admin` command and how the running page follows it."""
from __future__ import annotations

import json
import os
from types import SimpleNamespace

import pytest
from aiohttp.test_utils import TestClient, TestServer

from bananabot import persisted_state
from bananabot.admin import account, cli, web, web_settings

PASSWORD = "correct horse battery staple"


@pytest.fixture(autouse=True)
def isolated(tmp_path, monkeypatch):
    monkeypatch.setenv("CONFIG_PATH", str(tmp_path / "config.json"))
    monkeypatch.setattr(cli, "_is_container", lambda: False)
    web_settings.reset_cache()
    account.reset_cache()
    yield tmp_path / "config.json"
    web_settings.reset_cache()


@pytest.fixture
async def client():
    app = web.create_app(SimpleNamespace(client=None))
    async with TestClient(TestServer(app)) as c:
        yield c


def _origin(client):
    return {"Origin": f"http://{client.server.host}:{client.server.port}"}


def _touch_later(path):
    st = os.stat(path)
    os.utime(path, ns=(st.st_atime_ns, st.st_mtime_ns + 5_000_000_000))


def test_status_shows_the_url_and_the_setup_code_until_there_is_an_account(capsys):
    assert cli.main([]) == 0
    out = capsys.readouterr().out
    assert account.setup_code() in out and "http://localhost:" in out and "enabled" in out
    account.create("boss", PASSWORD)
    assert cli.main([]) == 0
    out = capsys.readouterr().out
    assert "boss" in out and "code" not in out.lower()


def test_status_in_container_does_not_invent_an_ip(capsys, monkeypatch):
    monkeypatch.setattr(cli, "_is_container", lambda: True)
    monkeypatch.setattr(cli.os, "geteuid", lambda: 1000)
    assert cli.main([]) == 0
    out = capsys.readouterr().out
    assert "<this machine's LAN address>" in out
    assert "localhost" not in out


async def test_reset_lets_the_account_be_created_again_and_signs_out(client, capsys):
    persisted_state.save_dict("admin_chats", {"discord:1": "me"})
    account.create("boss", PASSWORD)
    login = {"name": "Boss", "password": PASSWORD}
    assert (await client.post("/login", data=login, headers=_origin(client), allow_redirects=False)).status == 303
    assert (await client.get("/", allow_redirects=False)).status == 200
    assert cli.main(["--reset"]) == 0
    code = capsys.readouterr().out.strip()
    assert (await client.get("/", allow_redirects=False)).headers["Location"] == "/setup"
    assert account.check_setup_code(code)
    assert account.chats() == {"discord:1": "me"}  # linked chats stay


def test_enable_disable_flip_the_flag():
    assert web_settings.is_enabled()
    assert cli.main(["--disable"]) == 0
    assert not web_settings.is_enabled()
    assert cli.main(["--enable"]) == 0
    assert web_settings.is_enabled()


def test_changes_by_another_writer_are_seen(isolated):
    persisted_state.save_dict("admin_chats", {"discord:1": ""})
    assert web_settings.is_enabled() and account.is_linked("discord:1")
    data = json.loads(isolated.read_text())
    data.update(web_admin_enabled=False, admin_chats={"discord:2": ""})
    isolated.write_text(json.dumps(data))
    _touch_later(isolated)
    assert not web_settings.is_enabled()
    assert account.is_linked("discord:2") and not account.is_linked("discord:1")


def test_refuses_to_run_as_root_in_a_container(monkeypatch, capsys):
    monkeypatch.setattr(cli, "_is_container", lambda: True)
    monkeypatch.setattr(cli.os, "geteuid", lambda: 0)
    assert cli.main(["--reset"]) != 0
    assert "-u bananabot" in capsys.readouterr().err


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


def test_a_failed_save_is_reported(monkeypatch, capsys):
    account.create("boss", PASSWORD)
    _fail_writes(monkeypatch)
    for args in (["--reset"], ["--disable"], ["--port", "9000"]):
        assert cli.main(args) == 1
        captured = capsys.readouterr()
        assert captured.out == "" and "could not be saved" in captured.err
    assert account.exists()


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


def test_reset_prints_only_the_code_on_stdout(monkeypatch, capsys):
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
    assert out.strip() == account.setup_code()
