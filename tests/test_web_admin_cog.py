"""WebAdminCog follows config.json without restarting the server needlessly."""
from __future__ import annotations

import json
import os
import socket
from types import SimpleNamespace

import pytest

from bananabot import persisted_state
from bananabot.admin import web_settings
from bananabot.cogs.web_admin import WebAdminCog


@pytest.fixture(autouse=True)
def isolated(tmp_path, monkeypatch):
    monkeypatch.setenv("CONFIG_PATH", str(tmp_path / "config.json"))
    web_settings.reset_cache()
    yield tmp_path / "config.json"
    web_settings.reset_cache()


@pytest.fixture
def free_port(monkeypatch):
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    monkeypatch.setattr(web_settings, "port", lambda: port)
    monkeypatch.setattr(web_settings, "bind_host", lambda: "127.0.0.1")
    return port


@pytest.fixture
def cog():
    return WebAdminCog(SimpleNamespace(client=None))


async def _poll(cog):
    await cog._watch_config.coro(cog)


async def test_poll_follows_config_without_needless_restart(cog, free_port, isolated):
    try:
        # A: enabled in config -> poll starts the server.
        web_settings.set_enabled(True)
        cog._signature = ()
        await _poll(cog)
        assert cog.server.running
        runner, sessions = cog.server._runner, cog.server._sessions

        # B: an ordinary settings save leaves the server and sessions alone.
        persisted_state.save_str("some_unrelated_key", "value")
        await _poll(cog)
        assert cog.server.running
        assert cog.server._runner is runner
        assert cog.server._sessions is sessions

        # C: another process disables it directly in config.json.
        data = json.loads(isolated.read_text())
        data["web_admin_enabled"] = False
        isolated.write_text(json.dumps(data))
        st = os.stat(isolated)
        os.utime(isolated, ns=(st.st_atime_ns, st.st_mtime_ns + 5_000_000_000))
        await _poll(cog)
        assert not cog.server.running
    finally:
        await cog.server.stop()


def test_regenerate_token_twice_in_a_row():
    first = web_settings.regenerate_token()
    assert web_settings.get_token() == first
    second = web_settings.regenerate_token()
    assert second != first
    assert web_settings.get_token() == second
