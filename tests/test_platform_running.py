from types import SimpleNamespace

import pytest

from bananabot.platform import registry
from bananabot.platform.discord.adapter import DiscordAdapter
from bananabot.platform.running import PlatformStatus, running_platforms


@pytest.fixture(autouse=True)
def _clean_registry():
    registry.unregister("discord")
    yield
    registry.unregister("discord")


def test_no_client_reports_discord_offline_with_static_facts():
    [p] = running_platforms()
    assert isinstance(p, PlatformStatus)
    assert (p.name, p.label, p.connected, p.status) == ("discord", "Discord", False, "Not connected")
    assert p.limits.max_message_len == 2000
    assert "Editable" in p.capabilities


def test_a_ready_client_is_connected():
    client = SimpleNamespace(user=SimpleNamespace(id=1, display_name="Bot", name="bot"), is_ready=lambda: True)
    registry.register(DiscordAdapter(client))
    [p] = running_platforms()
    assert p.connected and p.status == "Connected as Bot"


def test_a_client_that_is_not_ready_is_offline():
    client = SimpleNamespace(user=SimpleNamespace(id=1, display_name="Bot", name="bot"), is_ready=lambda: False)
    registry.register(DiscordAdapter(client))
    [p] = running_platforms()
    assert not p.connected


def test_status_is_frozen():
    import dataclasses

    [p] = running_platforms()
    try:
        p.connected = True  # type: ignore[misc]
    except dataclasses.FrozenInstanceError:
        return
    raise AssertionError("PlatformStatus should be frozen")


def test_a_registered_discord_adapter_follows_the_client_readiness():
    user = SimpleNamespace(id=1, display_name="Bot", name="bot")
    client = SimpleNamespace(user=user, is_ready=lambda: False)
    registry.register(DiscordAdapter(client))
    [p] = running_platforms()
    assert (p.name, p.connected, p.status) == ("discord", False, "Not connected")

    client.is_ready = lambda: True
    [p] = running_platforms()
    assert (p.name, p.connected, p.status) == ("discord", True, "Connected as Bot")
