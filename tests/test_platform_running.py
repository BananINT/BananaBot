from types import SimpleNamespace

from bananabot.platform.running import PlatformStatus, running_platforms


def test_no_client_reports_discord_offline_with_static_facts():
    [p] = running_platforms(SimpleNamespace(client=None))
    assert isinstance(p, PlatformStatus)
    assert (p.name, p.label, p.connected, p.status) == ("discord", "Discord", False, "Not connected")
    assert p.limits.max_message_len == 2000
    assert "Editable" in p.capabilities


def test_a_ready_client_is_connected():
    client = SimpleNamespace(user=SimpleNamespace(id=1, display_name="Bot", name="bot"), is_ready=lambda: True)
    [p] = running_platforms(SimpleNamespace(client=client))
    assert p.connected and p.status == "Connected as Bot"


def test_a_client_that_is_not_ready_is_offline():
    client = SimpleNamespace(user=SimpleNamespace(id=1, display_name="Bot", name="bot"), is_ready=lambda: False)
    [p] = running_platforms(SimpleNamespace(client=client))
    assert not p.connected


def test_status_is_frozen():
    import dataclasses

    [p] = running_platforms(SimpleNamespace())
    try:
        p.connected = True  # type: ignore[misc]
    except dataclasses.FrozenInstanceError:
        return
    raise AssertionError("PlatformStatus should be frozen")
