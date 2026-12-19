from types import SimpleNamespace

from bananabot.platform import registry
from bananabot.platform.adapter import Limits
from bananabot.platform.running import running_platforms


class Fake:
    limits = Limits(500, 1000, "plain")

    def __init__(self, name: str) -> None:
        self.name = name
        self.self_user = SimpleNamespace(name=f"{name}-bot")


def test_register_lookup_by_name_and_id_then_unregister():
    a = Fake("matrix")
    registry.register(a)
    assert registry.adapter_for("matrix") is a
    assert registry.adapter_for("matrix:!room:server") is a
    assert registry.adapter_for("discord:1") is None
    assert registry.adapters() == [a]
    registry.unregister("matrix")
    registry.unregister("matrix")  # harmless twice
    assert registry.adapter_for("matrix") is None


def test_registering_a_name_again_replaces():
    a, b = Fake("matrix"), Fake("matrix")
    registry.register(a)
    registry.register(b)
    assert registry.adapters() == [b]


def test_running_platforms_reflects_registered_adapters():
    registry.register(Fake("matrix"))
    [p] = running_platforms(SimpleNamespace(client=None))
    assert (p.name, p.connected, p.status) == ("matrix", True, "Connected as matrix-bot")
    assert p.limits.max_message_len == 500


def test_running_platforms_falls_back_to_discord_offline_when_empty():
    [p] = running_platforms(SimpleNamespace(client=None))
    assert (p.name, p.connected, p.status) == ("discord", False, "Not connected")
