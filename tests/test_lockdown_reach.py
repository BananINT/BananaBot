"""Lockdown stops commands that ask no model, and requests already waiting."""
from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from bananabot.platform.discord import command_gate


def _interaction():
    return SimpleNamespace(user=SimpleNamespace(id=5), response=SimpleNamespace(send_message=AsyncMock(), defer=AsyncMock()))


async def test_the_gate(monkeypatch):
    locked, admin, allowed = True, False, (True, 0.0)
    monkeypatch.setattr(command_gate, "is_locked", lambda: locked)
    monkeypatch.setattr(command_gate, "is_admin", lambda _: admin)
    monkeypatch.setattr(command_gate, "check_rate_limit", AsyncMock(side_effect=lambda _: allowed))
    there = _interaction()
    assert await command_gate.refused(there)
    assert "locked down" in there.response.send_message.await_args.args[0]
    admin = True
    assert not await command_gate.refused(_interaction())
    locked, admin, allowed = False, False, (False, 9.0)
    assert await command_gate.refused(_interaction())


@pytest.mark.parametrize("cog, command, args", [
    ("speech", "speak_cmd", {"text": "hi"}),
    ("voice", "say_cmd", {"text": "hi"}),
    ("voice", "play_cmd", {"track": "x"}),
    ("voice", "join_cmd", {}),
])
async def test_speaking_commands_ask_the_gate(monkeypatch, cog, command, args):
    import importlib

    module = importlib.import_module(f"bananabot.platform.discord.cogs.{cog}")
    monkeypatch.setattr(module, "refused", AsyncMock(return_value=True))
    instance = getattr(module, {"speech": "SpeechCog", "voice": "VoiceCog"}[cog])(SimpleNamespace())
    there = _interaction()
    await getattr(instance, command).callback(instance, there, **args)
    there.response.defer.assert_not_awaited()
