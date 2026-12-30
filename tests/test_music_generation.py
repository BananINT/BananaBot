"""
Tests for music generation: the music target, its backend and generate_music.

The wire format is OmniRoute's /v1/music/generations — `{model, prompt,
duration, instrumental}` in, `{data: [{b64_json, format}]}` out — and the
track leaves the same way a library track does, through music_tools'
holding area, so generation.py needs no second drain. No network: httpx
gets a MockTransport, and the tool's backend is a fake.
"""
from __future__ import annotations

import base64
import functools
import json

import httpx
import pytest

from bananabot.interfaces.tools import tool_metadata
from bananabot.models import model_targets
from bananabot.settings.config import Endpoint
from bananabot.models.model_backends import MusicBackend, backend_for
from bananabot.models.model_kinds import can_serve, model_kinds
from bananabot.tools import TOOL_FAMILIES, music_tools
from bananabot.tools.families import enabled_tools

MP3 = b"ID3" + b"pretend this is a banger"
OMNIROUTE = Endpoint("omniroute", "omniroute:20128", "http", "k")


# ── Kinds and backends ────────────────────────────────────────────────────────

@pytest.mark.parametrize("entry", [
    {"id": "elevenlabs/music_v1", "type": "music"},  # OmniRoute
    {"id": "facebook/musicgen-small", "task": "text-to-audio"},  # Hugging Face
])
def test_music_models_are_recognised(entry) -> None:
    assert model_kinds(entry) == frozenset({"music"})


def test_only_families_that_might_compose_get_a_music_backend() -> None:
    for engine in ("anthropic", "lms", "groq", "gemini"):
        assert not can_serve(engine, "music")
        assert backend_for("music", Endpoint(engine, "h", "https", "k"), None) is None
    assert isinstance(backend_for("music", OMNIROUTE, None), MusicBackend)


def _mock_http(monkeypatch, handler) -> list[httpx.Request]:
    seen: list[httpx.Request] = []

    def record(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return handler(request)

    monkeypatch.setattr(
        httpx, "AsyncClient",
        functools.partial(httpx.AsyncClient, transport=httpx.MockTransport(record)),
    )
    return seen


async def test_backend_speaks_omniroutes_unified_shape(monkeypatch) -> None:
    seen = _mock_http(monkeypatch, lambda r: httpx.Response(200, json={
        "created": 1, "data": [{"b64_json": base64.b64encode(MP3).decode(), "format": "mp3"}],
    }))

    data, ext = await MusicBackend(OMNIROUTE, "elevenlabs/music_v1").generate("lofi", 45, True)

    assert (data, ext) == (MP3, "mp3")
    assert str(seen[0].url) == "http://omniroute:20128/v1/music/generations"
    assert json.loads(seen[0].content) == {
        "prompt": "lofi", "duration": 45, "instrumental": True, "model": "elevenlabs/music_v1",
    }


async def test_backend_takes_raw_audio_as_is(monkeypatch) -> None:
    _mock_http(monkeypatch, lambda r: httpx.Response(200, content=MP3, headers={"Content-Type": "audio/wav"}))
    assert await MusicBackend(OMNIROUTE, None).generate("x", 10, False) == (MP3, "wav")


async def test_backend_reports_the_servers_reason(monkeypatch) -> None:
    _mock_http(monkeypatch, lambda r: httpx.Response(402, json={"error": {"message": "plan has no music"}}))
    with pytest.raises(RuntimeError, match="plan has no music"):
        await MusicBackend(OMNIROUTE, "m").generate("x", 10, False)


# ── The target ────────────────────────────────────────────────────────────────

async def test_music_is_a_target_that_starts_on_chat(fresh_targets) -> None:
    assert "music" in model_targets.TARGET_KINDS
    assert fresh_targets["music"].inherited
    assert fresh_targets["music"].active is None
    ok, msg = await fresh_targets.assign_provider("music", "anthropic")
    assert not ok and "can't serve" in msg


# ── The tool ──────────────────────────────────────────────────────────────────

class _FakeMusic:
    def __init__(self) -> None:
        self.calls: list[tuple[str, int, bool]] = []

    async def generate(self, prompt: str, duration: int, instrumental: bool) -> tuple[bytes, str]:
        self.calls.append((prompt, duration, instrumental))
        return MP3, "mp3"


@pytest.fixture
def music(monkeypatch, fresh_targets):
    fake = _FakeMusic()
    monkeypatch.setattr(
        model_targets.Target, "backend",
        property(lambda self: fake if self.kind == "music" else None),
    )
    fresh_targets._bindings["music"] = model_targets.Binding(model_targets.INHERIT, "elevenlabs/music_v1")
    music_tools.start_collecting()
    yield fake
    music_tools.take_pending()


async def test_track_reaches_the_channel_not_the_conversation(music) -> None:
    result = await music_tools.generate_music("a sea shanty about bananas", duration=20)

    assert "attached" in result.lower() and "ID3" not in result
    pending = music_tools.take_pending()
    assert [(t.filename, t.data) for t in pending] == [("a-sea-shanty-about-bananas.mp3", MP3)]
    assert music.calls == [("a sea shanty about bananas", 20, False)]


async def test_bad_requests_never_reach_the_provider(music) -> None:
    assert (await music_tools.generate_music("  ")).startswith("Error")
    assert (await music_tools.generate_music("x", duration=0)).startswith("Error")
    assert music.calls == []


async def test_a_provider_that_cannot_compose_hides_the_tool(monkeypatch, fresh_targets) -> None:
    monkeypatch.setattr(model_targets.Target, "backend", property(lambda self: None))
    assert music_tools.generate_music not in enabled_tools(TOOL_FAMILIES)
    assert "can't do it" in await music_tools.generate_music("x")


def test_generation_gets_its_own_admin_timeout() -> None:
    from bananabot.settings.config import config

    assert tool_metadata(music_tools.generate_music).timeout() > config.music_timeout_seconds
