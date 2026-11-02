"""
Tests for the Piper worker (docker/piper). Piper itself is mocked, so these
run without it installed.
"""
from __future__ import annotations

import importlib.util
from pathlib import Path
from unittest.mock import patch

from aiohttp.test_utils import TestClient, TestServer
import pytest

_spec = importlib.util.spec_from_file_location(
    "piper_server", Path(__file__).resolve().parents[1] / "docker" / "piper" / "server.py"
)
server = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(server)


def test_voice_path():
    assert server.voice_path("en_GB-northern_english_male-medium") == (
        "en/en_GB/northern_english_male/medium/en_GB-northern_english_male-medium"
    )
    assert server.voice_path("fr_FR-gilles-low") == "fr/fr_FR/gilles/low/fr_FR-gilles-low"


def test_every_bot_voice_is_a_valid_model_id():
    from bananabot.tools.speech_tools import VOICES

    for spec in VOICES.values():
        assert server.VOICE_RE.match(spec.model), spec.model


@pytest.fixture
async def client():
    async with TestClient(TestServer(server.create_app())) as c:
        yield c


async def test_synthesize_returns_wav(client):
    with patch.object(server, "synthesize", return_value=b"RIFFwav") as synth:
        resp = await client.post("/synthesize", json={
            "text": "Salut", "voice": "fr_FR-upmc-medium", "speaker": 1,
            "length_scale": 1.3, "noise_scale": None,
        })
        assert resp.status == 200
        assert resp.content_type == "audio/wav"
        assert await resp.read() == b"RIFFwav"
    synth.assert_called_once_with("Salut", "fr_FR-upmc-medium", 1, 1.3, None)


@pytest.mark.parametrize("body", [
    {"text": "", "voice": "fr_FR-gilles-low"},
    {"text": "Salut", "voice": "../../etc/passwd"},
    {"text": "Salut", "voice": "fr_FR-gilles-low", "speaker": "one"},
    {"text": "Salut", "voice": "fr_FR-gilles-low", "length_scale": True},
])
async def test_synthesize_rejects_bad_requests(client, body):
    with patch.object(server, "synthesize") as synth:
        resp = await client.post("/synthesize", json=body)
    assert resp.status == 400
    synth.assert_not_called()


async def test_synthesize_rejects_non_json(client):
    resp = await client.post("/synthesize", data=b"not json")
    assert resp.status == 400


async def test_synthesize_failure_is_500(client):
    with patch.object(server, "synthesize", side_effect=OSError("download failed")):
        resp = await client.post("/synthesize", json={"text": "Salut", "voice": "fr_FR-gilles-low"})
    assert resp.status == 500
    assert "download failed" in (await resp.json())["error"]


async def test_health(client):
    resp = await client.get("/health")
    assert resp.status == 200
