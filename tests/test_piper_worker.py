"""
Tests for the Piper worker (docker/piper). Piper itself is mocked, so these
run without it installed.
"""
from __future__ import annotations

import importlib.util
import io
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import MagicMock, patch
import wave

from aiohttp.test_utils import TestClient, TestServer
import numpy as np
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
    synth.assert_called_once_with("Salut", "fr_FR-upmc-medium", 1, 1.3, None, False)


async def test_synthesize_passes_robot(client):
    with patch.object(server, "synthesize", return_value=b"RIFFwav") as synth:
        resp = await client.post("/synthesize", json={"text": "Salut", "voice": "fr_FR-tom-medium", "robot": True})
    assert resp.status == 200
    synth.assert_called_once_with("Salut", "fr_FR-tom-medium", None, None, None, True)


def _tone_wav(rate: int = 22050, seconds: float = 1.0) -> bytes:
    times = np.arange(int(rate * seconds)) / rate
    pcm = (np.sin(2 * np.pi * 120 * times) * 20000).astype("<i2").tobytes()
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(pcm)
    return buf.getvalue()


def _fake_pyworld(f0: list[float]) -> SimpleNamespace:
    # The real pyworld only lives in the worker's image.
    return SimpleNamespace(
        harvest=lambda samples, rate: (np.array(f0), np.zeros(len(f0))),
        cheaptrick=lambda *a: "spectrum",
        d4c=lambda *a: "aperiodicity",
        synthesize=MagicMock(side_effect=lambda f0, sp, ap, rate: np.sin(np.arange(rate) / 10.0)),
    )


def test_robotize_flattens_the_melody_and_dulls_to_11khz():
    # Two octaves apart either side of the mean, with a pause between.
    fake = _fake_pyworld([100.0, 0.0, 400.0])
    with patch.dict(sys.modules, {"pyworld": fake}):
        data = server.robotize(_tone_wav())

    f0 = fake.synthesize.call_args.args[0]
    assert f0[1] == 0.0  # a pause stays a pause
    # 4x either way shrinks to 4 ** 0.25 ≈ 1.41x, around the robot's note.
    assert f0[0] == pytest.approx(server.ROBOT_PITCH_HZ / 2 ** 0.25)
    assert f0[2] == pytest.approx(server.ROBOT_PITCH_HZ * 2 ** 0.25)
    with wave.open(io.BytesIO(data)) as w:
        assert w.getframerate() == server.ROBOT_RATE
        assert w.getnchannels() == 1
        assert w.getnframes() == server.ROBOT_RATE


def test_robotize_leaves_pure_silence_alone():
    wav_bytes = _tone_wav()
    fake = _fake_pyworld([0.0, 0.0])
    with patch.dict(sys.modules, {"pyworld": fake}):
        assert server.robotize(wav_bytes) == wav_bytes
    fake.synthesize.assert_not_called()


@pytest.mark.parametrize("body", [
    {"text": "", "voice": "fr_FR-gilles-low"},
    {"text": "Salut", "voice": "../../etc/passwd"},
    {"text": "Salut", "voice": "fr_FR-gilles-low", "speaker": "one"},
    {"text": "Salut", "voice": "fr_FR-gilles-low", "length_scale": True},
    {"text": "Salut", "voice": "fr_FR-gilles-low", "robot": "yes"},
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
