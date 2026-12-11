"""
Tests for Piper TTS speech tools.
"""
from __future__ import annotations

import os
from unittest.mock import AsyncMock, patch

import pytest

os.environ.setdefault("DISCORD_TOKEN", "x")
os.environ.setdefault("ADMIN_USER_ID", "1")

from bananabot.tools.speech_tools import (
    MAX_SPEECH_CHARS,
    speak,
    start_collecting,
    take_pending,
)


@pytest.fixture(autouse=True)
def collecting_context():
    start_collecting()
    yield
    take_pending()


@pytest.mark.asyncio
async def test_speak_empty_text():
    result = await speak("")
    assert "Error: no text provided" in result
    assert take_pending() == []

    result_whitespace = await speak("   \n\t  ")
    assert "Error: no text provided" in result_whitespace


@pytest.mark.asyncio
async def test_speak_success():
    fake_wav = b"RIFF....WAVEfmt ...."
    with patch("bananabot.tools.speech_tools.synthesize_speech", new_callable=AsyncMock) as mock_synth:
        mock_synth.return_value = fake_wav

        res = await speak("Bonjour le monde!")
        assert "[Spoke aloud: 'Bonjour le monde!' (audio attached to reply)]" in res

        pending = take_pending()
        assert len(pending) == 1
        assert pending[0].filename == "speech.wav"
        assert pending[0].data == fake_wav
        assert pending[0].text == "Bonjour le monde!"


@pytest.mark.asyncio
async def test_speak_truncation_when_too_long():
    long_text = "mot " * 300
    fake_wav = b"RIFFfake"
    with patch("bananabot.tools.speech_tools.synthesize_speech", new_callable=AsyncMock) as mock_synth:
        mock_synth.return_value = fake_wav

        res = await speak(long_text)
        assert "[Spoke aloud:" in res

        # Verify synthesize_speech was called with truncated text
        called_text = mock_synth.call_args[0][0]
        assert len(called_text) <= MAX_SPEECH_CHARS + 3


def _wav(rate: int = 22050) -> bytes:
    import io
    import wave

    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(b"\x00\x00" * 100)
    return buf.getvalue()


def _piper_response(status: int, **kwargs):
    import httpx

    return httpx.Response(status, request=httpx.Request("POST", "http://piper:8000/synthesize"), **kwargs)


def test_synthesis_asks_the_piper_worker():
    import io
    import wave

    from bananabot.tools.speech_tools import VOICES, _synthesize_sync

    with patch("bananabot.tools.speech_tools.httpx.post", return_value=_piper_response(200, content=_wav())) as post:
        data = _synthesize_sync("Je suis ton père", VOICES["demon"])

    assert post.call_args.args[0] == "http://piper:8000/synthesize"
    assert post.call_args.kwargs["json"] == {
        "text": "Je suis ton père",
        "voice": "fr_FR-tom-medium",
        "speaker": None,
        "length_scale": pytest.approx(1.15 * 0.68),
        "noise_scale": None,
        "robot": False,
    }
    # The pitch shift happens here, on the worker's plain WAV.
    with wave.open(io.BytesIO(data)) as w:
        assert w.getframerate() == int(22050 * 0.68)


@pytest.mark.parametrize("voice, model", [
    ("bonzi_tom", "fr_FR-tom-medium"),
    ("bonzi_gilles", "fr_FR-gilles-low"),
])
def test_robot_voices_ask_the_worker_to_flatten(voice, model):
    from bananabot.tools.speech_tools import VOICES, _synthesize_sync

    worker_wav = _wav()
    with patch("bananabot.tools.speech_tools.httpx.post", return_value=_piper_response(200, content=worker_wav)) as post:
        assert _synthesize_sync("Salut", VOICES[voice]) == worker_wav

    sent = post.call_args.kwargs["json"]
    assert sent["voice"] == model
    assert sent["robot"] is True


def test_synthesis_reports_the_workers_error():
    from bananabot.tools.speech_tools import VOICES, _synthesize_sync

    response = _piper_response(500, json={"error": "OSError: download failed"})
    with patch("bananabot.tools.speech_tools.httpx.post", return_value=response):
        with pytest.raises(RuntimeError, match="download failed"):
            _synthesize_sync("Salut", VOICES["gilles"])


def test_synthesis_names_an_unreachable_worker():
    import httpx

    from bananabot.tools.speech_tools import VOICES, _synthesize_sync

    with patch("bananabot.tools.speech_tools.httpx.post", side_effect=httpx.ConnectError("refused")):
        with pytest.raises(RuntimeError, match="http://piper:8000"):
            _synthesize_sync("Salut", VOICES["gilles"])


@pytest.mark.asyncio
async def test_speak_unknown_voice():
    result = await speak("Salut", voice="morgan_freeman")
    assert "Error: unknown voice" in result
    assert take_pending() == []


@pytest.mark.asyncio
async def test_speak_passes_voice():
    with patch("bananabot.tools.speech_tools.synthesize_speech", new_callable=AsyncMock) as mock_synth:
        mock_synth.return_value = b"RIFFfake"
        await speak("Je suis ton père", voice="demon")
        assert mock_synth.call_args[0][1] == "demon"


def test_voice_registry():
    from bananabot.engines.payloads import describe_tool
    from bananabot.tools.speech_tools import VOICES, resolve_voice

    assert resolve_voice(None) is VOICES["gilles"]
    assert resolve_voice(" Chipmunk ") is VOICES["chipmunk"]
    schema = describe_tool(speak)
    assert set(schema.parameters["properties"]["voice"]["enum"]) == set(VOICES)
    assert "chipmunk" in schema.description


def test_shift_pitch_relabels_sample_rate():
    import io
    import wave

    from bananabot.tools.speech_tools import _shift_pitch

    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(22050)
        w.writeframes(b"\x00\x00" * 100)
    with wave.open(io.BytesIO(_shift_pitch(buf.getvalue(), 1.5)), "rb") as r:
        assert r.getframerate() == 33075
        assert r.getnframes() == 100
