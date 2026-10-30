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
    synthesize_speech,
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


@pytest.mark.asyncio
async def test_real_synthesis_if_voice_present():
    from pathlib import Path
    model_path = Path("data/piper/voices/fr_FR-gilles-low.onnx")
    if not model_path.exists():
        pytest.skip("Piper Gilles model not yet downloaded")

    # Real synthesis of a tiny phrase
    wav_bytes = await synthesize_speech("Salut!")
    assert wav_bytes.startswith(b"RIFF")
    assert len(wav_bytes) > 1000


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
    assert VOICES["northern"].path == (
        "en/en_GB/northern_english_male/medium/en_GB-northern_english_male-medium"
    )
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
