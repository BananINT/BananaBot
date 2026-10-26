"""
speech_tools.py — Text-to-speech tool using Piper TTS and the Gilles French voice.

Provides local, fast (~100-200ms) onnxruntime synthesis for the AI to speak
aloud in Discord replies or slash commands. Spoken audio is attached as a playable
speech.wav file in the Discord message.
"""
from __future__ import annotations

import asyncio
import io
import threading
import wave
from contextvars import ContextVar
from pathlib import Path
from typing import NamedTuple

import httpx

from bananabot.log import get_logger

log = get_logger(__name__)

VOICES_DIR = Path("data/piper/voices")
MODEL_NAME = "fr_FR-gilles-low"
ONNX_FILE = VOICES_DIR / f"{MODEL_NAME}.onnx"
JSON_FILE = VOICES_DIR / f"{MODEL_NAME}.onnx.json"

ONNX_URL = f"https://huggingface.co/rhasspy/piper-voices/resolve/main/fr/fr_FR/gilles/low/{MODEL_NAME}.onnx"
JSON_URL = f"https://huggingface.co/rhasspy/piper-voices/resolve/main/fr/fr_FR/gilles/low/{MODEL_NAME}.onnx.json"

MAX_SPEECH_CHARS = 1000

_voice_instance = None
_voice_lock = threading.Lock()


class SentSpeech(NamedTuple):
    filename: str
    data: bytes
    text: str


_pending: ContextVar[list[SentSpeech] | None] = ContextVar(
    "bananabot_pending_speech", default=None
)


def start_collecting() -> None:
    """Open a fresh holding area for this request."""
    _pending.set([])


def take_pending() -> list[SentSpeech]:
    """Hand over every speech file produced during this request, and reset."""
    speeches = _pending.get() or []
    _pending.set([])
    return speeches


def _hold(speech: SentSpeech) -> None:
    speeches = _pending.get()
    if speeches is None:
        log.warning("Speech generated with nothing collecting it; discarding.")
        return
    speeches.append(speech)


def _ensure_voice_downloaded() -> None:
    """Download the ONNX and JSON voice files from Hugging Face if not already present."""
    VOICES_DIR.mkdir(parents=True, exist_ok=True)
    if not JSON_FILE.exists():
        log.info(f"Downloading Piper voice config for {MODEL_NAME}...")
        resp = httpx.get(JSON_URL, follow_redirects=True, timeout=30.0)
        resp.raise_for_status()
        JSON_FILE.write_bytes(resp.content)

    if not ONNX_FILE.exists():
        log.info(f"Downloading Piper voice model for {MODEL_NAME} (~61MB)...")
        resp = httpx.get(ONNX_URL, follow_redirects=True, timeout=120.0)
        resp.raise_for_status()
        ONNX_FILE.write_bytes(resp.content)
        log.info(f"Downloaded Piper voice model to {ONNX_FILE}")


def get_voice():
    """Return the cached PiperVoice singleton, loading it if necessary."""
    global _voice_instance
    if _voice_instance is not None:
        return _voice_instance

    with _voice_lock:
        if _voice_instance is not None:
            return _voice_instance

        from piper import PiperVoice

        _ensure_voice_downloaded()
        log.info(f"Loading Piper voice from {ONNX_FILE}...")
        _voice_instance = PiperVoice.load(str(ONNX_FILE), config_path=str(JSON_FILE))
        log.info("Piper voice loaded successfully.")
        return _voice_instance


def _synthesize_sync(text: str) -> bytes:
    """Run synchronous Piper synthesis to WAV bytes."""
    voice = get_voice()
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wav_file:
        voice.synthesize_wav(text, wav_file)
    return buf.getvalue()


async def synthesize_speech(text: str) -> bytes:
    """Synthesize text to WAV audio bytes asynchronously."""
    return await asyncio.to_thread(_synthesize_sync, text)


async def speak(text: str) -> str:
    """
    Speak text aloud using a voice synthesizer.

    Synthesizes an audio voice note using the Gilles voice and attaches
    it directly to your Discord reply for users to play.
    Use this whenever you want to say something out loud, deliver a punchline with
    audio, speak in French, or leave an expressive spoken voice note.

    Args:
        text: The exact sentence or dialogue to speak aloud (max 1000 characters).
    """
    cleaned = (text or "").strip()
    if not cleaned:
        return "Error: no text provided to speak."

    if len(cleaned) > MAX_SPEECH_CHARS:
        cleaned = cleaned[:MAX_SPEECH_CHARS].rsplit(" ", 1)[0] + "..."

    try:
        audio_bytes = await synthesize_speech(cleaned)
        if not audio_bytes:
            return "Error: failed to generate audio from text."

        _hold(SentSpeech(filename="speech.wav", data=audio_bytes, text=cleaned))
        preview = cleaned.replace("\n", " ")
        if len(preview) > 60:
            preview = preview[:57] + "..."
        return f"[Spoke aloud: '{preview}' (audio attached to reply)]"
    except Exception as exc:
        log.error(f"Speech synthesis failed: {exc}", exc_info=True)
        return f"Error: speech synthesis failed: {exc}"
