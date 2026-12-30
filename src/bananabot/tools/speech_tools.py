"""
speech_tools.py — Text-to-speech tool using Piper TTS.

Provides local, fast (~100-200ms) onnxruntime synthesis for the AI to speak
aloud in Discord replies or slash commands. Spoken audio is attached as a playable
speech.wav file in the Discord message.

Voices are real Piper models (French by default, plus English, German and
Spanish) and a few "effect" voices built on top of them by bending speed
and pitch. Piper itself runs in the piper worker (docker/piper, see
services.py), which downloads each model the first time it's used, so an
unused voice costs nothing.

When the admin panel's speech backend is "provider", the words are spoken
by the Speech provider target instead (audio.synthesize_with_provider), in
the admin's provider voice; effect voices still bend that audio the same
way. A provider that fails falls back to Piper rather than to silence.
Robot voices are the exception and always use Piper: the worker does the
flattening as it synthesises, so it has no provider audio to bend.
"""
from __future__ import annotations

import asyncio
import io
import wave
from dataclasses import dataclass
from typing import Literal, NamedTuple

import httpx

from bananabot.log import get_logger
from bananabot.platform.capabilities import sends_files
from bananabot.workers.services import CONNECT_TIMEOUT_SECONDS, get_service_url
from bananabot.tools.file_collector import AttachmentCollector, register_collector_starter

log = get_logger(__name__)

MAX_SPEECH_CHARS = 1000
# Long enough for the worker's first use of a voice, which downloads it
# (~60MB) before speaking; after that a line takes a fraction of a second.
PIPER_TIMEOUT_SECONDS = 180.0


@dataclass(frozen=True)
class VoiceSpec:
    model: str  # Piper model id, e.g. "fr_FR-gilles-low"
    label: str  # shown to users and to the model
    speaker: int | None = None  # for multi-speaker models
    # Played back `pitch` times faster than synthesised, which raises the
    # pitch; `length_scale` is set to match so the speech rate stays sane.
    pitch: float = 1.0
    # >1 is slower, <1 faster. Multiplied with the pitch compensation.
    speed: float = 1.0
    noise: float | None = None  # Piper noise_scale: higher is wobblier
    robot: bool = False  # flattened to a 90s desktop-assistant voice by the worker


VoiceName = Literal[
    "gilles", "siwis", "tom", "jessica", "pierre",
    "lessac", "ryan", "alan", "northern", "thorsten", "davefx",
    "chipmunk", "demon", "drunk", "hype", "narrator",
    "bonzi_tom", "bonzi_gilles",
]

VOICES: dict[str, VoiceSpec] = {
    # French
    "gilles": VoiceSpec("fr_FR-gilles-low", "Gilles (FR, male, the classic)"),
    "siwis": VoiceSpec("fr_FR-siwis-medium", "Siwis (FR, female)"),
    "tom": VoiceSpec("fr_FR-tom-medium", "Tom (FR, male)"),
    "jessica": VoiceSpec("fr_FR-upmc-medium", "Jessica (FR, female)", speaker=0),
    "pierre": VoiceSpec("fr_FR-upmc-medium", "Pierre (FR, male)", speaker=1),
    # Other languages
    "lessac": VoiceSpec("en_US-lessac-medium", "Lessac (EN-US, female)"),
    "ryan": VoiceSpec("en_US-ryan-medium", "Ryan (EN-US, male)"),
    "alan": VoiceSpec("en_GB-alan-medium", "Alan (EN-GB, male)"),
    "northern": VoiceSpec("en_GB-northern_english_male-medium", "Northern English lad (EN-GB)"),
    "thorsten": VoiceSpec("de_DE-thorsten-medium", "Thorsten (DE, male)"),
    "davefx": VoiceSpec("es_ES-davefx-medium", "Davefx (ES, male)"),
    # Effects (French base voices)
    "chipmunk": VoiceSpec("fr_FR-siwis-medium", "Chipmunk (FR, helium squeak)", pitch=1.6),
    "demon": VoiceSpec("fr_FR-tom-medium", "Demon (FR, deep and slow)", pitch=0.68, speed=1.15),
    "drunk": VoiceSpec("fr_FR-gilles-low", "Drunk (FR, slurred and wobbly)", pitch=0.92, speed=1.45, noise=1.1),
    "hype": VoiceSpec("fr_FR-tom-medium", "Hype (FR, fast hype announcer)", pitch=1.12, speed=0.75),
    "narrator": VoiceSpec("fr_FR-upmc-medium", "Narrator (FR, slow and dramatic)", speaker=1, pitch=0.85, speed=1.3),
    "bonzi_tom": VoiceSpec("fr_FR-tom-medium", "Bonzi Tom (FR, flat retro robot)", robot=True),
    "bonzi_gilles": VoiceSpec("fr_FR-gilles-low", "Bonzi Gilles (FR, flat retro robot)", robot=True),
}
DEFAULT_VOICE = "gilles"

class SentSpeech(NamedTuple):
    filename: str
    data: bytes
    text: str


_collector = AttachmentCollector[SentSpeech]("speech")
register_collector_starter(_collector.start)


def start_collecting() -> None:
    """Open a fresh holding area for this request."""
    _collector.start()


def take_pending() -> list[SentSpeech]:
    """Hand over every speech file produced during this request, and reset."""
    return _collector.take()


def _hold(speech: SentSpeech) -> None:
    _collector.hold(speech)


def resolve_voice(name: str | None) -> VoiceSpec | None:
    """The spec for a voice name, case- and space-insensitive; None if unknown.
    No name means the admin's default voice."""
    from bananabot.audio.audio_state import get_default_voice

    key = (name or get_default_voice()).strip().lower().replace(" ", "_").replace("-", "_")
    return VOICES.get(key)


def _synthesize_sync(text: str, spec: VoiceSpec) -> bytes:
    """Piper synthesis to WAV bytes, on the piper worker. Blocking."""
    url = f"{get_service_url('piper')}/synthesize"
    payload = {
        "text": text,
        "voice": spec.model,
        "speaker": spec.speaker,
        # Pitch is raised by playing back faster, which also speeds speech
        # up by the same factor; synthesising that much slower cancels it.
        "length_scale": spec.speed * spec.pitch,
        "noise_scale": spec.noise,
        "robot": spec.robot,
    }
    timeout = httpx.Timeout(PIPER_TIMEOUT_SECONDS, connect=CONNECT_TIMEOUT_SECONDS)
    try:
        resp = httpx.post(url, json=payload, timeout=timeout)
    except httpx.TransportError as exc:
        raise RuntimeError(f"Piper worker unreachable at {url} ({type(exc).__name__})") from exc
    if resp.status_code != 200:
        try:
            detail = resp.json().get("error", resp.text)
        except ValueError:
            detail = resp.text
        raise RuntimeError(f"Piper worker failed ({resp.status_code}): {detail}")
    data = resp.content
    return _shift_pitch(data, spec.pitch) if spec.pitch != 1.0 else data


def _shift_pitch(wav_bytes: bytes, factor: float) -> bytes:
    """Same samples, labelled with a different sample rate: the cheapest pitch
    shift there is, and the chipmunk/demon sound is exactly the point."""
    with wave.open(io.BytesIO(wav_bytes), "rb") as src:
        params = src.getparams()
        frames = src.readframes(src.getnframes())
    out = io.BytesIO()
    with wave.open(out, "wb") as dst:
        dst.setnchannels(params.nchannels)
        dst.setsampwidth(params.sampwidth)
        dst.setframerate(int(params.framerate * factor))
        dst.writeframes(frames)
    return out.getvalue()


def _provider_wav(data: bytes, pitch: float) -> bytes:
    """Provider audio as plain 16-bit WAV, pitch-shifted like Piper's.

    Re-encoded rather than passed through: providers' WAVs are often
    streamed with placeholder sizes in the header, which `wave` and some
    Discord clients refuse, and the pitch trick needs PCM to relabel anyway.
    """
    import numpy as np

    from bananabot.audio.audio import decode

    decoded = decode(data, rate=24_000, channels=1)
    pcm = (np.clip(decoded.samples[0], -1.0, 1.0) * 32767).astype("<i2").tobytes()
    out = io.BytesIO()
    with wave.open(out, "wb") as dst:
        dst.setnchannels(1)
        dst.setsampwidth(2)
        dst.setframerate(int(decoded.rate * pitch))
        dst.writeframes(pcm)
    return out.getvalue()


async def synthesize_speech(text: str, voice: str | None = None) -> bytes:
    """Synthesize text to WAV audio bytes asynchronously."""
    from bananabot.audio.audio import AudioError, synthesize_with_provider
    from bananabot.audio.audio_state import get_provider_voice, get_speech_backend

    spec = resolve_voice(voice)
    if spec is None:
        raise ValueError(f"unknown voice '{voice}'. Available: {', '.join(VOICES)}")
    if get_speech_backend() == "provider" and not spec.robot:
        try:
            # Piper's length_scale is "slower when bigger"; the provider's
            # speed is the opposite, and the pitch compensation is the same.
            data = await synthesize_with_provider(
                text, get_provider_voice(), speed=1.0 / (spec.speed * spec.pitch)
            )
            return await asyncio.to_thread(_provider_wav, data, spec.pitch)
        except AudioError as exc:
            log.warning(f"Speech provider failed, falling back to Piper: {exc}")
    return await asyncio.to_thread(_synthesize_sync, text, spec)


async def test_piper_probe() -> tuple[bool, str]:
    """Speak a line with the default Piper voice, for the admin panel's Test."""
    import time

    from bananabot.audio.audio_state import get_default_voice

    voice = get_default_voice()
    start = time.perf_counter()
    try:
        data = await asyncio.to_thread(_synthesize_sync, "BananaBot speech test.", VOICES[voice])
    except Exception as exc:
        return False, f"Piper Failed with voice {voice}.\n• Error: {exc}"
    latency_ms = (time.perf_counter() - start) * 1000.0
    return True, f"Piper OK: voice {voice} spoke in {latency_ms:.0f}ms ({len(data) // 1024} KB)."


@sends_files
async def speak(text: str, voice: VoiceName | None = None) -> str:
    # Docstring is generated from VOICES below the function.
    cleaned = (text or "").strip()
    if not cleaned:
        return "Error: no text provided to speak."

    if len(cleaned) > MAX_SPEECH_CHARS:
        cleaned = cleaned[:MAX_SPEECH_CHARS].rsplit(" ", 1)[0] + "..."

    try:
        spec = resolve_voice(voice)
        if spec is None:
            return f"Error: unknown voice '{voice}'. Available voices: {', '.join(VOICES)}"
        audio_bytes = await synthesize_speech(cleaned, voice)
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


# The voice names reach the model as the parameter's enum; only what the names
# don't say is spelled out here.
VOICE_NOTE = (
    "Voices: lessac and ryan are American English, alan and northern British, "
    "thorsten German, davefx Spanish; the rest are French, and from chipmunk on "
    "they are effects."
)

speak.__doc__ = f"""
Say something aloud and attach it to your reply as a voice note.

Pick a voice that fits the language and the joke. {VOICE_NOTE}

Args:
    text: The exact sentence or dialogue to speak aloud (max 1000 characters), in the voice's language.
    voice: Which voice speaks it (omit for the server's default voice).
"""
