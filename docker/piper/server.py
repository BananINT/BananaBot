"""
server.py — Piper text-to-speech worker for BananaBot.

Runs inside the piper container. Provides:
  - POST /synthesize: {"text", "voice", "speaker", "length_scale",
    "noise_scale", "robot"} → audio/wav. `voice` is a Piper model id such as
    "fr_FR-gilles-low"; the bot's voice list (tools/speech_tools.py) is
    what decides which ones exist and how effect voices bend them. `robot`
    flattens the speech into a 90s desktop-assistant voice (see robotize).
  - GET /health.

Each voice is downloaded from Hugging Face the first time it's asked for,
into /voices, a volume, so an unused voice costs nothing and a used one
survives a rebuild.
"""
from __future__ import annotations

import asyncio
import io
import logging
import re
import threading
import urllib.request
import wave
from pathlib import Path
from typing import Any

from aiohttp import web

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("piper_server")

PORT = 8000
VOICES_DIR = Path("/voices")
PIPER_VOICES_URL = "https://huggingface.co/rhasspy/piper-voices/resolve/main"
# lang_REGION-name-quality, the shape of every Piper model id
VOICE_RE = re.compile(r"^[a-z]{2,3}_[A-Z]{2}-[A-Za-z0-9_]+-(x_low|low|medium|high)$")

# What robotize bends speech towards, measured off the TruVoice voice
# BonziBuddy used: a high, narrow pitch range, and 11 kHz audio.
ROBOT_PITCH_HZ = 200.0
ROBOT_KEEP_MELODY = 0.25  # 0 is one flat note, 1 leaves the melody alone
ROBOT_RATE = 11025
ROBOT_CUTOFF_HZ = 5000.0

_voices: dict[str, Any] = {}
_load_lock = threading.Lock()
# espeak-ng, which Piper phonemises with, keeps global state: one at a time.
_synth_lock = threading.Lock()


def voice_path(model: str) -> str:
    """Where a model lives in the piper-voices repo: fr_FR-gilles-low → fr/fr_FR/gilles/low/fr_FR-gilles-low."""
    lang, name, quality = model.split("-", 1)[0], model.split("-")[1], model.rsplit("-", 1)[1]
    return f"{lang.split('_')[0]}/{lang}/{name}/{quality}/{model}"


def _download(url: str, dest: Path, timeout: float) -> None:
    # Written whole then renamed: a download cut short must not leave a
    # truncated model that every later load trips over.
    partial = dest.with_name(dest.name + ".part")
    with urllib.request.urlopen(url, timeout=timeout) as resp:
        partial.write_bytes(resp.read())
    partial.replace(dest)


def _ensure_downloaded(model: str) -> tuple[Path, Path]:
    onnx_file = VOICES_DIR / f"{model}.onnx"
    json_file = VOICES_DIR / f"{model}.onnx.json"
    url = f"{PIPER_VOICES_URL}/{voice_path(model)}"
    if not json_file.exists():
        logger.info(f"Downloading Piper voice config for {model}...")
        _download(f"{url}.onnx.json", json_file, timeout=30.0)
    if not onnx_file.exists():
        logger.info(f"Downloading Piper voice model for {model} (~60MB)...")
        _download(f"{url}.onnx", onnx_file, timeout=120.0)
        logger.info(f"Downloaded Piper voice model to {onnx_file}")
    return onnx_file, json_file


def get_voice(model: str) -> Any:
    """The loaded PiperVoice for a model, downloading and loading it if necessary."""
    if (cached := _voices.get(model)) is not None:
        return cached
    with _load_lock:
        if (cached := _voices.get(model)) is not None:
            return cached
        from piper import PiperVoice

        onnx_file, json_file = _ensure_downloaded(model)
        voice = PiperVoice.load(str(onnx_file), config_path=str(json_file))
        _voices[model] = voice
        logger.info(f"Piper voice {model} loaded.")
        return voice


def robotize(wav_bytes: bytes) -> bytes:
    """Squeeze the melody towards one high note and dull the audio to 11 kHz:
    still a person's French, but read out by a 90s desktop assistant."""
    import numpy as np
    import pyworld

    with wave.open(io.BytesIO(wav_bytes), "rb") as src:
        rate = src.getframerate()
        samples = np.frombuffer(src.readframes(src.getnframes()), "<i2").astype(np.float64) / 32768

    f0, times = pyworld.harvest(samples, rate)
    voiced = f0 > 0
    if not voiced.any():  # nothing but pauses: no melody to flatten
        return wav_bytes
    spectrum = pyworld.cheaptrick(samples, f0, times, rate)
    aperiodicity = pyworld.d4c(samples, f0, times, rate)
    # Geometric mean and power law, because pitch is heard on a log scale.
    f0[voiced] = ROBOT_PITCH_HZ * (f0[voiced] / np.exp(np.log(f0[voiced]).mean())) ** ROBOT_KEEP_MELODY
    bent = pyworld.synthesize(f0, spectrum, aperiodicity, rate)

    # Low-passed and resampled in one go, by cutting the spectrum down to size.
    bins = np.fft.rfft(bent)
    bins /= np.sqrt(1 + (np.fft.rfftfreq(len(bent), 1 / rate) / ROBOT_CUTOFF_HZ) ** 4)
    out_len = int(len(bent) * ROBOT_RATE / rate)
    dulled = np.fft.irfft(bins[:out_len // 2 + 1], out_len)
    pcm = (dulled / (np.abs(dulled).max() + 1e-9) * 0.9 * 32767).astype("<i2").tobytes()

    out = io.BytesIO()
    with wave.open(out, "wb") as dst:
        dst.setnchannels(1)
        dst.setsampwidth(2)
        dst.setframerate(ROBOT_RATE)
        dst.writeframes(pcm)
    return out.getvalue()


def synthesize(text: str, model: str, speaker: int | None, length_scale: float | None,
               noise_scale: float | None, robot: bool = False) -> bytes:
    from piper import SynthesisConfig

    voice = get_voice(model)
    syn_config = SynthesisConfig(speaker_id=speaker, length_scale=length_scale, noise_scale=noise_scale)
    buf = io.BytesIO()
    with _synth_lock, wave.open(buf, "wb") as wav_file:
        voice.synthesize_wav(text, wav_file, syn_config=syn_config)
    return robotize(buf.getvalue()) if robot else buf.getvalue()


def _optional(body: dict, key: str, kind: type) -> Any:
    value = body.get(key)
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"'{key}' must be a number.")
    return kind(value)


async def handle_synthesize(request: web.Request) -> web.Response:
    try:
        body = await request.json()
        text = body.get("text")
        model = body.get("voice")
        if not isinstance(text, str) or not text.strip():
            raise ValueError("'text' must be a non-empty string.")
        if not isinstance(model, str) or not VOICE_RE.match(model):
            raise ValueError("'voice' must be a Piper model id such as fr_FR-gilles-low.")
        robot = body.get("robot", False)
        if not isinstance(robot, bool):
            raise ValueError("'robot' must be true or false.")
        args = (
            _optional(body, "speaker", int),
            _optional(body, "length_scale", float),
            _optional(body, "noise_scale", float),
            robot,
        )
    except ValueError as exc:  # json.JSONDecodeError is one too
        return web.json_response({"error": str(exc)}, status=400)

    try:
        data = await asyncio.to_thread(synthesize, text, model, *args)
    except Exception as exc:
        logger.exception(f"Synthesis failed for {model}")
        return web.json_response({"error": f"{type(exc).__name__}: {exc}"}, status=500)
    return web.Response(body=data, content_type="audio/wav")


async def handle_health(request: web.Request) -> web.Response:
    return web.json_response({"status": "ok", "loaded": sorted(_voices)})


def create_app() -> web.Application:
    app = web.Application()
    app.router.add_post("/synthesize", handle_synthesize)
    app.router.add_get("/health", handle_health)
    return app


if __name__ == "__main__":
    VOICES_DIR.mkdir(parents=True, exist_ok=True)
    web.run_app(create_app(), host="0.0.0.0", port=PORT, access_log=None)
