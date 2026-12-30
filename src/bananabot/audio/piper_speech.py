"""Speech from Piper, which runs in the piper worker (docker/piper). It
downloads each model the first time it's used, so an unused voice costs
nothing."""
from __future__ import annotations

import asyncio
import io
import wave

import httpx

from bananabot.interfaces.speech import SpeechBackend, SpeechError, VoiceSpec
from bananabot.workers.services import CONNECT_TIMEOUT_SECONDS, get_service_url

# Long enough for the worker's first use of a voice, which downloads it
# (~60MB) before speaking; after that a line takes a fraction of a second.
PIPER_TIMEOUT_SECONDS = 180.0


class PiperSpeech(SpeechBackend):
    def supports(self, spec: VoiceSpec) -> bool:
        return True

    async def synthesize(self, text: str, spec: VoiceSpec) -> bytes:
        return await asyncio.to_thread(self.synthesize_sync, text, spec)

    def synthesize_sync(self, text: str, spec: VoiceSpec) -> bytes:
        """`synthesize`, blocking."""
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
            raise SpeechError(f"Piper worker unreachable at {url} ({type(exc).__name__})") from exc
        if resp.status_code != 200:
            try:
                detail = resp.json().get("error", resp.text)
            except ValueError:
                detail = resp.text
            raise SpeechError(f"Piper worker failed ({resp.status_code}): {detail}")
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
