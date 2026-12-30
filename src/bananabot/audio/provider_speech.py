"""Speech from the Speech provider target, in the admin's provider voice.
Effect voices bend that audio the same way as Piper's."""
from __future__ import annotations

import asyncio
import io
import wave

from bananabot.interfaces.speech import SpeechBackend, SpeechError, VoiceSpec


class ProviderSpeech(SpeechBackend):
    def supports(self, spec: VoiceSpec) -> bool:
        # The Piper worker does the robot flattening as it synthesises, so
        # there is no provider audio to bend.
        return not spec.robot

    async def synthesize(self, text: str, spec: VoiceSpec) -> bytes:
        from bananabot.audio import audio
        from bananabot.audio.audio_state import get_provider_voice

        try:
            # Piper's length_scale is "slower when bigger"; the provider's
            # speed is the opposite, and the pitch compensation is the same.
            data = await audio.synthesize_with_provider(
                text, get_provider_voice(), speed=1.0 / (spec.speed * spec.pitch)
            )
            return await asyncio.to_thread(_provider_wav, data, spec.pitch)
        except audio.AudioError as exc:
            raise SpeechError(str(exc)) from exc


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
