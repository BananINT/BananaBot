"""The speech backends, and the one that speaks a given line."""
from __future__ import annotations

from bananabot.audio.piper_speech import PiperSpeech
from bananabot.audio.provider_speech import ProviderSpeech
from bananabot.interfaces.speech import SpeechError, VoiceSpec
from bananabot.log import get_logger

log = get_logger(__name__)

PIPER = PiperSpeech()
PROVIDER = ProviderSpeech()


async def synthesize(text: str, spec: VoiceSpec) -> bytes:
    """WAV of `text`, from the backend the admin chose. A provider that fails,
    or can't do the voice, leaves it to Piper rather than to silence."""
    from bananabot.audio.audio_state import get_speech_backend

    if get_speech_backend() == "provider" and PROVIDER.supports(spec):
        try:
            return await PROVIDER.synthesize(text, spec)
        except SpeechError as exc:
            log.warning(f"Speech provider failed, falling back to Piper: {exc}")
    return await PIPER.synthesize(text, spec)
