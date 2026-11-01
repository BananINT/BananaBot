"""
audio_state.py — admin choices for audio, all set from the admin panel's
🔊 Audio tab and persisted via `persisted_state.py` into data/config.json.

  - transcription: turn audio attachments into transcripts at all. Off
    means clips reach the model as a named file it can't hear, and nothing
    is sent to the Transcription provider.
  - auto_transcribe: reply under every voice message with its transcript,
    unprompted. Off by default: it's the bot talking in channels nobody
    asked it to.
  - voice_replies: answer a voice message with a spoken reply as well.
  - speech backend: local Piper, or the Speech provider target.
  - default voice: which Piper voice speaks when nobody picks one.
  - provider voice: the voice name sent to the Speech provider.
"""
from __future__ import annotations

from bananabot.log import get_logger
from bananabot.persisted_state import create_persisted_flag, load_str, save_str

log = get_logger(__name__)

is_transcription_enabled, set_transcription_enabled = create_persisted_flag(
    "audio_transcription_enabled", default=True, label="Audio transcription"
)

is_auto_transcribe_enabled, set_auto_transcribe_enabled = create_persisted_flag(
    "audio_auto_transcribe_enabled", default=False, label="Voice message auto-transcription"
)

is_voice_replies_enabled, set_voice_replies_enabled = create_persisted_flag(
    "audio_voice_replies_enabled", default=True, label="Spoken replies to voice messages"
)

SPEECH_BACKENDS = ("piper", "provider")
DEFAULT_PROVIDER_VOICE = "alloy"

_KEY_BACKEND = "speech_backend"
_KEY_DEFAULT_VOICE = "speech_default_voice"
_KEY_PROVIDER_VOICE = "speech_provider_voice"


def _load_choice(key: str, default: str, valid: tuple[str, ...] | None = None) -> str:
    raw = load_str(key, default=default).strip()
    return raw if raw and (valid is None or raw in valid) else default


_backend = _load_choice(_KEY_BACKEND, "piper", SPEECH_BACKENDS)
_default_voice = _load_choice(_KEY_DEFAULT_VOICE, "")
_provider_voice = _load_choice(_KEY_PROVIDER_VOICE, DEFAULT_PROVIDER_VOICE)


def get_speech_backend() -> str:
    return _backend


def set_speech_backend(backend: str) -> None:
    global _backend
    if backend not in SPEECH_BACKENDS:
        raise ValueError(f"Invalid speech backend '{backend}'. Must be one of {SPEECH_BACKENDS}")
    _backend = backend
    save_str(_KEY_BACKEND, backend)
    log.info(f"🗣️ Speech backend set to '{backend}' by admin.")


def toggle_speech_backend() -> str:
    set_speech_backend("provider" if _backend == "piper" else "piper")
    return _backend


def get_default_voice() -> str:
    """The admin's default Piper voice, or the code default when unset/unknown."""
    from bananabot.tools.speech_tools import DEFAULT_VOICE, VOICES

    return _default_voice if _default_voice in VOICES else DEFAULT_VOICE


def set_default_voice(name: str) -> None:
    global _default_voice
    from bananabot.tools.speech_tools import VOICES

    if name and name not in VOICES:
        raise ValueError(f"Unknown voice '{name}'.")
    _default_voice = name
    save_str(_KEY_DEFAULT_VOICE, name)
    log.info(f"🗣️ Default voice set to '{name or 'code default'}' by admin.")


def get_provider_voice() -> str:
    return _provider_voice


def set_provider_voice(name: str) -> None:
    """Set the Speech provider's voice; empty restores the code default."""
    global _provider_voice
    _provider_voice = name.strip() or DEFAULT_PROVIDER_VOICE
    save_str(_KEY_PROVIDER_VOICE, name.strip())
    log.info(f"🗣️ Speech provider voice set to '{_provider_voice}' by admin.")
