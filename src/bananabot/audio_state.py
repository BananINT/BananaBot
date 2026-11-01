"""
audio_state.py — admin toggle for transcribing audio attachments.

On by default; off means voice messages, audio files and video soundtracks
reach the model as a named clip it can't hear, and nothing is sent to the
Transcription provider. Persisted via `persisted_state.py` into
data/config.json, like every other admin toggle.
"""
from __future__ import annotations

from bananabot.persisted_state import create_persisted_flag

is_transcription_enabled, set_transcription_enabled = create_persisted_flag(
    "audio_transcription_enabled", default=True, label="Audio transcription"
)
