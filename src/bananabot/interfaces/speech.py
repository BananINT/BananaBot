"""Text to speech: the voices, and the backends that speak them
(`audio/speech_backends.py` picks one)."""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass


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


class SpeechError(RuntimeError):
    """A backend couldn't speak; the message says why."""


class SpeechBackend(ABC):
    @abstractmethod
    def supports(self, spec: VoiceSpec) -> bool:
        """Whether this backend can sound like `spec`."""

    @abstractmethod
    async def synthesize(self, text: str, spec: VoiceSpec) -> bytes:
        """`text` in that voice, speed and pitch, as WAV bytes. Raises
        `SpeechError`."""
