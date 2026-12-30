"""
The `speak` tool and the voices it offers. Spoken audio is attached to the reply
as speech.wav.

Voices are real Piper models (French by default, plus English, German and
Spanish) and a few "effect" voices built on top of them by bending speed
and pitch.
"""
from __future__ import annotations

from typing import Literal, NamedTuple

from bananabot.audio import speech_backends
from bananabot.interfaces.speech import VoiceSpec
from bananabot.log import get_logger
from bananabot.platform.capabilities import sends_files
from bananabot.tools.file_collector import AttachmentCollector, register_file_collector

log = get_logger(__name__)

MAX_SPEECH_CHARS = 1000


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
register_file_collector(_collector, order=50)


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


async def synthesize_speech(text: str, voice: str | None = None) -> bytes:
    """Synthesize text to WAV audio bytes asynchronously."""
    spec = resolve_voice(voice)
    if spec is None:
        raise ValueError(f"unknown voice '{voice}'. Available: {', '.join(VOICES)}")
    return await speech_backends.synthesize(text, spec)


async def test_piper_probe() -> tuple[bool, str]:
    """Speak a line with the default Piper voice, for the admin panel's Test."""
    import time

    from bananabot.audio.audio_state import get_default_voice

    voice = get_default_voice()
    start = time.perf_counter()
    try:
        data = await speech_backends.PIPER.synthesize("BananaBot speech test.", VOICES[voice])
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
