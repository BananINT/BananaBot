"""
audio.py — everything the bot does to sound, in one place.

Four jobs, all built on PyAV's bundled FFmpeg libraries (the same ones that
decode video frames in attachments.py), so none of them needs an ffmpeg
binary or a system libopus on the host:

  - decode: any audio or video container to PCM, bounded by a length cap.
  - transcribe: speech to text through the configured Transcription
    provider (an OpenAI-compatible /v1/audio/transcriptions).
  - effects: named libavfilter chains (nightcore, reverb, robot, ...) applied
    to a clip and encoded back to MP3.
  - tunes: a small synth that turns note text ("C4/8 E4/8 G4/4") into audio.

Plus `opus_packets`, which pre-encodes a clip into the 20 ms Opus frames a
Discord voice channel wants (cogs/voice.py).

Everything here except transcribe is blocking and CPU-bound: call it
through asyncio.to_thread.
"""
from __future__ import annotations

import io
import math
import re
from collections import OrderedDict
from dataclasses import dataclass, field
from fractions import Fraction
from typing import Any, Iterator

import numpy as np

from bananabot.config import config
from bananabot.log import get_logger

log = get_logger(__name__)

# Whisper's native input, and what most speech models resample to anyway.
WHISPER_RATE = 16_000

# Everything played or effected is worked on at Discord's own rate, so voice
# playback needs no resample on the way out.
WORK_RATE = 48_000

# 20 ms at 48 kHz: the only Opus frame size a Discord voice socket takes.
OPUS_FRAME_SAMPLES = 960

AUDIO_EXTENSIONS = (
    ".mp3", ".wav", ".ogg", ".oga", ".opus", ".flac", ".m4a", ".aac",
    ".wma", ".aif", ".aiff", ".weba", ".amr", ".3gp", ".mka",
)


class AudioError(Exception):
    """A failure worth telling the model or user about in plain words."""


def is_audio_name(filename: str, content_type: str | None = None) -> bool:
    ctype = (content_type or "").lower()
    return ctype.startswith("audio/") or filename.lower().endswith(AUDIO_EXTENSIONS)


def format_seconds(seconds: float) -> str:
    """`0:07`, or `1:02:07` once there are hours to say."""
    total = int(seconds)
    hours, rest = divmod(total, 3600)
    minutes, secs = divmod(rest, 60)
    if hours:
        return f"{hours}:{minutes:02d}:{secs:02d}"
    return f"{minutes}:{secs:02d}"


# ── Decoding ──────────────────────────────────────────────────────────────────


@dataclass
class Decoded:
    samples: np.ndarray  # float32, shape (channels, n)
    rate: int
    truncated: bool = False  # the source ran past the cap and was cut

    @property
    def seconds(self) -> float:
        return self.samples.shape[1] / self.rate


def has_audio_stream(data: bytes) -> bool:
    try:
        import av

        with av.open(io.BytesIO(data)) as container:
            return bool(container.streams.audio)
    except Exception:
        return False


def decode(
    data: bytes,
    *,
    rate: int = WORK_RATE,
    channels: int = 1,
    max_seconds: float | None = None,
) -> Decoded:
    """The first audio stream of `data` as float32 PCM.

    Stops pulling frames at `max_seconds` instead of decoding the whole file
    and slicing it: a three-hour podcast would otherwise be a few GB of floats
    before the cap had a say.
    """
    import av

    layout = "mono" if channels == 1 else "stereo"
    limit = int(max_seconds * rate) if max_seconds else None
    chunks: list[np.ndarray] = []
    total = 0
    truncated = False
    try:
        with av.open(io.BytesIO(data)) as container:
            stream = next(iter(container.streams.audio), None)
            if stream is None:
                raise AudioError("the file holds no audio")
            resampler = av.AudioResampler(format="fltp", layout=layout, rate=rate)
            for frame in container.decode(stream):
                for out in resampler.resample(frame):
                    chunks.append(out.to_ndarray())
                    total += out.samples
                if limit is not None and total >= limit:
                    truncated = True
                    break
            else:
                for out in resampler.resample(None):
                    chunks.append(out.to_ndarray())
    except av.FFmpegError as exc:
        raise AudioError(f"the audio could not be decoded ({exc})")

    if not chunks:
        raise AudioError("the audio stream is empty")
    samples = np.concatenate(chunks, axis=1).astype(np.float32)
    if limit is not None and samples.shape[1] > limit:
        samples = samples[:, :limit]
    return Decoded(samples, rate, truncated)


# ── Encoding ──────────────────────────────────────────────────────────────────


def _frames(samples: np.ndarray, rate: int, size: int = 1152) -> Iterator[Any]:
    """Planar float frames of `size` samples, timestamped, ready to encode."""
    import av

    layout = "mono" if samples.shape[0] == 1 else "stereo"
    for start in range(0, samples.shape[1], size):
        chunk = np.ascontiguousarray(samples[:, start:start + size], dtype=np.float32)
        frame = av.AudioFrame.from_ndarray(chunk, format="fltp", layout=layout)
        frame.sample_rate = rate
        frame.pts = start
        frame.time_base = Fraction(1, rate)
        yield frame


def encode_mp3(samples: np.ndarray, rate: int, bitrate: int = 160_000) -> bytes:
    """PCM to MP3: plays inline everywhere Discord does, at a tenth of WAV's size."""
    import av

    samples = np.clip(samples, -1.0, 1.0)
    buf = io.BytesIO()
    with av.open(buf, mode="w", format="mp3") as container:
        stream = container.add_stream("libmp3lame", rate=rate)
        stream.layout = "mono" if samples.shape[0] == 1 else "stereo"
        stream.bit_rate = bitrate
        for frame in _frames(samples, rate):
            for packet in stream.encode(frame):
                container.mux(packet)
        for packet in stream.encode(None):
            container.mux(packet)
    return buf.getvalue()


def opus_packets(
    data: bytes, max_seconds: float | None = None, volume: float = 1.0
) -> tuple[list[bytes], bool]:
    """A clip as raw 20 ms Opus packets for a Discord voice socket, and
    whether it was cut at `max_seconds`.

    Encoded here with PyAV's bundled libopus rather than handed to
    discord.py as PCM, because discord.py's own encoder loads the system
    libopus through ctypes — one more shared library the host would have to
    carry for no gain.
    """
    import av

    decoded = decode(data, rate=WORK_RATE, channels=2, max_seconds=max_seconds)
    codec = av.CodecContext.create("libopus", "w")
    codec.sample_rate = WORK_RATE
    codec.layout = "stereo"
    codec.format = av.AudioFormat("flt")
    codec.bit_rate = 128_000
    codec.options = {"application": "audio", "frame_duration": "20"}
    codec.open()

    interleaved = np.clip(decoded.samples * volume, -1.0, 1.0).T.reshape(1, -1)
    packets: list[bytes] = []
    for start in range(0, decoded.samples.shape[1], OPUS_FRAME_SAMPLES):
        chunk = interleaved[:, start * 2:(start + OPUS_FRAME_SAMPLES) * 2]
        if chunk.shape[1] < OPUS_FRAME_SAMPLES * 2:
            # libopus wants whole frames; pad the tail with silence.
            chunk = np.pad(chunk, ((0, 0), (0, OPUS_FRAME_SAMPLES * 2 - chunk.shape[1])))
        frame = av.AudioFrame.from_ndarray(
            np.ascontiguousarray(chunk, dtype=np.float32), format="flt", layout="stereo"
        )
        frame.sample_rate = WORK_RATE
        frame.pts = start
        frame.time_base = Fraction(1, WORK_RATE)
        packets.extend(bytes(p) for p in codec.encode(frame))
    packets.extend(bytes(p) for p in codec.encode(None))
    return packets, decoded.truncated


# ── Transcription ─────────────────────────────────────────────────────────────
#
# Done by whichever server the Transcription target points at (admin panel,
# router_state), over the OpenAI-compatible /v1/audio/transcriptions: OpenAI
# itself, a self-hosted Whisper server (speaches, whisper.cpp's server,
# LocalAI), or a gateway in front of them. The clip is cut to the length cap
# and re-encoded small here first, so a 40 MB video costs the upload of a few
# hundred KB of speech rather than the whole file.

_transcription_client: Any = None

# OmniRoute's answer when the model's `provider/` prefix names no audio
# provider it will route to. For a custom node (Unsloth, llama.cpp, …) that
# means the node isn't eligible for its audio routes: OmniRoute only offers
# loopback and Docker-network nodes there unless its "remote provider nodes
# for audio" feature flag is on.
_GATEWAY_UNROUTABLE = "Use format: provider/model"


def _service_error(kind: str, exc: Exception) -> AudioError:
    message = f"the {kind} service failed ({exc})"
    if _GATEWAY_UNROUTABLE in str(exc):
        message += (
            ". OmniRoute couldn't route this model to an audio provider. If it comes from a "
            "custom node such as Unsloth, enable AUDIO_REMOTE_PROVIDER_NODES in OmniRoute's "
            "feature flags, or point this target straight at the node in /admin panel"
        )
    return AudioError(message)


def _get_transcription_client() -> Any:
    global _transcription_client
    if _transcription_client is None:
        from openai import AsyncOpenAI

        _transcription_client = AsyncOpenAI(
            max_retries=0,
            api_key=config.transcription.api_key or "none",
            base_url=config.transcription.base_url,
            timeout=300.0,
        )
        if config.transcription != config.chat:
            log.info(f"Transcription endpoint: {config.transcription.base_url}")
    return _transcription_client


# Statuses a server answers verbose_json with when it means "not that
# format" rather than "not at all": unsupported (400/422), or not
# implemented for this model (501).
_FORMAT_REFUSALS = frozenset({400, 422, 501})

# (base_url, model) pairs known to refuse verbose_json without a language.
_no_verbose_json: set[tuple[str, str]] = set()


def reset_transcription_client() -> None:
    """Drop the cached client so a change to config.transcription takes effect."""
    global _transcription_client
    _transcription_client = None
    _no_verbose_json.clear()


@dataclass
class Segment:
    start: float
    end: float
    text: str


@dataclass
class Transcript:
    language: str
    seconds: float  # how much audio was transcribed
    truncated: bool  # the source was longer than max_transcription_seconds
    segments: list[Segment] = field(default_factory=list)

    @property
    def text(self) -> str:
        return " ".join(s.text for s in self.segments).strip()

    def timestamped(self) -> str:
        return "\n".join(
            f"[{format_seconds(s.start)}] {s.text}" for s in self.segments
        ).strip()

    def header(self) -> str:
        cut = f", first {format_seconds(self.seconds)} only" if self.truncated else ""
        lang = f", language: {self.language}" if self.language else ""
        return f"[{format_seconds(self.seconds)} of audio{lang}{cut}]"


def prepare_for_transcription(data: bytes) -> tuple[bytes, float, bool]:
    """`data` as a small mono MP3 cut to the length cap, its length, and
    whether it was cut. Blocking: run through asyncio.to_thread."""
    decoded = decode(
        data, rate=WHISPER_RATE, channels=1,
        max_seconds=config.max_transcription_seconds,
    )
    # 16 kHz mono at 48 kbps: everything Whisper-class models listen to, at
    # ~6 KB a second.
    return encode_mp3(decoded.samples, WHISPER_RATE, bitrate=48_000), decoded.seconds, decoded.truncated


def _segments(response: Any) -> list[Segment]:
    raw = getattr(response, "segments", None) or []
    segments = []
    for seg in raw:
        get = seg.get if isinstance(seg, dict) else (lambda k, _s=seg: getattr(_s, k, None))
        text = (get("text") or "").strip()
        if text:
            segments.append(Segment(float(get("start") or 0), float(get("end") or 0), text))
    if not segments:
        text = (getattr(response, "text", None) or "").strip()
        if text:
            segments.append(Segment(0.0, 0.0, text))
    return segments


async def transcribe(data: bytes, language: str | None = None) -> Transcript:
    """Speech in `data` (any audio or video container) as text."""
    import asyncio

    import openai

    clip, seconds, truncated = await asyncio.to_thread(prepare_for_transcription, data)
    client = _get_transcription_client()
    request: dict[str, Any] = {
        "model": config.transcription_model,
        "file": ("audio.mp3", clip, "audio/mpeg"),
    }
    if language:
        request["language"] = language
    # verbose_json carries segment timestamps and the detected language; not
    # every server offers it — OpenAI's gpt-4o-transcribe models refuse it
    # with a 400, and Unsloth's local engine with a 501 unless told the
    # language — so plain json is the fallback rather than a failure. A
    # server that refused once is remembered, so later clips cost one
    # request instead of two.
    capability_key = (config.transcription.base_url, config.transcription_model)
    verbose = capability_key not in _no_verbose_json
    try:
        try:
            response = await client.audio.transcriptions.create(
                **request, response_format="verbose_json" if verbose else "json"
            )
        except openai.APIStatusError as exc:
            if not verbose or exc.status_code not in _FORMAT_REFUSALS:
                raise
            response = await client.audio.transcriptions.create(**request, response_format="json")
            if not language:
                _no_verbose_json.add(capability_key)
                log.info(
                    f"{config.transcription.base_url} won't give verbose_json for "
                    f"'{config.transcription_model}' (HTTP {exc.status_code}); using json from now on."
                )
    except openai.APIError as exc:
        raise _service_error("transcription", exc)
    except Exception as exc:
        raise AudioError(f"the transcription service could not be reached ({type(exc).__name__}: {exc})")

    return Transcript(
        language=getattr(response, "language", None) or language or "",
        seconds=seconds,
        truncated=truncated,
        segments=_segments(response),
    )


# One transcript per attachment id. The same voice message is reached by the
# attachment pipeline, auto-transcription, reactions, context menus and the
# transcribe_audio tool — often several of them for one clip — and each
# transcription is a provider round trip worth not paying twice.
_TRANSCRIPT_CACHE_SIZE = 256
_transcripts: "OrderedDict[str, Transcript]" = OrderedDict()


def cached_transcript(key: str, language: str | None = None) -> Transcript | None:
    hit = _transcripts.get(f"{key}:{language or ''}")
    if hit is not None:
        _transcripts.move_to_end(f"{key}:{language or ''}")
    return hit


async def transcribe_cached(key: str, data: bytes, language: str | None = None) -> Transcript:
    """transcribe(), remembered under `key` (a Discord attachment id)."""
    if not key:
        return await transcribe(data, language)
    if (hit := cached_transcript(key, language)) is not None:
        return hit
    transcript = await transcribe(data, language)
    _transcripts[f"{key}:{language or ''}"] = transcript
    while len(_transcripts) > _TRANSCRIPT_CACHE_SIZE:
        _transcripts.popitem(last=False)
    return transcript


def clear_transcript_cache() -> None:
    _transcripts.clear()


async def test_transcription_probe() -> tuple[bool, str]:
    """Send a second of tone to the transcription endpoint and report back."""
    import time

    endpoint = config.transcription
    tone = (0.2 * np.sin(2 * np.pi * 440 * np.arange(WHISPER_RATE) / WHISPER_RATE)).reshape(1, -1)
    start = time.perf_counter()
    try:
        await transcribe(encode_mp3(tone.astype(np.float32), WHISPER_RATE, bitrate=48_000))
    except AudioError as exc:
        return (
            False,
            f"🔴 **Transcription Failed** at `{endpoint.base_url}` with model "
            f"`{config.transcription_model}`.\n• Error: {exc}",
        )
    latency_ms = (time.perf_counter() - start) * 1000.0
    return (
        True,
        f"🟢 **Transcription OK**: `{endpoint.base_url}` answered in {latency_ms:.0f}ms.\n"
        f"• Model: `{config.transcription_model}`",
    )


# ── Speech (provider) ─────────────────────────────────────────────────────────
#
# Text-to-speech through the Speech target when the admin's speech backend
# is "provider": OpenAI's own voices, Kokoro-FastAPI, speaches, LocalAI,
# Orpheus, or a gateway in front of them — anything that answers
# /v1/audio/speech. Piper (tools/speech_tools.py) is the local default.

_speech_client: Any = None


def _get_speech_client() -> Any:
    global _speech_client
    if _speech_client is None:
        from openai import AsyncOpenAI

        _speech_client = AsyncOpenAI(
            max_retries=0,
            api_key=config.speech.api_key or "none",
            base_url=config.speech.base_url,
            timeout=120.0,
        )
        if config.speech != config.chat:
            log.info(f"Speech endpoint: {config.speech.base_url}")
    return _speech_client


def reset_speech_client() -> None:
    """Drop the cached client so a change to config.speech takes effect."""
    global _speech_client
    _speech_client = None


async def synthesize_with_provider(text: str, voice: str, speed: float = 1.0) -> bytes:
    """`text` spoken by the Speech provider, as WAV bytes."""
    import openai

    request: dict[str, Any] = {
        "model": config.speech_model,
        "voice": voice,
        "input": text,
        "response_format": "wav",
    }
    if abs(speed - 1.0) > 1e-3:
        request["speed"] = max(0.25, min(4.0, speed))
    try:
        response = await _get_speech_client().audio.speech.create(**request)
    except openai.APIError as exc:
        raise _service_error("speech", exc)
    except Exception as exc:
        raise AudioError(f"the speech service could not be reached ({type(exc).__name__}: {exc})")
    data = response.content
    if not data:
        raise AudioError("the speech service returned no audio")
    return data


async def test_speech_probe() -> tuple[bool, str]:
    """Ask the Speech provider for a short line and check it decodes."""
    import asyncio
    import time

    from bananabot.audio_state import get_provider_voice

    endpoint = config.speech
    start = time.perf_counter()
    try:
        data = await synthesize_with_provider("BananaBot speech test.", get_provider_voice())
        seconds = (await asyncio.to_thread(decode, data)).seconds
    except AudioError as exc:
        return (
            False,
            f"🔴 **Speech Failed** at `{endpoint.base_url}` with model `{config.speech_model}`, "
            f"voice `{get_provider_voice()}`.\n• Error: {exc}",
        )
    latency_ms = (time.perf_counter() - start) * 1000.0
    return (
        True,
        f"🟢 **Speech OK**: `{endpoint.base_url}` answered in {latency_ms:.0f}ms "
        f"with {seconds:.1f}s of audio.\n• Model: `{config.speech_model}` · Voice: `{get_provider_voice()}`",
    )


# Markdown and markup that read terribly aloud: code is skipped rather than
# spelled out, links keep their text, emphasis markers and headings go.
_CODE_BLOCK = re.compile(r"```[\s\S]*?```")
_INLINE_CODE = re.compile(r"`([^`\n]+)`")
_LINK = re.compile(r"\[([^\]]+)\]\([^)]+\)")
_URL = re.compile(r"https?://\S+")
_DISCORD_MARKUP = re.compile(r"<(?:a?:\w+:\d+|t:\d+(?::\w)?|[@#][!&]?\d+)>")
_DECORATION = re.compile(r"(\*\*|__|\*|~~|\|\||^#+\s*|^>\s*|^-#\s*|^\s*[-*]\s+)", re.MULTILINE)


def speakable(text: str, limit: int) -> str:
    """A chat reply rewritten for reading aloud, cut to `limit` characters."""
    text = _CODE_BLOCK.sub(" (code omitted) ", text or "")
    text = _LINK.sub(r"\1", text)
    text = _URL.sub("", text)
    text = _DISCORD_MARKUP.sub("", text)
    text = _INLINE_CODE.sub(r"\1", text)
    text = _DECORATION.sub("", text)
    text = re.sub(r"[ \t]+", " ", text)
    text = "\n".join(line.strip() for line in text.splitlines() if line.strip())
    if len(text) > limit:
        text = text[:limit].rsplit(" ", 1)[0] + "…"
    return text


# ── Effects ───────────────────────────────────────────────────────────────────
#
# Each effect is a libavfilter chain. Pitch shifts are done the way a sampler
# does them — relabel the sample rate (asetrate), then resample back — and
# `atempo` undoes the speed change where only the pitch should move.

R = WORK_RATE

EFFECTS: dict[str, tuple[str, list[tuple[str, str]]]] = {
    "nightcore": ("faster and higher", [("asetrate", f"{int(R * 1.25)}"), ("aresample", f"{R}")]),
    "slowed": ("slowed + reverb", [
        ("asetrate", f"{int(R * 0.82)}"), ("aresample", f"{R}"),
        ("aecho", "0.8:0.85:60|120:0.35|0.25"),
    ]),
    "chipmunk": ("high pitch, same speed", [
        ("asetrate", f"{int(R * 1.6)}"), ("aresample", f"{R}"), ("atempo", "0.625"),
    ]),
    "deep": ("low pitch, same speed", [
        ("asetrate", f"{int(R * 0.7)}"), ("aresample", f"{R}"), ("atempo", "1.4286"),
    ]),
    "fast": ("1.5x speed, same pitch", [("atempo", "1.5")]),
    "slow": ("0.75x speed, same pitch", [("atempo", "0.75")]),
    "reverse": ("played backwards", [("areverse", "")]),
    "echo": ("canyon echo", [("aecho", "0.8:0.9:400|800:0.4|0.25")]),
    "reverb": ("big room", [("aecho", "0.8:0.88:40|70|110|160:0.4|0.32|0.24|0.16")]),
    "robot": ("monotone robot", [(
        "afftfilt",
        "real='hypot(re,im)*sin(0)':imag='hypot(re,im)*cos(0)':win_size=512:overlap=0.75",
    )]),
    "bassboost": ("bass boosted", [("bass", "g=14:f=110"), ("alimiter", "limit=0.9")]),
    "earrape": ("distorted and LOUD", [
        ("volume", "18dB"), ("acrusher", "bits=6:mix=0.6:mode=log"), ("alimiter", "limit=0.95"),
    ]),
    "8bit": ("bitcrushed retro", [("acrusher", "bits=5:samples=6:mix=1:mode=lin")]),
    "telephone": ("old phone line", [
        ("highpass", "f=400"), ("lowpass", "f=3200"), ("acrusher", "bits=10:mix=0.3"),
    ]),
    "radio": ("AM radio", [("highpass", "f=250"), ("lowpass", "f=5000"), ("volume", "3dB")]),
    "underwater": ("muffled underwater", [("lowpass", "f=450"), ("vibrato", "f=1.5:d=0.15")]),
    "vibrato": ("wobbly pitch", [("vibrato", "f=6:d=0.5")]),
    "tremolo": ("pulsing volume", [("tremolo", "f=8:d=0.7")]),
    "chorus": ("doubled voices", [("chorus", "0.5:0.9:50|60|40:0.4|0.32|0.3:0.25|0.4|0.3:2|2.3|1.3")]),
    "flanger": ("jet whoosh", [("flanger", "delay=3:depth=4:speed=0.4")]),
    "phaser": ("spacey sweep", [("aphaser", "type=t:speed=0.6:decay=0.5")]),
    "normalize": ("loudness evened out", [("loudnorm", "I=-16:TP=-1.5:LRA=11")]),
}

MAX_EFFECTS = 6


def parse_effects(raw: str) -> list[str]:
    """Effect names from "nightcore, reverb" / "nightcore+reverb"; raises on an unknown one."""
    names = [n.strip().lower().replace(" ", "").replace("-", "") for n in re.split(r"[,+|/]", raw or "")]
    names = [n for n in names if n]
    if not names:
        raise AudioError(f"no effect given. Available: {', '.join(EFFECTS)}")
    unknown = [n for n in names if n not in EFFECTS]
    if unknown:
        raise AudioError(f"unknown effect(s) {', '.join(unknown)}. Available: {', '.join(EFFECTS)}")
    if len(names) > MAX_EFFECTS:
        raise AudioError(f"at most {MAX_EFFECTS} effects can be chained")
    return names


def _filter(samples: np.ndarray, rate: int, chain: list[tuple[str, str]]) -> np.ndarray:
    import av

    layout = "mono" if samples.shape[0] == 1 else "stereo"
    graph = av.filter.Graph()
    node = graph.add_abuffer(
        format="fltp", sample_rate=rate, layout=layout, time_base=Fraction(1, rate)
    )
    for name, args in chain:
        nxt = graph.add(name, args) if args else graph.add(name)
        node.link_to(nxt)
        node = nxt
    # Pin the output format so every chain hands back the same shape,
    # whatever an individual filter prefers to emit.
    fmt = graph.add("aformat", f"sample_fmts=fltp:sample_rates={rate}:channel_layouts={layout}")
    node.link_to(fmt)
    sink = graph.add("abuffersink")
    fmt.link_to(sink)
    graph.configure()

    out: list[np.ndarray] = []

    def drain() -> None:
        while True:
            try:
                out.append(graph.pull().to_ndarray())
            except (av.BlockingIOError, av.EOFError):
                return

    for frame in _frames(samples, rate, size=4096):
        graph.push(frame)
        drain()
    graph.push(None)
    drain()
    if not out:
        raise AudioError("the effect produced no audio")
    return np.concatenate(out, axis=1).astype(np.float32)


def apply_effects(
    data: bytes,
    effects: list[str],
    start: float = 0.0,
    end: float | None = None,
    max_seconds: float | None = None,
) -> tuple[bytes, float]:
    """`data` with each named effect applied in order, as MP3, and its length."""
    decoded = decode(data, rate=WORK_RATE, channels=2, max_seconds=max_seconds)
    samples = decoded.samples
    lo = max(0, int(start * WORK_RATE))
    hi = samples.shape[1] if end is None else min(samples.shape[1], int(end * WORK_RATE))
    if hi <= lo:
        raise AudioError("the start/end window selects no audio")
    samples = samples[:, lo:hi]
    # A mono source decoded to stereo is two identical channels; keep it mono
    # and the MP3 is half the size.
    if np.allclose(samples[0], samples[1]):
        samples = samples[:1]
    for name in effects:
        samples = _filter(samples, WORK_RATE, EFFECTS[name][1])
    return encode_mp3(samples, WORK_RATE), samples.shape[1] / WORK_RATE


# ── Tunes ─────────────────────────────────────────────────────────────────────
#
# Notation, one token per note, space separated:
#   C4/4    C in octave 4, a quarter note (the default length)
#   F#5/8.  F sharp, an eighth, dotted (x1.5)
#   Bb3/2   B flat, a half note
#   C4+E4+G4/1   a chord, a whole note
#   R/8     an eighth of rest
# Octave defaults to 4 and length to a quarter, so "C D E F G" works.

INSTRUMENTS = ("square", "sine", "triangle", "saw", "organ", "pluck", "bell")
MAX_TUNE_NOTES = 512
MAX_TUNE_SECONDS = 90.0
TUNE_RATE = 44_100

_NOTE = re.compile(r"^([A-Ga-g])([#b]?)(-?\d)?$")
_SEMITONE = {"c": -9, "d": -7, "e": -5, "f": -4, "g": -2, "a": 0, "b": 2}


def _freq(token: str) -> float:
    match = _NOTE.match(token)
    if not match:
        raise AudioError(f"'{token}' is not a note (try C4, F#5, Bb3 or R for a rest)")
    letter, accidental, octave = match.groups()
    semis = _SEMITONE[letter.lower()] + {"#": 1, "b": -1}.get(accidental, 0)
    semis += (int(octave) if octave is not None else 4) * 12 - 48
    return 440.0 * 2 ** (semis / 12)


def parse_tune(notes: str, tempo: int) -> list[tuple[list[float], float]]:
    """[(frequencies, seconds)] for each token; an empty list of frequencies is a rest."""
    beat = 60.0 / tempo
    parsed: list[tuple[list[float], float]] = []
    for token in (notes or "").replace(",", " ").split():
        pitch, _, length = token.partition("/")
        dotted = length.endswith(".")
        length = length.rstrip(".")
        try:
            denom = float(length) if length else 4.0
        except ValueError:
            raise AudioError(f"'{token}' has a bad length (use /1, /2, /4, /8, /16)")
        if not 0.25 <= denom <= 64:
            raise AudioError(f"'{token}' has a length outside /1 to /64")
        seconds = beat * 4.0 / denom * (1.5 if dotted else 1.0)
        if pitch.upper() in ("R", "REST", "-", "_"):
            parsed.append(([], seconds))
        else:
            parsed.append(([_freq(p) for p in pitch.split("+") if p], seconds))
    if not parsed:
        raise AudioError("no notes given")
    if len(parsed) > MAX_TUNE_NOTES:
        raise AudioError(f"too many notes ({len(parsed)}); the limit is {MAX_TUNE_NOTES}")
    return parsed


def _voice(instrument: str, freq: float, t: np.ndarray) -> np.ndarray:
    phase = (freq * t) % 1.0
    if instrument == "square":
        return np.where(phase < 0.5, 0.6, -0.6)
    if instrument == "triangle":
        return 4 * np.abs(phase - 0.5) - 1
    if instrument == "saw":
        return 0.7 * (2 * phase - 1)
    if instrument == "organ":
        return sum(np.sin(2 * np.pi * freq * k * t) / k for k in (1, 2, 3, 4)) * 0.5
    if instrument == "bell":
        return (np.sin(2 * np.pi * freq * t) + 0.5 * np.sin(2 * np.pi * freq * 2.76 * t)) * np.exp(-3 * t)
    if instrument == "pluck":
        return (np.sin(2 * np.pi * freq * t) + 0.3 * np.sin(4 * np.pi * freq * t)) * np.exp(-6 * t)
    return np.sin(2 * np.pi * freq * t)


def _envelope(n: int, rate: int) -> np.ndarray:
    """A short attack and release, so notes don't click into each other."""
    env = np.ones(n, dtype=np.float32)
    ramp = min(n // 2, int(0.008 * rate))
    if ramp:
        env[:ramp] = np.linspace(0, 1, ramp)
        env[-ramp:] = np.linspace(1, 0, ramp)
    return env


def render_tune(notes: str, tempo: int = 120, instrument: str = "square") -> tuple[bytes, float]:
    """Note text as MP3, and its length in seconds."""
    if instrument not in INSTRUMENTS:
        raise AudioError(f"unknown instrument '{instrument}'. Available: {', '.join(INSTRUMENTS)}")
    tempo = max(30, min(int(tempo), 300))
    parsed = parse_tune(notes, tempo)
    total = sum(seconds for _, seconds in parsed)
    if total > MAX_TUNE_SECONDS:
        raise AudioError(f"the tune is {total:.0f}s long; the limit is {MAX_TUNE_SECONDS:.0f}s")

    parts: list[np.ndarray] = []
    for freqs, seconds in parsed:
        n = max(1, int(seconds * TUNE_RATE))
        if not freqs:
            parts.append(np.zeros(n, dtype=np.float32))
            continue
        t = np.arange(n, dtype=np.float32) / TUNE_RATE
        tone = sum(_voice(instrument, f, t) for f in freqs) / math.sqrt(len(freqs))
        parts.append((tone * _envelope(n, TUNE_RATE) * 0.5).astype(np.float32))
    samples = np.concatenate(parts).reshape(1, -1)
    return encode_mp3(samples, TUNE_RATE, bitrate=128_000), total
