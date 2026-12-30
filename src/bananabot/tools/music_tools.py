"""
The banana music library, as two tools.

Split in two because a title has to be picked before it can be sent, and the
model can't pick from a list it hasn't seen: `list_music_tracks` is the read,
`play_music` is the send. Fusing them into one "play a mood" tool would mean
guessing a title from the mood on every call with nothing to fuzzy-match
against — one bad guess and the track never plays; here the model reads real
titles first and only ever asks for one that exists.

The send half follows generate_image's shape exactly: a tool result can't
carry bytes back to the model usefully, so the mp3 goes into a per-request
holding area (a ContextVar, safe across concurrent generations the same way
image_tools' is) that generation.py drains onto the outgoing message.

The library is wherever the admin panel points it (persisted as
"music_library"): a JSON manifest at a URL, BananINT's by default, or the
audio files in data/music, titled from their filenames.

generate_music is the third tool: a new track composed by the music target's
provider (model_targets, /v1/music/generations), sent the same way as a
library one, so generation.py has one kind of track to drain, not two.
"""
from __future__ import annotations

import asyncio
import difflib
import re
from pathlib import Path
from typing import NamedTuple
from urllib.parse import urljoin

import aiohttp
import httpx

from bananabot.interfaces.tools import set_tool_metadata
from bananabot.settings.config import config
from bananabot.pipeline.context import tag
from bananabot.log import get_logger
from bananabot.settings.persisted_state import load_str, save_str
from bananabot.platform.capabilities import sends_files
from bananabot.tools.file_collector import AttachmentCollector, register_file_collector
from bananabot.tools.image_tools import destination_upload_limit

log = get_logger(__name__)

FETCH_TIMEOUT_SECONDS = 10.0

MUSIC_DIR = Path("data/music")
LOCAL = "local"
_KEY_LIBRARY = "music_library"


def get_music_library() -> str:
    """"local" for data/music, else the manifest URL in use (default when unset)."""
    value = load_str(_KEY_LIBRARY, default="").strip()
    return value or config.music_manifest_url


def set_music_library(value: str) -> None:
    """A manifest URL, "local" for data/music, or "" to restore the default."""
    cleaned = value.strip()
    if cleaned and cleaned != LOCAL and not cleaned.startswith(("http://", "https://")):
        raise ValueError("The music library must be an http(s) URL to a manifest, or the local folder.")
    save_str(_KEY_LIBRARY, cleaned)
    log.info(f"🎵 Music library set to {cleaned or 'the default'} by admin.")


def local_music_files() -> list[Path]:
    from bananabot.audio.audio import AUDIO_EXTENSIONS

    if not MUSIC_DIR.is_dir():
        return []
    return sorted(
        (p for p in MUSIC_DIR.rglob("*") if p.is_file() and p.suffix.lower() in AUDIO_EXTENSIONS),
        key=lambda p: p.name.lower(),
    )


def _title(path: Path) -> str:
    """'banana_rave-2.mp3' -> 'Banana rave 2'."""
    words = path.stem.replace("_", " ").replace("-", " ").split()
    text = " ".join(words)
    return text[:1].upper() + text[1:] if text else path.name


class Track(NamedTuple):
    title: str
    filename: str
    url: str
    bytes: int


class SentTrack(NamedTuple):
    filename: str
    data: bytes
    title: str


_collector = AttachmentCollector[SentTrack]("track")
register_file_collector(_collector, order=40)


def start_collecting() -> None:
    """Open a fresh holding area for this request."""
    _collector.start()


def take_pending() -> list[SentTrack]:
    """Hand over every track sent during this request, and reset."""
    return _collector.take()


def _hold(track: SentTrack) -> None:
    _collector.hold(track)


async def _fetch_manifest() -> list[Track]:
    """Every track in the library, wherever it lives."""
    library = get_music_library()
    if library == LOCAL:
        files = await asyncio.to_thread(local_music_files)
        return [Track(_title(p), p.name, str(p), p.stat().st_size) for p in files]

    async with aiohttp.ClientSession() as session:
        async with session.get(
            library, timeout=FETCH_TIMEOUT_SECONDS
        ) as response:
            response.raise_for_status()
            manifest = await response.json(content_type=None)

    return [
        Track(
            title=t["title"],
            filename=t["filename"],
            url=urljoin(library, t["url"]),
            bytes=t.get("bytes", 0),
        )
        for t in manifest.get("tracks", [])
    ]


@sends_files  # only useful with the tools that play them
async def list_music_tracks() -> str:
    """
    List the banana-themed music tracks available to play. Call this before
    play_music whenever someone asks for music, a song, or to set a mood —
    pick whichever title best fits from what comes back, then pass that exact
    title to play_music.
    """
    try:
        tracks = await _fetch_manifest()
    except Exception as e:
        return f"Error listing music: {e}"

    if not tracks:
        return "No tracks are available."

    listing = "\n".join(f"- {t.title}" for t in tracks)
    return tag("MUSIC_LIBRARY", listing)


def _find_track(tracks: list[Track], title: str) -> Track | None:
    lowered = title.strip().lower()
    for t in tracks:
        if t.title.lower() == lowered:
            return t
    for t in tracks:
        if lowered in t.title.lower():
            return t
    matches = difflib.get_close_matches(
        lowered, [t.title.lower() for t in tracks], n=1, cutoff=0.4
    )
    if matches:
        return next(t for t in tracks if t.title.lower() == matches[0])
    return None


async def resolve_track(title: str) -> Track | str:
    """The library track `title` best names, or an error string for the model."""
    try:
        tracks = await _fetch_manifest()
    except Exception as e:
        return f"Error reaching the music library: {e}"
    track = _find_track(tracks, title)
    if track is None:
        return f"Error: no track matching '{title}'. Call list_music_tracks to see what's available."
    return track


async def download_track(track: Track, limit: int, limit_name: str) -> bytes | str:
    """A track's bytes, refusing anything past `limit`; an error string on failure."""
    if limit and track.bytes and track.bytes > limit:
        return (
            f"Error: '{track.title}' is {track.bytes // (1024 * 1024)}MB, over "
            f"{limit_name}."
        )
    if not track.url.startswith(("http://", "https://")):
        try:
            return await asyncio.to_thread(Path(track.url).read_bytes)
        except OSError as e:
            return f"Error reading '{track.title}': {e}"

    try:
        async with aiohttp.ClientSession() as session:
            async with session.get(track.url, timeout=FETCH_TIMEOUT_SECONDS * 6) as response:
                response.raise_for_status()
                if limit and int(response.headers.get("Content-Length", "0") or 0) > limit:
                    return f"Error: '{track.title}' exceeds {limit_name}."
                data = bytearray()
                async for chunk in response.content.iter_chunked(65536):
                    data.extend(chunk)
                    if limit and len(data) > limit:
                        return f"Error: '{track.title}' exceeds {limit_name}."
    except Exception as e:
        return f"Error downloading '{track.title}': {e}"
    return bytes(data)


@sends_files
async def play_music(title: str) -> str:
    """
    Play an audio track from the banana music library by attaching it to your reply.

    Call list_music_tracks first to inspect available titles, then pass the matching title here.

    Args:
        title: Exact track title chosen from list_music_tracks.
    """
    track = await resolve_track(title)
    if isinstance(track, str):
        return track

    limit = destination_upload_limit()
    data = await download_track(track, limit, "this channel's upload limit")
    if isinstance(data, str):
        return data

    _hold(SentTrack(track.filename, data, track.title))
    log.info(f"Sending track '{track.title}' ({len(data) // 1024}KB)")
    return f"[Track '{track.title}' attached to reply]"


# Same reasoning as generate_image: the download can take longer than a plain
# tool call, and run_tool reads this attribute off the bare callable.
set_tool_metadata(play_music, timeout=FETCH_TIMEOUT_SECONDS * 6 + 5.0)


DEFAULT_MUSIC_SECONDS = 30
# Same margin as generate_image's: the endpoint's own timeout should be what
# ends a slow render, since it says what happened.
_GENERATE_MARGIN_SECONDS = 30.0


def generate_timeout_seconds() -> float:
    """generate_music's budget, read by run_tool at call time."""
    return float(config.music_timeout_seconds) + _GENERATE_MARGIN_SECONDS


def _track_filename(prompt: str, ext: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", prompt.lower()).strip("-")[:40].strip("-")
    return f"{slug or 'track'}.{ext}"


@sends_files
async def generate_music(prompt: str, duration: int = DEFAULT_MUSIC_SECONDS, instrumental: bool = False) -> str:
    """
    Compose an original piece of music or a song from a description, and attach it to your reply.

    Use this when someone wants new music made (a song about something, a jingle, a beat in some style); use list_music_tracks and play_music for the existing banana library instead. Accompany the track with your natural commentary.

    Args:
        prompt: Genre, mood, instruments, tempo and subject in English; include the lyrics or their theme for a song with vocals.
        duration: Length of the track in seconds.
        instrumental: True for music with no vocals.
    """
    from bananabot.models.model_targets import targets

    target = targets["music"]
    backend = target.backend
    if backend is None:
        return f"Error: Music generation isn't available: {target.provider.display_label} can't do it."
    if not prompt or not prompt.strip():
        return "Error: no prompt given. Describe the music to compose."
    if duration <= 0:
        return f"Error: '{duration}' isn't a valid duration. Give a length in seconds."

    if not await targets.resolve("music"):
        return "Error: the music provider lists no music model. Ask an admin to pick one on the admin page."
    backend = target.backend

    try:
        data, ext = await backend.generate(prompt, int(duration), bool(instrumental))
    except httpx.TimeoutException:
        log.warning(f"Music generation timed out after {config.music_timeout_seconds}s.")
        return (
            f"Error: the track took longer than {config.music_timeout_seconds}s "
            "to compose and was abandoned. Don't retry it in this reply; "
            "say it timed out (an admin can raise the music generation timeout)."
        )
    except Exception as exc:
        log.warning(f"Music generation failed: {exc}")
        return f"Error generating the music: {exc or type(exc).__name__}"

    limit = destination_upload_limit()
    if len(data) > limit:
        return (
            f"Error: the track came out at {len(data) // (1024 * 1024)}MB, over "
            "this channel's upload limit. Ask for a shorter one."
        )

    _hold(SentTrack(_track_filename(prompt, ext), data, prompt))
    log.info(f"Generated a {duration}s track ({len(data) // 1024}KB) for: {prompt[:60]}")
    return f"[Track '{prompt[:50]}' composed ({duration}s) and attached to reply]"


set_tool_metadata(generate_music, timeout=generate_timeout_seconds)
