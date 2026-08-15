"""
music_tools.py — the banana music library, as two tools.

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
"""
from __future__ import annotations

import difflib
from contextvars import ContextVar
from typing import NamedTuple
from urllib.parse import urljoin

import aiohttp

from bananabot.config import config
from bananabot.context import tag
from bananabot.log import get_logger

log = get_logger(__name__)

# Same ceiling as generate_image: worth refusing here, with a sentence the
# model can relay, rather than failing the upload after the download already
# happened.
MAX_UPLOAD_BYTES = 8 * 1024 * 1024

FETCH_TIMEOUT_SECONDS = 10.0


class Track(NamedTuple):
    title: str
    filename: str
    url: str
    bytes: int


class SentTrack(NamedTuple):
    filename: str
    data: bytes
    title: str


_pending: ContextVar[list[SentTrack] | None] = ContextVar(
    "bananabot_pending_tracks", default=None
)


def start_collecting() -> None:
    """Open a fresh holding area for this request. See image_tools' twin."""
    _pending.set([])


def take_pending() -> list[SentTrack]:
    """Hand over every track sent during this request, and reset."""
    tracks = _pending.get() or []
    _pending.set([])
    return tracks


def _hold(track: SentTrack) -> None:
    tracks = _pending.get()
    if tracks is None:
        log.warning("A track was sent with nothing collecting it; discarding.")
        return
    tracks.append(track)


async def _fetch_manifest() -> list[Track]:
    async with aiohttp.ClientSession() as session:
        async with session.get(
            config.music_manifest_url, timeout=FETCH_TIMEOUT_SECONDS
        ) as response:
            response.raise_for_status()
            manifest = await response.json(content_type=None)

    return [
        Track(
            title=t["title"],
            filename=t["filename"],
            url=urljoin(config.music_manifest_url, t["url"]),
            bytes=t.get("bytes", 0),
        )
        for t in manifest.get("tracks", [])
    ]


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


async def play_music(title: str) -> str:
    """
    Send a track from the banana music library as an attachment. Call
    list_music_tracks first to see what's available, then pass the exact (or
    closest) title here. The file is attached to your reply automatically —
    don't paste a link, and don't claim you can't play music.

    Args:
        title: The track's title, from list_music_tracks.
    """
    try:
        tracks = await _fetch_manifest()
    except Exception as e:
        return f"Error reaching the music library: {e}"

    track = _find_track(tracks, title)
    if track is None:
        return f"Error: no track matching '{title}'. Call list_music_tracks to see what's available."

    if track.bytes and track.bytes > MAX_UPLOAD_BYTES:
        return (
            f"Error: '{track.title}' is {track.bytes // (1024 * 1024)}MB, over "
            "Discord's upload limit."
        )

    try:
        async with aiohttp.ClientSession() as session:
            async with session.get(track.url, timeout=FETCH_TIMEOUT_SECONDS * 6) as response:
                response.raise_for_status()
                data = await response.read()
    except Exception as e:
        return f"Error downloading '{track.title}': {e}"

    if len(data) > MAX_UPLOAD_BYTES:
        return (
            f"Error: '{track.title}' came out at {len(data) // (1024 * 1024)}MB, "
            "over Discord's upload limit."
        )

    _hold(SentTrack(track.filename, data, track.title))
    log.info(f"Sending track '{track.title}' ({len(data) // 1024}KB)")
    return (
        f"Done — '{track.title}' has been attached to your reply. "
        "Comment on it naturally; don't link it."
    )


# Same reasoning as generate_image: the download can take longer than a plain
# tool call, and run_tool reads this attribute off the bare callable.
play_music.__tool_timeout__ = FETCH_TIMEOUT_SECONDS * 6 + 5.0
