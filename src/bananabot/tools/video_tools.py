"""
Watch_video, for video *links*.

A video attached to a message is read by attachments.py: frames plus a
transcript. A link to one (YouTube, Instagram, TikTok, X, Reddit…) was only
ever a URL to the model, and WebFetch on it returns the page around the
player — a title at best, a cookie wall at worst. This goes through yt-dlp
instead, which knows how each of those sites serves its video:

  1. metadata: title, channel, date, length, views, description, chapters;
  2. what is said: the site's own captions when it has them (no download),
     otherwise the audio, through the same transcription provider voice
     messages use;
  3. what is shown: a few frames sampled across a small rendition, spliced
     into the next round like recall_attachment's pictures — only when the
     model can actually see them.

Everything goes out through outbound_proxy when proxies are configured, and
the URL is checked against network_safety first like any fetch. Downloads are
capped by the same config.max_attachment_bytes an upload is.
"""
from __future__ import annotations

import asyncio
import base64
import os
import re
import tempfile
from typing import Any

from bananabot.interfaces.tools import set_tool_metadata
from bananabot.settings.config import config
from bananabot.pipeline.context import neutralise_tags, tag, truncate
from bananabot.log import get_logger

log = get_logger(__name__)

MAX_DESCRIPTION_CHARS = 1500
MAX_TRANSCRIPT_CHARS = 20_000
SUBTITLE_TIMEOUT_SECONDS = 20

# Small renditions are plenty to look at five frames of and keep the download
# a few MB. Single-file formats only: the bot image has no ffmpeg to merge
# separate video and audio streams.
_FRAMES_FORMAT = (
    "best[height<=480][vcodec!=none][acodec!=none]/"
    "best[height<=720][vcodec!=none]/bestvideo[height<=480]/worst[vcodec!=none]/worst"
)
_AUDIO_FORMAT = "bestaudio[ext=m4a]/bestaudio/worst[acodec!=none]/worst"


def _base_options(proxy: str | None) -> dict[str, Any]:
    opts: dict[str, Any] = {
        "quiet": True,
        "no_warnings": True,
        "noplaylist": True,
        "socket_timeout": 15,
        "retries": 2,
        "extractor_retries": 1,
        "noprogress": True,
        "cachedir": False,
        # Only the site-specific extractors. The generic one follows whatever
        # redirect or embedded URL a page hands it, past the public-address
        # check the link itself went through — straight into the Docker
        # network's workers, for a page built to do that.
        "allowed_extractors": ["default", "-generic"],
    }
    if proxy:
        opts["proxy"] = proxy
    if config.max_attachment_bytes > 0:
        opts["max_filesize"] = config.max_attachment_bytes
    return opts


def _extract_info(url: str, proxy: str | None) -> dict[str, Any]:
    import yt_dlp

    with yt_dlp.YoutubeDL({**_base_options(proxy), "skip_download": True}) as ydl:
        info = ydl.extract_info(url, download=False)
    if info and info.get("_type") == "playlist":
        entries = [e for e in (info.get("entries") or []) if e]
        if entries:
            return entries[0]
    return info or {}


def _download(url: str, proxy: str | None, fmt: str) -> tuple[bytes, dict[str, Any]] | None:
    """One single-file rendition of the video, or None if none fit the cap."""
    import yt_dlp

    with tempfile.TemporaryDirectory(prefix="bananabot-video-") as tmp:
        opts = {**_base_options(proxy), "format": fmt, "outtmpl": os.path.join(tmp, "clip.%(ext)s")}
        with yt_dlp.YoutubeDL(opts) as ydl:
            info = ydl.extract_info(url, download=True) or {}
        files = [os.path.join(tmp, f) for f in os.listdir(tmp) if not f.endswith(".part")]
        if not files:
            return None
        with open(files[0], "rb") as fh:
            return fh.read(), info


def _pick_subtitles(info: dict[str, Any]) -> tuple[str, str, str] | None:
    """(url, ext, language) of the best caption track: the site's own over
    auto-generated, the video's language over English over anything."""
    language = (info.get("language") or "").split("-")[0]
    for source in ("subtitles", "automatic_captions"):
        tracks: dict[str, list[dict[str, Any]]] = info.get(source) or {}
        if not tracks:
            continue
        keys = list(tracks)
        preferred = [k for k in keys if language and k.split("-")[0] == language and "orig" in k]
        preferred += [k for k in keys if language and k.split("-")[0] == language]
        preferred += [k for k in keys if k.split("-")[0] == "en"]
        preferred += keys if source == "subtitles" else []
        for key in preferred:
            for fmt in tracks.get(key) or []:
                if fmt.get("ext") == "vtt" and fmt.get("url"):
                    return fmt["url"], "vtt", key
    return None


_VTT_TIME = re.compile(r"^(\d+):(\d\d):(\d\d)\.\d+\s+-->|^(\d\d):(\d\d)\.\d+\s+-->")


def vtt_to_text(vtt: str) -> str:
    """WebVTT as `[m:ss] text` lines, about one every 20 seconds.

    Auto-captions repeat each line two or three times as it scrolls, and carry
    inline <c> timing tags; both come out, so a ten-minute video is a page of
    text rather than five.
    """
    from bananabot.audio.audio import format_seconds

    out: list[str] = []
    seen: set[str] = set()
    bucket_start: float | None = None
    bucket: list[str] = []
    current = 0.0
    for raw in vtt.splitlines():
        line = raw.strip()
        if not line or line.startswith(("WEBVTT", "Kind:", "Language:", "NOTE")):
            continue
        if m := _VTT_TIME.match(line):
            if m.group(1) is not None:
                current = int(m.group(1)) * 3600 + int(m.group(2)) * 60 + int(m.group(3))
            else:
                current = int(m.group(4)) * 60 + int(m.group(5))
            continue
        if "-->" in line or line.isdigit():
            continue
        text = re.sub(r"<[^>]+>", "", line).strip()
        if not text or text in seen:
            continue
        seen.add(text)
        if bucket_start is None:
            bucket_start = current
        bucket.append(text)
        if current - bucket_start >= 20:
            out.append(f"[{format_seconds(bucket_start)}] {' '.join(bucket)}")
            bucket, bucket_start = [], None
    if bucket:
        out.append(f"[{format_seconds(bucket_start or 0)}] {' '.join(bucket)}")
    return "\n".join(out)


def find_in_transcript(transcript: str, find: str, context: int = 1) -> str:
    """Only the transcript lines where every word of `find` appears (a
    "quoted phrase" kept whole), with `context` lines either side — how a
    two-hour video answers "when does he talk about X" past the length cap."""
    from bananabot.tools.word_match import fold, query_terms

    terms = query_terms(find)
    lines = transcript.splitlines()
    hits = [i for i, line in enumerate(lines) if terms and all(t in fold(line) for t in terms)]
    if not hits:
        return ""
    keep: list[int] = []
    for i in hits:
        keep.extend(range(max(0, i - context), min(len(lines), i + context + 1)))
    out: list[str] = []
    last = -2
    for i in sorted(set(keep)):
        if i != last + 1 and out:
            out.append("…")
        out.append(lines[i])
        last = i
    return "\n".join(out)


def _transcript_section(label: str, body: str, find: str) -> str:
    if find:
        found = find_in_transcript(body, find)
        if not found:
            return f"{label}: nothing matching '{find}' is said in it."
        return f"{label}, only the parts matching '{find}':\n" + neutralise_tags(
            truncate(found, MAX_TRANSCRIPT_CHARS, label="more matches cut; narrow find")
        )
    return f"{label}:\n" + neutralise_tags(truncate(
        body, MAX_TRANSCRIPT_CHARS,
        label="transcript truncated; call again with find=<words> to locate later parts",
    ))


async def _fetch_text(url: str, proxy: str | None) -> str | None:
    import aiohttp

    from bananabot.network.network_safety import get_public
    from bananabot.network.outbound_proxy import aiohttp_session

    client, request_proxy = aiohttp_session(
        proxy, timeout=aiohttp.ClientTimeout(total=SUBTITLE_TIMEOUT_SECONDS)
    )
    try:
        async with client as session:
            response = await get_public(session, url, proxy=request_proxy)
            async with response:
                if response.status != 200:
                    return None
                return await response.text()
    except Exception as exc:
        log.info(f"Couldn't fetch captions: {exc!r}")
        return None


def _metadata(info: dict[str, Any]) -> str:
    from bananabot.audio.audio import format_seconds

    lines = []
    if title := info.get("title"):
        lines.append(f"Title: {title}")
    who = info.get("channel") or info.get("uploader") or info.get("creator")
    if who:
        lines.append(f"By: {who}")
    if date := info.get("upload_date"):
        lines.append(f"Posted: {date[:4]}-{date[4:6]}-{date[6:8]}")
    if duration := info.get("duration"):
        lines.append(f"Length: {format_seconds(float(duration))}")
    stats = [
        f"{info[k]:,} {label}" for k, label in
        (("view_count", "views"), ("like_count", "likes"), ("comment_count", "comments"))
        if isinstance(info.get(k), int)
    ]
    if stats:
        lines.append("Stats: " + ", ".join(stats))
    if site := info.get("extractor_key"):
        lines.append(f"Site: {site}")
    if chapters := info.get("chapters"):
        lines.append("Chapters: " + "; ".join(
            f"{format_seconds(float(c.get('start_time') or 0))} {c.get('title', '')}" for c in chapters[:30]
        ))
    if description := (info.get("description") or "").strip():
        lines.append("Description:\n" + truncate(description, MAX_DESCRIPTION_CHARS))
    return "\n".join(lines)


async def watch_video(url: str, language: str = "", find: str = "") -> str:
    """
    Watch a video from a link: YouTube, Shorts, Instagram reels/posts, TikTok,
    X/Twitter, Reddit, Twitch clips, Vimeo, Facebook, Dailymotion and similar sites.
    Returns its title, channel, length, description and chapters, a timestamped
    transcript of what is said, and shows you a few frames when you can see images.

    Use for any video link someone posts or asks about; fetching the page instead
    only sees the text around the player.

    Args:
        url: The video's link.
        language: ISO code like "fr" or "en" of the speech, when you know it; empty to auto-detect.
        find: Words to locate in what is said ("when does he mention X"); returns only those moments, timestamped. Empty for the whole transcript.
    """
    from bananabot.audio.audio import AudioError, transcribe_cached
    from bananabot.audio.audio_state import is_transcription_enabled
    from bananabot.network.network_safety import UnsafeURL, validate_public_url
    from bananabot.network.outbound_proxy import pick_proxy
    from bananabot.tools.reloaded_images import ReloadedImage, can_show_images, hold_reloaded

    url = (url or "").strip().strip("<>")
    if not url:
        return "Error: no video link given."
    if not re.match(r"^https?://", url, re.IGNORECASE):
        url = "https://" + url
    try:
        await validate_public_url(url)
    except UnsafeURL as exc:
        return f"Error: can't open that link: {exc}"

    proxy = pick_proxy()
    try:
        info = await asyncio.to_thread(_extract_info, url, proxy)
    except Exception as exc:
        message = re.sub(r"\x1b\[[0-9;]*m", "", str(exc)).replace("ERROR: ", "")
        hint = ""
        if re.search(r"login|cookies|private|rate.?limit|sign in|confirm you", message, re.IGNORECASE):
            hint = (
                " The site wants a logged-in session for this one (common on Instagram), "
                "so say you couldn't watch it rather than guessing what's in it."
            )
        log.info(f"watch_video couldn't open {url}: {message}")
        return f"Error: couldn't open that video: {truncate(message, 300)}.{hint}"

    if not info:
        return "Error: no video found at that link."

    sections = [_metadata(info)]
    lang = (language or "").strip().lower() or None
    transcript = ""

    if picked := _pick_subtitles(info):
        sub_url, _, sub_lang = picked
        if raw := await _fetch_text(sub_url, proxy):
            transcript = vtt_to_text(raw)
            if transcript:
                sections.append(_transcript_section(f"Transcript (captions, {sub_lang})", transcript, find))

    want_frames = can_show_images()
    want_audio = not transcript and is_transcription_enabled()
    video_bytes: bytes | None = None
    shown = 0
    notes: list[str] = []

    # A live stream has no end for max_filesize to stop at, and a thread
    # can't be cancelled once it's downloading: never start one.
    if info.get("is_live") or info.get("live_status") in ("is_live", "is_upcoming"):
        want_frames = want_audio = False
        notes.append("frames and speech: it's a live or upcoming stream")
    duration = float(info.get("duration") or 0)
    if want_audio and duration > config.max_transcription_seconds:
        want_audio = False
        notes.append(
            f"speech: no captions, and at {duration / 60:.0f} min it's longer than the "
            f"{config.max_transcription_seconds // 60} min transcription limit"
        )

    if want_frames:
        try:
            got = await asyncio.to_thread(_download, url, proxy, _FRAMES_FORMAT)
        except Exception as exc:
            got = None
            log.info(f"watch_video frame download failed for {url}: {exc!r}")
        if got is None:
            notes.append("frames: the video couldn't be downloaded (or is over the size limit)")
        else:
            video_bytes, fmt_info = got
            from bananabot.pipeline.attachments import _sample_frames, _timestamp

            try:
                stills = await asyncio.to_thread(_sample_frames, video_bytes)
            except Exception as exc:
                stills = []
                notes.append(f"frames: {exc}")
            title = (info.get("title") or "video")[:60]
            for at, png in stills:
                if hold_reloaded(ReloadedImage(f"{title} @ {_timestamp(at)}", base64.b64encode(png).decode())):
                    shown += 1
            if fmt_info.get("acodec") in (None, "none"):
                video_bytes = None  # silent rendition: nothing to transcribe in it

    if want_audio:
        data = video_bytes
        if data is None:
            try:
                got = await asyncio.to_thread(_download, url, proxy, _AUDIO_FORMAT)
                data = got[0] if got else None
            except Exception as exc:
                log.info(f"watch_video audio download failed for {url}: {exc!r}")
        if data is None:
            notes.append("speech: no captions, and the audio couldn't be downloaded")
        else:
            try:
                heard = await transcribe_cached(f"video:{info.get('webpage_url') or url}", data, lang)
                body = heard.timestamped()
                label = f"Transcript (from audio) {heard.header()}"
                sections.append(
                    _transcript_section(label, body, find) if body else f"{label}:\n(no speech detected)"
                )
            except AudioError as exc:
                notes.append(f"speech: transcription failed ({exc})")
    elif not transcript and not is_transcription_enabled():
        notes.append("speech: no captions, and transcription is turned off")

    if shown:
        sections.append(
            f"{shown} frame(s) sampled across the video are shown right after this result, "
            "in order and named by timestamp. They are the output of this call, not a new "
            "message from the user."
        )
    if notes:
        sections.append("Not available — " + "; ".join(notes) + ".")

    log.info(f"Watched {url}: captions={'yes' if transcript else 'no'}, frames={shown}, notes={len(notes)}.")
    return tag(
        "VIDEO",
        "\n\n".join(s for s in sections if s),
        url=str(info.get("webpage_url") or url),
    )


def _watch_timeout() -> float:
    """Downloads plus transcription take minutes; never less than the admin's
    general tool timeout, read per call so a panel change applies at once."""
    return max(300.0, float(config.tool_timeout_seconds))


set_tool_metadata(watch_video, timeout=_watch_timeout, read_only=True)
