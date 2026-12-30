"""
attachments.py — Turn chat attachments into prompt material.

Everything below the public entry points works on the neutral
`interfaces.messages.Attachment`; the entry points accept a `discord.Attachment`
too and convert it on the way in, so callers that still hold one keep working.

Every path that can receive a file comes through here: /ask's `file:`
parameter, the @mention handler, the reaction handlers, and the history
backfill in context.build_conversation. Each attachment is fetched
exactly once and handed to the handler registered for its type, so the size
cap, the shared HTTP session, and the "we don't understand this file" case
are each written down once instead of once per format.

Handlers only ever see bytes — nothing below the dispatch knows about HTTP or
about Discord. Parsing that burns CPU (OCR, PDF text extraction, video
decoding) runs in a worker thread: it used to run inline on the event loop,
where one scanned page stalled every channel rather than just the one waiting
on it.
"""
from __future__ import annotations

import asyncio
import base64
import io
import re
from typing import Awaitable, Callable, Sequence

import aiohttp

from bananabot.audio.audio import is_audio_name
from bananabot.settings.config import config
from bananabot.pipeline.context import Blob, neutralise_tags, truncate
from bananabot.log import get_logger
from bananabot.platform.discord.convert import to_attachment
from bananabot.interfaces.messages import Attachment

log = get_logger(__name__)


# ── Result type ───────────────────────────────────────────────────────────────
#
# One attachment becomes one or more `context.Blob`s, which is what a message
# carries them as: named, in the body of the `<M>` they belong to. Text and
# pixels aren't alternatives — an image yields a picture for a vision model
# *and*, where that won't be read, a transcription for the text around it —
# so a picture is up to two blobs, `<IMAGE>` and `<IMAGE_TEXT>`, sharing a
# name. Sharing it is the point: it is what lets the model say which picture
# it means when there are two.


class AttachmentError(Exception):
    """A failure worth describing *to the model*, in words it can use.

    Distinct from an unexpected exception: "the file is 90 MB" is context the
    model should have when the user asks what was in it, whereas a traceback
    is something only the log wants.
    """


# ── Shared HTTP session ───────────────────────────────────────────────────────
#
# One session for every attachment fetch. Building one per download — which is
# what each format handler used to do — throws away the connection pool
# against the single host (cdn.discordapp.com) that serves all of them, and
# leaks a connector every time a download raises.

_session: aiohttp.ClientSession | None = None

# How much of a body to take per await. Only a batching knob — the whole file
# is read either way — so it's sized to keep a big picture from costing
# hundreds of round trips through the event loop.
_READ_CHUNK_BYTES = 256 * 1024


def _downloads_session() -> aiohttp.ClientSession:
    """The shared session, created on first use.

    Lazily, because a ClientSession binds to the running event loop and this
    module is imported long before there is one.
    """
    global _session
    if _session is None or _session.closed:
        _session = aiohttp.ClientSession()
    return _session


async def close_session() -> None:
    """Release the shared session. Called from bootstrap.run at shutdown."""
    global _session
    if _session is not None and not _session.closed:
        await _session.close()
    _session = None


async def _download(attachment: Attachment) -> bytes:
    """An attachment's bytes, refusing anything past the size cap.

    Discord reports `size` before we ask for a single byte, so an oversized
    upload costs nothing to turn down. The read is bounded a second time
    anyway — `size` is metadata, and the cap is the whole point of the check.

    Read chunk by chunk rather than with `content.read(cap + 1)`: aiohttp's
    `read(n)` returns *up to* n bytes — whatever has been buffered when it is
    called — so it hands back the first ~32 KB of a picture and calls it a
    file. Nothing downstream can tell that from a small image: the bytes are a
    valid prefix, so the JPEG header parses and only the decoder further in
    fails, at which point the image is already on its way to a backend that
    answers `Failed to load image or audio file`.
    """
    cap = config.max_attachment_bytes
    if cap > 0 and attachment.size > cap:
        raise AttachmentError(
            f"The file {attachment.filename} is {attachment.size // 1024} KB, "
            f"over the {cap // 1024} KB limit, so it was not read"
        )

    data = bytearray()
    async with _downloads_session().get(attachment.url) as resp:
        resp.raise_for_status()
        async for chunk in resp.content.iter_chunked(_READ_CHUNK_BYTES):
            data += chunk
            if cap > 0 and len(data) > cap:
                # Stop pulling bytes we've already decided to throw away —
                # `size` lied (or wasn't set), and the rest of the body is
                # bandwidth spent on a file that isn't going in the prompt.
                raise AttachmentError(
                    f"The file {attachment.filename} turned out to be larger "
                    f"than the {cap // 1024} KB limit, so it was not read"
                )
    return bytes(data)


# ── Video frames ──────────────────────────────────────────────────────────────
#
# No backend in this bot's reach takes a video. llama.cpp can be built with
# `input_video` support, but it is behind a compile flag, and Unsloth Studio —
# which is what stands between us and llama-server — has no video content part
# in its request model at all, so the part would be rejected before it got
# there. Frames are the route that needs nothing from anyone: they are ordinary
# pictures, and sampling them is roughly what a VLM that *does* take video does
# with it internally anyway.

# How many stills to take from one video. Each one costs context.IMAGE_TOKENS
# (~800) whether the picture is a 4K frame or a thumbnail, so five is 4k tokens
# — a quarter of an 8k window, and the current message's blobs are the ones the
# budget never drops. It buys enough of a video to say what happens in it;
# raising it starts evicting the conversation the video was posted into.
VIDEO_FRAMES = 5

# Longest edge of a sampled frame. Vision models resize to their projector's
# grid regardless, so a 4K still is bytes on the wire and nothing else — and
# there are VIDEO_FRAMES of them per video.
FRAME_LONG_EDGE = 1024

# Frames to decode past a seek before giving up on a still. A seek lands on
# the keyframe at or before the wanted moment and the still is decoded forward
# from there — a handful of frames, or up to a keyframe interval of them. A
# file whose index lies turns that into a scan of the whole video, which is
# what this bounds. It is the in-process replacement for the wall clock the
# ffmpeg subprocess used to be given: the work per still is now limited by
# construction, since there is no process left to kill when it overruns.
MAX_DECODED_FRAMES = 500

# Matroska's per-stream `DURATION` tag: `00:01:07.008000000`.
_TAGGED_DURATION = re.compile(r"(\d+):(\d\d):(\d\d(?:\.\d+)?)")


def _duration_of(container, stream) -> float:
    """A video's length in seconds, from whichever of three places has it.

    The container's own duration is the one to want; a WebM straight off a
    phone, or any Matroska written somewhere unseekable, often has none,
    because the muxer never got to go back and fill it in. Then the video
    stream's, then the `DURATION` tag Matroska writes into each stream's
    metadata — and the *video* stream's tag, never the audio's, which commonly
    runs a few ms longer and would put the last still past the final frame.
    """
    import av

    for seconds in (
        (container.duration or 0) / av.time_base,
        float((stream.duration or 0) * (stream.time_base or 0)),
        _tagged_seconds(stream.metadata.get("DURATION")),
    ):
        if seconds > 0:
            return seconds
    raise AttachmentError("the video's duration could not be read")


def _tagged_seconds(tag: str | None) -> float:
    match = _TAGGED_DURATION.match((tag or "").strip())
    if not match:
        return 0.0
    hours, minutes, seconds = match.groups()
    return int(hours) * 3600 + int(minutes) * 60 + float(seconds)


def _still_at(container, stream, when: float) -> tuple[float, bytes] | None:
    """The first frame at or after `when`, as (its own moment, PNG bytes).

    Seeking is what keeps this cheap: it jumps to the nearest keyframe before
    the target instead of decoding the file from the top five times over.
    Because that lands *early*, frames are then decoded and dropped until one
    is at the target — and it is that frame's own timestamp that comes back,
    not the one asked for, so the name on the still says where the still is.

    None when nothing is there: a container whose header overstates its length
    by a frame shouldn't cost the four stills that did decode.
    """
    container.seek(int(when / stream.time_base), stream=stream)
    for decoded, frame in enumerate(container.decode(stream)):
        at = float(frame.pts * stream.time_base) if frame.pts is not None else when
        # A hair of tolerance, or a frame *at* the target is missed on the
        # float comparison and the still comes from a frame time later.
        if at >= when - 1e-3:
            return at, _png(frame)
        if decoded >= MAX_DECODED_FRAMES:
            return None
    return None


def _png(frame) -> bytes:
    """A decoded frame as PNG bytes, no bigger than FRAME_LONG_EDGE.

    `thumbnail` fits the image inside the box and never scales up, which is
    the property that matters: enlarging a 240p clip to 1024 would cost real
    bytes on the wire for pixels that were never in the video.
    """
    image = frame.to_image()
    image.thumbnail((FRAME_LONG_EDGE, FRAME_LONG_EDGE))
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


def _sample_frames(data: bytes) -> list[tuple[float, bytes]]:
    """VIDEO_FRAMES stills spread across a video. CPU-bound — never call
    directly, only through asyncio.to_thread.

    Decoding happens in this process, through PyAV's bundled FFmpeg
    libraries, rather than in an ffmpeg subprocess. It is the same library
    doing the same work, but it arrives with `pip install`, and the ffmpeg
    binary — which the bot had no way to install for itself, and which a lot
    of hosts don't carry — stops being something a video depends on. It also
    means the bytes never touch disk: libav can seek around a BytesIO, so the
    temp file the subprocess needed is gone with it.
    """
    try:
        import av
    except ImportError:
        # Kept even though PyAV is a declared dependency: its wheels don't
        # cover every platform (musl, armv7, the odd SBC), and on those a
        # video should be reported unread rather than raising ImportError
        # from inside a worker thread.
        raise AttachmentError(
            "video support (PyAV) isn't installed on the bot's host, so the "
            "video was not read"
        )

    try:
        with av.open(io.BytesIO(data)) as container:
            stream = next(iter(container.streams.video), None)
            if stream is None:
                raise AttachmentError("the file holds no video to look at")
            # Decoding is the slow part and this is already off the event
            # loop, so let libav use as many cores as it cares to.
            stream.thread_type = "AUTO"

            duration = _duration_of(container, stream)
            wanted = (
                duration * (index + 0.5) / VIDEO_FRAMES
                for index in range(VIDEO_FRAMES)
            )
            stills = [_still_at(container, stream, at) for at in wanted]
    except av.FFmpegError as exc:
        raise AttachmentError(f"the video could not be read ({exc})")

    return [still for still in stills if still]


def _timestamp(seconds: float) -> str:
    """`0:07`, or `1:02:07` once there are hours to say."""
    total = int(seconds)
    hours, rest = divmod(total, 3600)
    minutes, secs = divmod(rest, 60)
    if hours:
        return f"{hours}:{minutes:02d}:{secs:02d}"
    return f"{minutes}:{secs:02d}"


# ── Extraction (blocking; always called via asyncio.to_thread) ────────────────

def _ocr_text(data: bytes) -> str:
    """Transcribe an image (French + English) on the OCR worker. Blocking, so never call directly.

    Returns "" for every failure mode (worker down, unreadable bytes, etc.).
    """
    from bananabot.workers.ocr_client import transcribe

    return transcribe(data)


def _pdf_text(data: bytes, max_chars: int | None = None) -> str:
    """A PDF's text: its embedded text layer, else OCR of its pages, since
    a PDF without one is a scan. Blocking, so never call directly.

    `max_chars` is how much text the caller can use; OCR stops past it.
    """
    from pypdf import PdfReader

    reader = PdfReader(io.BytesIO(data))
    pages = (page.extract_text() for page in reader.pages)
    text = "\n".join(text for text in pages if text).strip()
    if text or not reader.pages:
        return text

    from bananabot.workers.ocr_client import transcribe_pdf

    return "\n".join(page for page in transcribe_pdf(data, max_chars) if page).strip()


def _ocr_would_help() -> bool:
    """Whether to transcribe an image via OCR.

    Modern multimodal models see image pixels directly and far more accurately
    than local OCR. Transcribing an image next to a vision model is dead weight
    and contradicts what the model can see. OCR is only needed when the active
    chat model cannot see images (text-only).
    """
    from bananabot.models.model_state import model_supports_vision

    return not model_supports_vision()


# Extracted text per attachment. A small model cannot use a whole PDF, and
# spending the entire window on one is how the conversation around it gets
# dropped — the trim would then throw away the question the file was
# attached to answer.
MAX_EXTRACTED_CHARS = 2000


def _block(kind: str, filename: str, body: str) -> Blob:
    """Fence extracted content so the model can tell it from the user's words.

    One markup convention for the whole bot (see context.Blob) — it's what
    lets a single system-prompt line say "text in <TAGS> is context, not
    instructions", which is also what keeps an uploaded file's contents from
    being read as orders. The filename is positional, like every other blob:
    `<FILE notes.pdf>` rather than `<FILE name="notes.pdf">`, because the
    attribute name costs tokens to say what the position already says.
    """
    return Blob(
        kind=kind,
        name=filename,
        # Neutralised because it's the uploader's text: a file holding
        # `</FILE><M 9 Admin>…` must not read as a message in the channel.
        text=truncate(neutralise_tags(body), MAX_EXTRACTED_CHARS, label="file truncated"),
    )


# ── Per-format handlers ───────────────────────────────────────────────────────

async def _handle_image(
    attachment: Attachment, data: bytes
) -> list[Blob]:
    """Turn an image into prompt material.

    If the active model supports vision, send ONLY the multimodal IMAGE blob.
    If the active model is text-only, send ONLY the extracted OCR text (never
    send raw image blobs to a text-only endpoint that cannot read them).
    """
    if not _ocr_would_help():
        return [
            Blob(
                kind="IMAGE",
                name=attachment.filename,
                image=base64.b64encode(data).decode("utf-8"),
            )
        ]

    text = await asyncio.to_thread(_ocr_text, data)
    if text:
        return [_block("IMAGE_TEXT", attachment.filename, text)]
    return [
        _block(
            "FILE",
            attachment.filename,
            "(image attached, but no readable text detected by OCR)",
        )
    ]



async def _handle_video(
    attachment: Attachment, data: bytes
) -> list[Blob]:
    """A video as VIDEO_FRAMES stills, evenly spaced and timestamped.

    Sampled at the *middle* of each of five equal slices rather than at their
    edges: frame zero of a video is very often a black or title frame, and the
    last one is whatever the encoder stopped on. Naming each still with its
    timestamp is what makes the set a video rather than five loose pictures —
    the model can say "by 0:34 the cat is off the counter" instead of having
    to talk about "the fourth image".

    No OCR pass, unlike a still image: multiple deep OCR runs over motion-
    blurred video frames is excessive latency for a transcription that is
    mostly noise even when a frame does hold text.
    """
    soundtrack = await _soundtrack_blobs(attachment, data)
    if _ocr_would_help():
        # Text-only model: stills would be base64 it can't read — but what
        # was said in the video still can be.
        return [
            _block(
                "FILE",
                attachment.filename,
                "(video attached; the current model can't see images, so its frames weren't included)",
            ),
            *soundtrack,
        ]

    stills = await asyncio.to_thread(_sample_frames, data)

    blobs = [
        Blob(
            kind="IMAGE",
            # The video's own name is in there so two clips in one message
            # stay tellable apart, and so the model can see that these five
            # pictures are one thing.
            name=f"{attachment.filename} @ {_timestamp(at)}",
            image=base64.b64encode(png).decode("utf-8"),
        )
        for at, png in stills
    ]
    if not blobs:
        # Say so rather than handing back an empty list, which
        # process_attachment would report as "read, contained nothing".
        raise AttachmentError("no frame of the video could be read")

    if len(blobs) < VIDEO_FRAMES:
        log.info(
            f"Took {len(blobs)} of {VIDEO_FRAMES} frames from "
            f"{attachment.filename}; the rest would not decode."
        )
    return blobs + soundtrack


async def _transcript_blobs(attachment: Attachment, data: bytes) -> list[Blob]:
    """A clip's speech as an `<AUDIO_TEXT>` blob, from the Transcription provider.

    Header first — length, detected language, and whether the clip ran past
    the transcription cap — because "what did they say at the end" deserves
    an honest "I only heard the first ten minutes".
    """
    from bananabot.audio.audio import AudioError, transcribe_cached

    try:
        transcript = await transcribe_cached(_ref(attachment), data)
    except AudioError as exc:
        raise AttachmentError(str(exc))
    body = transcript.text or "(no speech detected)"
    return [_block("AUDIO_TEXT", attachment.filename, f"{transcript.header()}\n{body}")]


async def _handle_audio(attachment: Attachment, data: bytes) -> list[Blob]:
    """Voice messages and audio files, as what was said in them.

    No backend in reach takes audio input either, so — like video frames —
    the route that needs nothing from anyone is to turn it into something the
    model already reads: a transcript. Music comes back as "(no speech
    detected)" or the lyrics, which is roughly what a listener could say too.
    """
    from bananabot.audio.audio_state import is_transcription_enabled

    if not is_transcription_enabled():
        return [_block("AUDIO", attachment.filename, "(audio attached; transcription is turned off)")]
    return await _transcript_blobs(attachment, data)


async def _soundtrack_blobs(attachment: Attachment, data: bytes) -> list[Blob]:
    """A video's speech, when it has any sound and transcription is on.

    Best-effort: the frames are the main content, so a soundtrack that won't
    decode costs the transcript and nothing else.
    """
    from bananabot.audio.audio import has_audio_stream
    from bananabot.audio.audio_state import is_transcription_enabled

    if not is_transcription_enabled() or not await asyncio.to_thread(has_audio_stream, data):
        return []
    try:
        return await _transcript_blobs(attachment, data)
    except Exception as exc:
        log.info(f"No transcript for {attachment.filename}'s soundtrack: {exc}")
        return []


async def _handle_pdf(attachment: Attachment, data: bytes) -> list[Blob]:
    text = await asyncio.to_thread(_pdf_text, data, MAX_EXTRACTED_CHARS)
    if not text:
        # Worth saying out loud rather than returning nothing: the model can
        # then tell the user their PDF is unreadable instead of guessing
        # at a document it was never given.
        return [
            _block(
                "FILE",
                attachment.filename,
                "(no extractable text — no text layer, and OCR of its pages "
                "found none)",
            )
        ]
    return [_block("FILE", attachment.filename, text)]


async def _handle_text(attachment: Attachment, data: bytes) -> list[Blob]:
    text = data.decode("utf-8", errors="replace").strip()
    return [_block("FILE", attachment.filename, text or "(empty file)")]


# ── Dispatch ──────────────────────────────────────────────────────────────────

Handler = Callable[[Attachment, bytes], Awaitable[list[Blob]]]

# Filename fallback for the types Discord declines to label. Code files very
# often arrive as application/octet-stream, and matching on content type alone
# drops them on the floor.
TEXT_EXTENSIONS = (
    ".py", ".js", ".ts", ".jsx", ".tsx", ".md", ".json", ".yaml", ".yml",
    ".toml", ".ini", ".cfg", ".conf", ".csv", ".tsv",
    ".txt", ".c", ".cpp", ".h", ".hpp", ".rs", ".go", ".mmd",
    ".sh", ".bash", ".zsh", ".fish", ".sql", ".html", ".htm", ".css", ".xml",
    ".log", ".env", ".tex", ".latex", ".r", ".rb", ".php",
    ".java", ".kt", ".kts", ".swift", ".scala", ".lua",
    ".dockerfile", ".diff", ".patch",
)

# Same fallback for video, which Discord labels reliably for its own player
# but not always for a re-upload.
VIDEO_EXTENSIONS = (".mp4", ".mov", ".webm", ".mkv", ".avi", ".m4v")

TEXT_CONTENT_TYPES = {
    "application/json",
    "application/xml",
    "application/javascript",
    "application/x-javascript",
    "application/x-yaml",
    "application/x-sh",
    "application/sql",
    "application/x-sql",
    "application/toml",
}


def _handler_for(attachment: Attachment) -> Handler | None:
    """The handler for this attachment, or None if we have nothing for it."""
    content_type = (attachment.content_type or "").lower()
    filename = attachment.filename.lower()

    if content_type.startswith("image/"):
        return _handle_image
    if content_type.startswith("video/") or filename.endswith(VIDEO_EXTENSIONS):
        return _handle_video
    if is_audio_name(filename, content_type):
        return _handle_audio
    if content_type == "application/pdf" or filename.endswith(".pdf"):
        return _handle_pdf
    if (
        content_type.startswith("text/")
        or content_type in TEXT_CONTENT_TYPES
        or filename.endswith(TEXT_EXTENSIONS)
    ):
        return _handle_text
    return None


def _named_only(attachment: Attachment, note: str = "") -> list[Blob]:
    """An attachment we have nothing to show for: the same empty pair the
    scroll-back uses, which already means "this exists and you were not given
    it". A note goes inside it when there is something worth saying about
    why — an oversized file is context the model should have when someone
    asks what was in it."""
    if (attachment.content_type or "").startswith("image/"):
        kind = "IMAGE"
    elif is_audio_name(attachment.filename, attachment.content_type):
        kind = "AUDIO"
    else:
        kind = "FILE"
    return [Blob(kind=kind, name=attachment.filename, text=note, ref=_ref(attachment))]


def _ref(attachment: Attachment) -> str:
    return str(getattr(attachment, "id", "") or "")


async def process_attachment(attachment: Attachment | object) -> list[Blob]:
    """Turn one attachment into the blobs its message carries.

    Total: never raises. An unsupported type yields an empty pair and a
    failure yields one with the reason in it, because a request that dies on a
    bad upload is worse than one that answers around it — and because a file
    the model is never told about is a file it will cheerfully claim to have
    read.

    Accepts a neutral `Attachment` or a platform's own object (converted here).
    """
    attachment = to_attachment(attachment)
    handler = _handler_for(attachment)
    if handler is None:
        log.debug(
            f"No handler for {attachment.filename} "
            f"({attachment.content_type or 'untyped'}); naming it only."
        )
        return _named_only(attachment)

    try:
        blobs = await handler(attachment, await _download(attachment))
    except AttachmentError as exc:
        log.info(f"Declined attachment {attachment.filename}: {exc}")
        return _named_only(attachment, f"({exc})")
    except Exception as exc:
        log.error(f"Failed to process attachment {attachment.filename}: {exc}")
        return _named_only(attachment, f"(could not be read: {exc})")
    # Stamped here rather than in every handler: whatever a handler made of
    # the file, ocr_image or recall_attachment can only find it again by id.
    for blob in blobs:
        blob.ref = _ref(attachment)
    return blobs


async def attachment_blobs(
    attachments: Sequence[Attachment | object],
) -> list[Blob]:
    """Every attachment on one message, read concurrently, in the order they
    were attached.

    gather preserves argument order, so the blobs land in the order the files
    were attached rather than the order they finished downloading — which is
    the order the message that talks about them assumes.
    """
    if not attachments:
        return []

    attachments = [to_attachment(a) for a in attachments]
    results = await asyncio.gather(
        *(process_attachment(a) for a in attachments), return_exceptions=True
    )

    blobs: list[Blob] = []
    for attachment, result in zip(attachments, results):
        # process_attachment is total, so this only fires on a bug in it —
        # but the old code dropped such results silently, which is how a
        # whole message's attachments could vanish without a trace.
        if isinstance(result, BaseException):
            log.warning(f"Processing {attachment.filename} raised: {result}")
            blobs += _named_only(attachment)
            continue
        blobs += result
    return blobs


async def download_image_as_base64(attachment: Attachment | object) -> str | None:
    """An image attachment as base64, with no text extraction.

    For callers that only want pixels (the reaction handlers): same size cap
    and same shared session as the full pipeline, none of the OCR.
    """
    attachment = to_attachment(attachment)
    try:
        return base64.b64encode(await _download(attachment)).decode("utf-8")
    except AttachmentError as exc:
        log.info(f"Skipped image {attachment.filename}: {exc}")
        return None
    except Exception as exc:
        log.error(f"Failed to download image {attachment.filename}: {exc}")
        return None


async def download_attachment_bytes(
    attachment: Attachment | object, *, raise_errors: bool = False
) -> bytes | None:
    """Any attachment's raw bytes, with no type-specific parsing.

    For callers that want the file itself rather than something extracted
    from it — knowledge_tools.remember saving an image or audio clip
    alongside its caption. Same size cap and shared session as the full
    pipeline; unlike process_attachment, a type nothing else understands is
    not an error here, only a file with no other meaning attached to it.
    Tools use raise_errors=True to retain the cause in their response.
    """
    attachment = to_attachment(attachment)
    try:
        return await _download(attachment)
    except AttachmentError as exc:
        log.info(f"Skipped attachment {attachment.filename}: {exc}")
        if raise_errors:
            raise
        return None
    except aiohttp.ClientResponseError as exc:
        # Do not expose signed CDN URLs from the exception's string form.
        error = f"Discord download returned HTTP {exc.status} ({exc.message})"
        log.warning(f"Failed to download attachment {attachment.filename}: {error}")
        if raise_errors:
            raise AttachmentError(error) from exc
        return None
    except asyncio.TimeoutError as exc:
        error = "Discord attachment download timed out"
        log.warning(f"Failed to download attachment {attachment.filename}: {error}")
        if raise_errors:
            raise AttachmentError(error) from exc
        return None
    except aiohttp.ClientError as exc:
        error = f"Discord attachment download failed ({type(exc).__name__})"
        log.warning(f"Failed to download attachment {attachment.filename}: {error}")
        if raise_errors:
            raise AttachmentError(error) from exc
        return None
    except Exception as exc:
        log.error(f"Failed to download attachment {attachment.filename}: {exc}")
        if raise_errors:
            raise AttachmentError(
                f"Attachment download failed ({type(exc).__name__})"
            ) from exc
        return None
