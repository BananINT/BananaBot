"""
Tests for the path a picture takes from Discord to an inference backend.

Every failure here looks the same from the outside — the bot answers as
though the image wasn't there, or the whole request 400s — and none of them
are visible by reading one function, because the picture passes through a
download, a re-encode and a request builder that each look correct alone:

  - `_download` has to come back with the *whole* file. aiohttp's `read(n)`
    returns up to n bytes, meaning whatever has arrived, so the obvious
    spelling of "read at most the cap" silently truncates a picture to its
    first chunk. Nothing downstream can tell that from a small image.
  - `prepare_image` has to refuse what it cannot decode rather than pass it
    on labeled as a JPEG. llama.cpp's loader answers `Failed to load image or
    audio file` and takes the entire reply down with it.
  - the request builder has to leave a refused picture behind and keep the
    turn, tags included, so the answer degrades to text instead of failing.
  - a video is only ever pictures by the time it leaves here, and the seek
    has to land where the frame's name says it did — a timestamp the model
    quotes back is worse than no timestamp if it's off.
"""
from __future__ import annotations

import asyncio
import base64
import io
import os
import shutil
import subprocess

import pytest
from aiohttp import web

os.environ.setdefault("DISCORD_TOKEN", "x")
os.environ.setdefault("ADMIN_USER_ID", "1")

import bananabot.attachments as attachments  # noqa: E402
from bananabot.context import ChatMessage  # noqa: E402
from bananabot.engine_payloads import prepare_image  # noqa: E402
from bananabot.engines import GenerationRequest  # noqa: E402
from bananabot.openai_engine import (  # noqa: E402
    _format_message,
    _Payload,
    _rejected_images,
)


def _png(size: tuple[int, int] = (64, 48)) -> bytes:
    from PIL import Image

    buf = io.BytesIO()
    Image.new("RGB", size, (200, 30, 30)).save(buf, format="PNG")
    return buf.getvalue()


# ── The download ──────────────────────────────────────────────────────────────


class _FakeAttachment:
    def __init__(self, size: int, url: str) -> None:
        self.filename = "shot.png"
        self.size = size
        self.url = url
        self.content_type = "image/png"


@pytest.fixture
async def serve():
    """A local server that dribbles a body out in chunks, like a CDN does."""
    sites = []

    async def _start(body: bytes, chunk: int = 16384):
        async def handler(request):
            resp = web.StreamResponse()
            await resp.prepare(request)
            for i in range(0, len(body), chunk):
                await resp.write(body[i : i + chunk])
                await asyncio.sleep(0)
            await resp.write_eof()
            return resp

        app = web.Application()
        app.router.add_get("/f", handler)
        runner = web.AppRunner(app)
        await runner.setup()
        site = web.TCPSite(runner, "127.0.0.1", 0)
        await site.start()
        sites.append(runner)
        port = runner.addresses[0][1]
        return f"http://127.0.0.1:{port}/f"

    yield _start

    await attachments.close_session()
    for runner in sites:
        await runner.cleanup()


async def test_download_returns_the_whole_file(serve) -> None:
    """The regression: a 1 MiB picture must not arrive as its first 32 KB."""
    body = _png((900, 900)) + bytes(1024 * 1024)
    url = await serve(body)

    data = await attachments._download(_FakeAttachment(len(body), url))

    assert len(data) == len(body)
    assert data == body


async def test_download_refuses_a_body_over_the_cap(serve, monkeypatch) -> None:
    """`size` is metadata and can lie, so the read is bounded a second time —
    which reading to EOF must not have quietly given up."""
    monkeypatch.setattr(attachments.config, "max_attachment_bytes", 64 * 1024)
    url = await serve(bytes(1024 * 1024))

    # Understates its size by a factor of a thousand, so only the bound on
    # the read itself can catch it.
    with pytest.raises(attachments.AttachmentError, match="larger than"):
        await attachments._download(_FakeAttachment(1024, url))


# ── The re-encode ─────────────────────────────────────────────────────────────


def test_prepare_image_normalises_to_something_stb_image_reads() -> None:
    """llama.cpp decodes with stb_image, so the wire format is PNG or JPEG
    whatever came in — a WebP upload included."""
    from PIL import Image

    buf = io.BytesIO()
    Image.new("RGB", (32, 32), (1, 2, 3)).save(buf, format="WEBP")

    prepared = prepare_image(base64.b64encode(buf.getvalue()).decode())

    assert prepared is not None
    assert prepared.media_type in ("image/png", "image/jpeg")
    raw = base64.b64decode(prepared.data)
    assert raw.startswith(b"\x89PNG\r\n\x1a\n") or raw.startswith(b"\xff\xd8\xff")


@pytest.mark.parametrize(
    "name, raw",
    [
        ("svg", b'<svg xmlns="http://www.w3.org/2000/svg" width="8" height="8"/>'),
        ("half a jpeg", _png()[: len(_png()) // 2]),
        ("not an image", b"nope"),
    ],
)
def test_prepare_image_refuses_what_it_cannot_decode(name, raw) -> None:
    """None, not the original bytes under a JPEG label: anything Pillow
    can't open is what the backend can't open either, and the backend says
    so by rejecting the request rather than the picture."""
    assert prepare_image(base64.b64encode(raw).decode()) is None


# ── The request ───────────────────────────────────────────────────────────────


def test_unreadable_image_leaves_a_text_turn_behind() -> None:
    """The tags stay — an empty `<IMAGE>` pair already means "this exists and
    you were not given it" — but nothing multimodal goes on the wire."""
    message = ChatMessage(
        role="user",
        content="<IMAGE broken.svg></IMAGE>",
        images=[base64.b64encode(b"<svg/>").decode()],
    )

    formatted = _format_message(message)

    assert formatted["content"] == "<IMAGE broken.svg></IMAGE>"


def test_readable_image_still_rides_inside_its_tags() -> None:
    message = ChatMessage(role="user", content="look:", images=[
        base64.b64encode(_png()).decode()
    ])

    parts = _format_message(message)["content"]

    assert [p["type"] for p in parts] == ["text", "image_url"]
    assert parts[1]["image_url"]["url"].startswith("data:image/")


class _BadRequest(Exception):
    """Stands in for openai.BadRequestError, which the degrade ladder only
    ever reads through `str()` and `.body`."""

    def __init__(self, message: str) -> None:
        super().__init__(message)
        self.body = {"error": {"message": message, "code": 400}}


@pytest.mark.parametrize(
    "message",
    [
        # Unsloth Studio's vision guard, ahead of llama-server.
        "Image provided but current GGUF model does not support vision.",
        # llama-server's own, forwarded verbatim by Unsloth's passthrough.
        'llama-server error: {"error":{"code":400,"message":"Failed to load '
        'image or audio file","type":"invalid_request_error"}}',
        "Failed to process image.",
    ],
)
def test_image_refusals_are_recognised(message) -> None:
    assert _rejected_images(_BadRequest(message)) is True


@pytest.mark.parametrize(
    "message",
    [
        "This model does not support tool calling",
        "context length exceeded",
        "Invalid value for 'response_format'",
    ],
)
def test_other_refusals_are_not_mistaken_for_image_ones(message) -> None:
    assert _rejected_images(_BadRequest(message)) is False


def test_a_refused_image_degrades_the_request_instead_of_failing_it() -> None:
    """The rung has to fire exactly once: the retry that follows must carry
    the question, and a second refusal must not loop."""
    request = GenerationRequest(
        client=None,
        system_prompt="be nice",
        messages=[
            ChatMessage(
                role="user",
                content="what is this? <IMAGE shot.png></IMAGE>",
                images=[base64.b64encode(_png()).decode()],
            )
        ],
        username="someone",
        model_id="text-only-gguf",
    )
    payload = _Payload(request)
    assert payload.has_images

    refusal = _BadRequest("Image provided but current GGUF model does not support vision.")
    assert payload.degrade(refusal, "text-only-gguf") is True

    turn = payload.messages[1]
    assert turn["content"] == "what is this? <IMAGE shot.png></IMAGE>"
    assert payload.has_images is False
    # Nothing left to drop, so the same refusal now fails the request rather
    # than retrying forever.
    assert payload.degrade(refusal, "text-only-gguf") is False


# ── Video ─────────────────────────────────────────────────────────────────────

ffmpeg_only = pytest.mark.skipif(
    shutil.which("ffmpeg") is None,
    reason="needs ffmpeg on PATH",
)


class _FakeVideo:
    def __init__(self, filename: str = "clip.mp4", content_type="video/mp4") -> None:
        self.filename = filename
        self.content_type = content_type
        self.size = 0
        self.url = "http://unused"


_STEP = 25  # brightness per elapsed second, in _clip below


def _clip(path, seconds: int = 10) -> bytes:
    """A clip whose brightness *is* its timestamp: a flat frame at luma
    `floor(t) * 25`, so reading one pixel of a still says which second it was
    taken from. Nothing burnt in as text — that would need tesseract, and a
    host with the binary but no language data reads it as blank."""
    subprocess.run(
        [
            "ffmpeg", "-y", "-loglevel", "error",
            "-f", "lavfi",
            "-i", f"color=c=black:size=1920x1080:rate=25:duration={seconds}"
                  ",format=gbrp"
                  f",geq=r='floor(T)*{_STEP}':g='floor(T)*{_STEP}'"
                  f":b='floor(T)*{_STEP}'",
            "-pix_fmt", "yuv420p", str(path),
        ],
        check=True,
    )
    return path.read_bytes()


def _second_of(blob) -> int:
    """Which second of the clip a still actually came from."""
    from PIL import Image

    img = Image.open(io.BytesIO(base64.b64decode(blob.image))).convert("L")
    return round(img.getpixel((img.width // 2, img.height // 2)) / _STEP)


@ffmpeg_only
async def test_a_video_becomes_five_timestamped_stills(tmp_path) -> None:
    """Both halves of the claim: five stills, and each one holding the moment
    its name says it does. The seek is what can silently be wrong, and a
    timestamp the model quotes back is worse than none if it's off."""
    data = _clip(tmp_path / "clip.mp4")

    blobs = await attachments._handle_video(_FakeVideo(), data)

    assert len(blobs) == attachments.VIDEO_FRAMES
    assert all(blob.kind == "IMAGE" and blob.image for blob in blobs)
    # The middle of each fifth of ten seconds, not the edges: frame zero of a
    # video is so often black or a title card.
    assert [b.name for b in blobs] == [
        f"clip.mp4 @ 0:0{s}" for s in (1, 3, 5, 7, 9)
    ]
    assert [_second_of(b) for b in blobs] == [1, 3, 5, 7, 9]


@ffmpeg_only
async def test_frames_are_scaled_down_but_never_up(tmp_path) -> None:
    from PIL import Image

    big = await attachments._handle_video(_FakeVideo(), _clip(tmp_path / "b.mp4"))
    raw = Image.open(io.BytesIO(base64.b64decode(big[0].image)))
    assert max(raw.size) == attachments.FRAME_LONG_EDGE  # 1920x1080 came down
    assert raw.size == (1024, 576)  # and kept its aspect ratio


@ffmpeg_only
async def test_reading_a_video_asks_for_nothing_but_ffmpeg(
    tmp_path, monkeypatch
) -> None:
    """ffprobe ships in its own package on a good number of hosts, and the
    frames were being lost over a number ffmpeg prints as well."""
    real = asyncio.create_subprocess_exec
    binaries = []

    async def _record(program, *args, **kwargs):
        binaries.append(program)
        return await real(program, *args, **kwargs)

    monkeypatch.setattr(asyncio, "create_subprocess_exec", _record)

    blobs = await attachments._handle_video(_FakeVideo(), _clip(tmp_path / "c.mp4"))

    assert len(blobs) == attachments.VIDEO_FRAMES
    assert set(binaries) == {"ffmpeg"}


# What ffmpeg says about a WebM whose container never learnt its own length —
# the muxer couldn't seek back to write one — but whose streams were tagged.
_WEBM_WITHOUT_A_CONTAINER_DURATION = b"""\
Input #0, matroska,webm, from '/tmp/clip.webm':
  Duration: N/A, start: 0.000000, bitrate: N/A
  Stream #0:0: Video: vp9 (Profile 0), yuv420p(tv, progressive), 320x240
    Metadata:
      DURATION        : 00:01:07.000000000
  Stream #0:1: Audio: opus, 48000 Hz, mono, fltp
    Metadata:
      DURATION        : 00:01:07.008000000
At least one output file must be specified
"""


async def test_a_container_with_no_duration_falls_back_to_its_streams(
    monkeypatch,
) -> None:
    """And to the *video* stream: the audio outlasts it by 8ms here, which is
    long enough to seek the last still past the final frame."""
    async def _canned(*args):
        return 1, b"", _WEBM_WITHOUT_A_CONTAINER_DURATION

    monkeypatch.setattr(attachments, "_spawn", _canned)

    assert await attachments._video_duration("/tmp/clip.webm") == 67.0


async def test_an_unreadable_video_names_itself_and_says_why(monkeypatch) -> None:
    """Total, like every other attachment failure: the model is told the clip
    exists and couldn't be read, rather than the request dying on it."""
    monkeypatch.setattr(
        attachments, "_download", lambda a: asyncio.sleep(0, result=b"not a video")
    )

    blobs = await attachments.process_attachment(_FakeVideo())

    assert len(blobs) == 1
    assert blobs[0].kind == "FILE" and blobs[0].name == "clip.mp4"
    assert not blobs[0].image
    assert "could not be read" in blobs[0].text


async def test_a_host_without_ffmpeg_says_so(monkeypatch) -> None:
    async def _no_binary(*args, **kwargs):
        raise FileNotFoundError(args[0])

    monkeypatch.setattr(asyncio, "create_subprocess_exec", _no_binary)
    monkeypatch.setattr(
        attachments, "_download", lambda a: asyncio.sleep(0, result=b"whatever")
    )

    blobs = await attachments.process_attachment(_FakeVideo())

    assert "isn't installed" in blobs[0].text


@pytest.mark.parametrize(
    "filename, content_type, handler",
    [
        ("clip.mp4", "video/mp4", "_handle_video"),
        # Discord labels its own player's uploads but not always a re-upload.
        ("clip.webm", None, "_handle_video"),
        ("shot.png", "image/png", "_handle_image"),
        ("notes.pdf", "application/pdf", "_handle_pdf"),
    ],
)
def test_dispatch(filename, content_type, handler) -> None:
    chosen = attachments._handler_for(_FakeVideo(filename, content_type))
    assert chosen is getattr(attachments, handler)


@pytest.mark.parametrize(
    "seconds, shown",
    [(0.4, "0:00"), (7.9, "0:07"), (62, "1:02"), (3727, "1:02:07")],
)
def test_timestamps_read_as_clock_positions(seconds, shown) -> None:
    assert attachments._timestamp(seconds) == shown
