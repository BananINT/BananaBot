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
"""
from __future__ import annotations

import asyncio
import base64
import io
import os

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
