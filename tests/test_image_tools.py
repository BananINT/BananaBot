"""
Tests for the generate_image tool.

Two things here can't be caught by reading the code. The first is the return
path: the tool answers the model in words and the channel in bytes, and if the
bytes stop arriving the only symptom is a bot that keeps promising pictures it
never sends. The second is the ContextVar holding area — two channels
generating at once must not collect into the same list, which a module-level
list would have done silently until someone else's image showed up in a reply.

No backend: the image target's backend is swapped for a fake.
"""
from __future__ import annotations

import asyncio
from unittest.mock import patch

import pytest


from bananabot.interfaces.tools import tool_metadata
from bananabot.models import model_targets  # noqa: E402
from bananabot.interfaces.engine import ImageModelNotLoaded  # noqa: E402
from bananabot.tools import image_tools  # noqa: E402

PNG = b"\x89PNG\r\n\x1a\n" + b"pretend this is pixels"


class _FakeBackend:
    def __init__(self, *, loaded: bool = True, catalog: list[str] | None = None) -> None:
        self.loaded = loaded
        self.catalog = catalog if catalog is not None else ["unsloth/FLUX.1-schnell-GGUF"]
        self.loads: list[str] = []
        self.prompts: list[tuple[str, str]] = []
        self.payload = PNG

    async def generate(self, prompt: str, size: str) -> bytes:
        if not self.loaded:
            raise ImageModelNotLoaded("No image model loaded.")
        self.prompts.append((prompt, size))
        return self.payload

    async def list_available(self, client=None) -> list[str]:
        return list(self.catalog)

    async def list_loaded(self, client=None) -> list[str]:
        return self.catalog[:1] if (self.loaded and self.catalog) else []

    async def load(self, model: str, client=None) -> None:
        self.loads.append(model)
        self.loaded = True


@pytest.fixture
def backend(monkeypatch):
    fake = _FakeBackend()
    holder = {"backend": fake}
    monkeypatch.setattr(
        model_targets.Target, "backend",
        property(lambda self: holder["backend"] if self.kind == "image" else None),
    )
    fake.holder = holder
    image_tools.start_collecting()
    yield fake
    image_tools.take_pending()


async def test_image_reaches_the_channel_not_the_conversation(backend) -> None:
    """The model gets prose; the bytes go to the holding area. Base64 in the
    tool result would be tens of thousands of tokens the model can't see."""
    result = await image_tools.generate_image("a sloth on a bicycle")

    assert "attached" in result.lower()
    assert "PNG" not in result and len(result) < 500

    pending = image_tools.take_pending()
    assert len(pending) == 1
    assert pending[0].data == PNG
    assert pending[0].filename == "a-sloth-on-a-bicycle.png"


async def test_taking_pending_clears_it(backend) -> None:
    """Two replies in a channel must not both carry the first one's image."""
    await image_tools.generate_image("first")
    assert len(image_tools.take_pending()) == 1
    assert image_tools.take_pending() == []


async def test_empty_slot_reports_failure_without_loading_or_resubmitting(backend) -> None:
    from unittest.mock import AsyncMock

    backend.loaded = False
    backend.generate = AsyncMock(side_effect=ImageModelNotLoaded("No image model loaded."))
    result = await image_tools.generate_image("a sloth")
    assert result.startswith("Error:")
    assert "/admin load slot:image" in result
    backend.generate.assert_awaited_once()
    assert backend.loads == []
    assert image_tools.take_pending() == []


async def test_a_loaded_model_is_not_reloaded(backend) -> None:
    await image_tools.generate_image("a sloth")
    assert backend.loads == []


@pytest.mark.parametrize(
    "size, expected",
    [("1280x768", "1280x768"), ("1280X768", "1280x768"), ("1280 x 768", "1280x768")],
)
async def test_size_is_normalised(backend, size, expected) -> None:
    await image_tools.generate_image("a sloth", size)
    assert backend.prompts[0][1] == expected


@pytest.mark.parametrize("size", ["huge", "1024", "x1024", "12x12", "10000x10000"])
async def test_bad_size_is_refused_before_the_backend(backend, size) -> None:
    result = await image_tools.generate_image("a sloth", size)
    assert result.startswith("Error:")
    assert backend.prompts == []


async def test_oversized_image_is_refused_rather_than_failing_on_upload(backend) -> None:
    with patch.object(image_tools, "destination_upload_limit", return_value=100):
        backend.payload = b"x" * 101
        result = await image_tools.generate_image("a sloth")
    assert result.startswith("Error:")
    assert image_tools.take_pending() == []


async def test_backend_failure_comes_back_as_text(backend) -> None:
    """A failing tool is not a failing generation — the model reads the error
    and carries on, same as every other tool."""

    async def _boom(prompt, size):
        raise RuntimeError("CUDA out of memory")

    backend.generate = _boom
    result = await image_tools.generate_image("a sloth")
    assert "CUDA out of memory" in result


async def test_provider_without_image_support_says_so(backend) -> None:
    backend.holder["backend"] = None
    result = await image_tools.generate_image("a sloth")
    assert "isn't available" in result
    assert image_tools.take_pending() == []


async def test_concurrent_requests_do_not_share_a_holding_area(backend) -> None:
    """The reason this is a ContextVar. Each generation runs in its own task,
    so each gets its own copy of the context and its own list."""

    async def one(prompt: str) -> list[str]:
        image_tools.start_collecting()
        await image_tools.generate_image(prompt)
        await asyncio.sleep(0)  # let the other task interleave
        return [img.prompt for img in image_tools.take_pending()]

    left, right = await asyncio.gather(one("a sloth"), one("a banana"))

    assert left == ["a sloth"]
    assert right == ["a banana"]


def test_the_tool_carries_its_own_timeout() -> None:
    """Without this the tool is dead on arrival: run_tool's default budget is
    TOOL_TIMEOUT_SECONDS (30s, sized for a web fetch) and a first render after
    a cold load takes minutes, so every image would come back 'abandoned'."""
    from bananabot.settings.config import config

    declared = tool_metadata(image_tools.generate_image).timeout
    assert callable(declared)
    assert declared() > config.tool_timeout_seconds
    # Past the HTTP wait, so a slow render ends with the backend's timeout.
    assert declared() > config.image_timeout_seconds


async def test_a_timed_out_render_says_so(monkeypatch) -> None:
    """httpx timeouts have an empty message; the model used to read
    'Error generating the image: ' and retry blind."""
    import httpx

    class _Slow:
        async def generate(self, prompt, size):
            raise httpx.ReadTimeout("")

    from bananabot.models.model_targets import targets

    monkeypatch.setattr(type(targets["image"]), "backend", property(lambda self: _Slow()))
    out = await image_tools.generate_image("a banana")
    assert "longer than" in out and "Don't retry" in out


def test_filename_survives_a_hostile_prompt() -> None:
    assert image_tools._filename("../../etc/passwd") == "etc-passwd.png"
    assert image_tools._filename("🍌🍌🍌") == "image.png"
    assert image_tools._filename("a" * 200).endswith(".png")
    assert len(image_tools._filename("a" * 200)) <= 44


async def test_generate_image_size_aliases(backend) -> None:
    # Test landscape preset resolves to 1280x768
    await image_tools.generate_image("a banana", size="landscape")
    assert backend.prompts[-1] == ("a banana", "1280x768")

    # Test square preset resolves to 1024x1024
    await image_tools.generate_image("a banana", size="square")
    assert backend.prompts[-1] == ("a banana", "1024x1024")

    # Test portrait preset resolves to 768x1280
    await image_tools.generate_image("a banana", size="portrait")
    assert backend.prompts[-1] == ("a banana", "768x1280")



# ── attach_images: pictures borrowed from the web ─────────────────────────────

class _Response:
    def __init__(self, status: int, content_type: str, body: bytes) -> None:
        self.status, self.headers, self.body, self.content = status, {"Content-Type": content_type}, body, self

    async def iter_chunked(self, size: int):
        for start in range(0, len(self.body), size):
            yield self.body[start:start + size]

    async def __aenter__(self):
        return self

    async def __aexit__(self, *_):
        return None


def _real_png(width: int = 4, height: int = 3) -> bytes:
    import io

    from PIL import Image

    out = io.BytesIO()
    Image.new("RGBA", (width, height)).save(out, "PNG")
    return out.getvalue()


@pytest.fixture
def web(monkeypatch):
    """`web[url] = (status, content type, body)`; whatever isn't there is a 404."""
    pages: dict[str, tuple[int, str, bytes]] = {}

    async def get(session, url, **_):
        return _Response(*pages.get(url, (404, "text/html", b"")))

    monkeypatch.setattr(image_tools, "get_public", get)
    image_tools.start_collecting()
    yield pages
    image_tools.take_pending()


async def test_many_pictures_go_in_one_call_under_the_names_given(web) -> None:
    web["https://a.example/bpm/logo.png"] = web["https://a.example/declic/logo.png"] = (200, "image/png", _real_png())
    result = await image_tools.attach_images([
        {"url": "https://a.example/bpm/logo.png", "name": "BPM.png"},
        {"url": "https://a.example/declic/logo.png", "name": "Déclic"},
        {"url": "https://a.example/gone.png", "name": "Gone"},
    ])
    assert [i.filename for i in image_tools.take_pending()] == ["bpm.png", "declic.png"]
    assert "2 of 3 attached" in result and "4x3" in result
    assert "- Gone: HTTP 404 — https://a.example/gone.png" in result


async def test_pictures_with_the_same_name_keep_apart(web) -> None:
    web["https://a.example/1/logo.png"] = web["https://a.example/2/logo.png"] = (200, "image/png", _real_png())
    # Bare addresses, as models also write them.
    await image_tools.attach_images(["https://a.example/1/logo.png", "https://a.example/2/logo.png"])
    assert [i.filename for i in image_tools.take_pending()] == ["logo.png", "logo-2.png"]


async def test_a_drive_link_is_downloaded_and_its_svg_recognised(web) -> None:
    from bananabot.network.google_drive import direct_url

    link = "https://drive.google.com/file/d/abcdefghijklmnop/view"
    # Drive serves an SVG as a plain download.
    web[direct_url(link)] = (200, "application/octet-stream", b'<?xml version="1.0"?>\n<svg viewBox="0 0 1 1"/>')
    result = await image_tools.attach_images([{"url": link, "name": "Mun'INT"}])
    assert [i.filename for i in image_tools.take_pending()] == ["mun-int.svg"]
    assert link in result


async def test_a_web_page_is_not_a_picture_even_with_an_svg_in_it(web) -> None:
    web["https://a.example/"] = (200, "text/html; charset=utf-8", b"<html><svg viewBox='0 0 1 1'></svg></html>")
    result = await image_tools.attach_images([{"url": "https://a.example/", "name": "x"}])
    assert result.startswith("Error:") and "not a picture (text/html)" in result
    assert image_tools.take_pending() == []


async def test_a_picture_over_the_upload_limit_is_left_out(web, monkeypatch) -> None:
    monkeypatch.setattr(image_tools, "destination_upload_limit", lambda: 20)
    web["https://a.example/big.png"] = (200, "image/png", _real_png())
    result = await image_tools.attach_images([{"url": "https://a.example/big.png", "name": "big"}])
    assert result.startswith("Error:") and "upload limit" in result
    assert image_tools.take_pending() == []
