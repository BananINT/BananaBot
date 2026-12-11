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
import os
from unittest.mock import patch

import pytest

# config.py exits the process on a missing variable, and it's imported
# transitively by nearly everything. Satisfy it before the first import.
os.environ.setdefault("DISCORD_TOKEN", "x")
os.environ.setdefault("ADMIN_USER_ID", "1")

from bananabot import model_targets  # noqa: E402
from bananabot.engines import ImageModelNotLoaded  # noqa: E402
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
    from bananabot.config import config

    declared = getattr(image_tools.generate_image, "__tool_timeout__", None)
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

    from bananabot.model_targets import targets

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

