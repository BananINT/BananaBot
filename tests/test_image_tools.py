"""
Tests for the generate_image tool.

Two things here can't be caught by reading the code. The first is the return
path: the tool answers the model in words and the channel in bytes, and if the
bytes stop arriving the only symptom is a bot that keeps promising pictures it
never sends. The second is the ContextVar holding area — two channels
generating at once must not collect into the same list, which a module-level
list would have done silently until someone else's image showed up in a reply.

No backend: the engine singleton is swapped for a fake.
"""
from __future__ import annotations

import asyncio
import os

import pytest

# config.py exits the process on a missing variable, and it's imported
# transitively by nearly everything. Satisfy it before the first import.
os.environ.setdefault("DISCORD_TOKEN", "x")
os.environ.setdefault("ADMIN_USER_ID", "1")

import bananabot.engines as engines_module  # noqa: E402
from bananabot.engines import ImageModelNotLoaded, ImageSlot  # noqa: E402
from bananabot.tools import image_tools  # noqa: E402

PNG = b"\x89PNG\r\n\x1a\n" + b"pretend this is pixels"


class _FakeEngine:
    def __init__(self, *, loaded: bool = True, catalog: list[str] | None = None) -> None:
        self.loaded = loaded
        self.catalog = catalog if catalog is not None else ["unsloth/FLUX.1-schnell-GGUF"]
        self.loads: list[str] = []
        self.prompts: list[tuple[str, str]] = []
        self.payload = PNG
        # A real ImageSlot over a fake backend, so the load-when-empty rule
        # under test is the same code the chat slot runs.
        self.slots = {"image": ImageSlot(self)}

    def supports_image_generation(self) -> bool:
        return True

    def describe(self) -> str:
        return "fake backend"

    async def generate_image(self, client, prompt: str, size: str) -> bytes:
        if not self.loaded:
            raise ImageModelNotLoaded("No image model loaded.")
        self.prompts.append((prompt, size))
        return self.payload

    async def list_image_models(self, client) -> list[str]:
        return list(self.catalog)

    async def loaded_image_model(self, client) -> str | None:
        return self.catalog[0] if (self.loaded and self.catalog) else None

    async def load_image_model(self, client, model: str) -> None:
        self.loads.append(model)
        self.loaded = True


@pytest.fixture
def engine(monkeypatch):
    fake = _FakeEngine()
    monkeypatch.setattr(engines_module, "engine", fake)
    image_tools.start_collecting()
    yield fake
    image_tools.take_pending()


async def test_image_reaches_the_channel_not_the_conversation(engine) -> None:
    """The model gets prose; the bytes go to the holding area. Base64 in the
    tool result would be tens of thousands of tokens the model can't see."""
    result = await image_tools.generate_image("a sloth on a bicycle")

    assert "attached" in result.lower()
    assert "PNG" not in result and len(result) < 500

    pending = image_tools.take_pending()
    assert len(pending) == 1
    assert pending[0].data == PNG
    assert pending[0].filename == "a-sloth-on-a-bicycle.png"


async def test_taking_pending_clears_it(engine) -> None:
    """Two replies in a channel must not both carry the first one's image."""
    await image_tools.generate_image("first")
    assert len(image_tools.take_pending()) == 1
    assert image_tools.take_pending() == []


async def test_empty_slot_loads_a_model_and_retries(engine) -> None:
    """The requested behaviour: don't check first, just generate — and if
    that's the thing that was missing, load the first candidate and go again."""
    engine.loaded = False

    result = await image_tools.generate_image("a sloth")

    assert engine.loads == ["unsloth/FLUX.1-schnell-GGUF"]
    assert "attached" in result.lower()
    assert len(image_tools.take_pending()) == 1


async def test_empty_slot_with_no_candidates_reports_instead_of_hanging(engine) -> None:
    engine.loaded = False
    engine.catalog = []

    result = await image_tools.generate_image("a sloth")

    assert result.startswith("Error:")
    assert "/admin load" in result
    assert image_tools.take_pending() == []


async def test_a_loaded_model_is_not_reloaded(engine) -> None:
    await image_tools.generate_image("a sloth")
    assert engine.loads == []


@pytest.mark.parametrize(
    "size, expected",
    [("1280x768", "1280x768"), ("1280X768", "1280x768"), ("1280 x 768", "1280x768")],
)
async def test_size_is_normalised(engine, size, expected) -> None:
    await image_tools.generate_image("a sloth", size)
    assert engine.prompts[0][1] == expected


@pytest.mark.parametrize("size", ["huge", "1024", "x1024", "12x12", "10000x10000"])
async def test_bad_size_is_refused_before_the_backend(engine, size) -> None:
    result = await image_tools.generate_image("a sloth", size)
    assert result.startswith("Error:")
    assert engine.prompts == []


async def test_oversized_image_is_refused_rather_than_failing_on_upload(engine) -> None:
    engine.payload = b"x" * (image_tools.MAX_UPLOAD_BYTES + 1)
    result = await image_tools.generate_image("a sloth")
    assert result.startswith("Error:")
    assert image_tools.take_pending() == []


async def test_backend_failure_comes_back_as_text(engine) -> None:
    """A failing tool is not a failing generation — the model reads the error
    and carries on, same as every other tool."""

    async def _boom(client, prompt, size):
        raise RuntimeError("CUDA out of memory")

    engine.generate_image = _boom
    result = await image_tools.generate_image("a sloth")
    assert "CUDA out of memory" in result


async def test_engine_without_image_support_says_so(engine, monkeypatch) -> None:
    monkeypatch.setattr(engine, "supports_image_generation", lambda: False)
    result = await image_tools.generate_image("a sloth")
    assert "isn't available" in result
    assert image_tools.take_pending() == []


async def test_concurrent_requests_do_not_share_a_holding_area(engine) -> None:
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
    assert declared is not None
    assert declared > config.tool_timeout_seconds


def test_filename_survives_a_hostile_prompt() -> None:
    assert image_tools._filename("../../etc/passwd") == "etc-passwd.png"
    assert image_tools._filename("🍌🍌🍌") == "image.png"
    assert image_tools._filename("a" * 200).endswith(".png")
    assert len(image_tools._filename("a" * 200)) <= 44


async def test_generate_image_size_aliases(engine) -> None:
    # Test landscape preset resolves to 1280x768
    await image_tools.generate_image("a banana", size="landscape")
    assert engine.prompts[-1] == ("a banana", "1280x768")

    # Test square preset resolves to 1024x1024
    await image_tools.generate_image("a banana", size="square")
    assert engine.prompts[-1] == ("a banana", "1024x1024")

    # Test portrait preset resolves to 768x1280
    await image_tools.generate_image("a banana", size="portrait")
    assert engine.prompts[-1] == ("a banana", "768x1280")

