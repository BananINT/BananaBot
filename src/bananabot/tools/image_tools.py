"""
image_tools.py — putting a picture in the reply, generated or borrowed.

The awkward part is not the generation, it's the return path. Every other
tool answers with a string that goes back into the conversation for the model
to read. An image can't: base64 in a tool result would be tens of thousands of
tokens of noise that evicts the conversation and that the model can't see
anyway (it is the *reply* that needs the picture, not the prompt).

So both tools here answer in two directions at once. The model gets a
sentence saying the image will be attached — enough for it to write a reply
that makes sense next to a picture — and the bytes go into a per-request
holding area that `generation.py` drains onto the outgoing Discord message.

That holding area is a ContextVar, which is what makes it safe: each
generation runs in its own asyncio task, contexts are copied per task, and two
channels generating at once therefore cannot collect each other's images. A
module-level list would have been a race with no symptom until the day someone
else's picture arrived in your reply.

attach_image exists because Discord does not render `![alt](url)` — that
markdown extension simply isn't part of its parser, so a model told to "just
link the image" writes a line that displays as literal text. A bare image URL
on its own line *does* auto-embed, but that's an unfurl the client generates
client-side: unstyled, capped at a handful per message, and gone the moment
the link stops resolving. A real attachment (this tool, exactly like
generate_image) is the only reliable way to put a picture the model didn't
generate itself into a reply.
"""
from __future__ import annotations

import re
from contextvars import ContextVar
from typing import NamedTuple

import aiohttp

from bananabot.log import get_logger

log = get_logger(__name__)

# What the backend is asked for when the model doesn't say. Unsloth validates
# the range and rejects anything under 256 or over 2048, so an odd request
# fails loudly rather than being silently reinterpreted.
DEFAULT_SIZE = "1024x1024"
_SIZE_PATTERN = re.compile(r"^\d{3,4}x\d{3,4}$")

# Discord's per-message upload ceiling on a free guild. A larger render is
# worth refusing here, with a sentence the model can relay, rather than
# generating for two minutes and failing on upload.
MAX_UPLOAD_BYTES = 8 * 1024 * 1024

# Read by tool_runner.run_tool in place of TOOL_TIMEOUT_SECONDS, which is
# sized for a web fetch. A first render after a cold load is minutes: the
# model weights come off disk, and the first pass builds the CUDA graphs.
GENERATE_TIMEOUT_SECONDS = 600.0


class GeneratedImage(NamedTuple):
    filename: str
    data: bytes
    prompt: str


_pending: ContextVar[list[GeneratedImage] | None] = ContextVar(
    "bananabot_pending_images", default=None
)


def start_collecting() -> None:
    """Open a fresh holding area for this request.

    Called by generation.py at the top of a request rather than lazily by the
    tool, so that a task which inherited a parent's context (and therefore its
    list) starts empty instead of appending to it.
    """
    _pending.set([])


def take_pending() -> list[GeneratedImage]:
    """Hand over everything generated during this request, and reset."""
    images = _pending.get() or []
    _pending.set([])
    return images


def _hold(image: GeneratedImage) -> None:
    images = _pending.get()
    if images is None:
        # No collector: a /tldr or a reaction, where the reply is an embed
        # with nowhere to hang an attachment. Say so rather than dropping it
        # silently — the model is about to promise the user a picture.
        log.warning("An image was generated with nothing collecting it; discarding.")
        return
    images.append(image)


def _filename(prompt: str) -> str:
    """A readable filename from the prompt, so a channel full of them can be
    told apart without opening each one."""
    slug = re.sub(r"[^a-z0-9]+", "-", prompt.lower()).strip("-")[:40].strip("-")
    return f"{slug or 'image'}.png"


async def generate_image(prompt: str, size: str = DEFAULT_SIZE) -> str:
    """
    Draw a new image from a description, when asked for a picture, drawing,
    artwork or illustration that doesn't exist yet. The image is attached to
    your reply automatically — describe it or comment on it, but never claim
    you cannot send images, and never paste a link or a file name.

    Args:
        prompt: What to draw, in English, as descriptive as you can make it.
        size: Pixel dimensions as WIDTHxHEIGHT, e.g. 1024x1024 or 1280x768.
    """
    from bananabot.engines import ImageModelNotLoaded, engine

    if not engine.supports_image_generation():
        return f"Image generation isn't available: {engine.describe()} can't do it."

    if not prompt or not prompt.strip():
        return "Error: no prompt given. Say what should be drawn."

    size = (size or DEFAULT_SIZE).lower().replace(" ", "").replace("*", "x")
    if not _SIZE_PATTERN.match(size):
        return (
            f"Error: '{size}' isn't a valid size. Use WIDTHxHEIGHT between "
            f"256x256 and 2048x2048, e.g. {DEFAULT_SIZE}."
        )

    # No client: every image endpoint is plain REST that the engines reach
    # with a client of their own (see OpenAIEngine._image_request and
    # UnslothEngine._request), so there is nothing here for the bot's chat
    # client to do. The parameter stays in the signature to match the rest of
    # the engine surface.
    try:
        data = await _generate_loading_if_needed(None, prompt, size)
    except ImageModelNotLoaded as exc:
        return f"Error: {exc} Ask an admin to run /admin load-image."
    except Exception as exc:
        log.warning(f"Image generation failed: {exc}")
        return f"Error generating the image: {exc}"

    if len(data) > MAX_UPLOAD_BYTES:
        return (
            f"Error: the image came out at {len(data) // (1024 * 1024)}MB, over "
            "Discord's upload limit. Ask for a smaller size."
        )

    _hold(GeneratedImage(_filename(prompt), data, prompt))
    log.info(f"Generated a {size} image ({len(data) // 1024}KB) for: {prompt[:60]}")
    return (
        f"Done — a {size} image of '{prompt}' has been generated and is "
        "attached to your reply. Comment on it naturally; don't link it."
    )


# Announced as an attribute rather than an argument because run_tool is
# handed the bare callable — there is no call site in between that knows this
# tool is the slow one.
generate_image.__tool_timeout__ = GENERATE_TIMEOUT_SECONDS

# Discord's own CDN can be slow on a cold fetch, but this is still "download
# one file," not a render — nowhere near GENERATE_TIMEOUT_SECONDS territory.
ATTACH_TIMEOUT_SECONDS = 20.0

# Matches web_tools.fetch_webpage's — some hosts block requests with no
# browser-shaped User-Agent, and there's no reason for the two fetchers in
# this codebase to be told apart by one.
_USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
)


async def attach_image(url: str, caption: str = "") -> str:
    """
    Attach an existing picture to your reply so it actually shows up — a
    result from web_search, an image link on a page you fetched, anything
    with a direct image URL that isn't one you're generating from
    scratch. Never write ![](url) or paste a bare link and call it shown —
    Discord doesn't render the markdown and a bare link is an unstyled,
    unreliable client-side unfurl at best. This is the only real way to
    put someone else's picture in front of the person you're answering.

    Args:
        url: The direct http(s) URL of the image — not a webpage that
            contains one, the image file itself.
        caption: What it's a picture of, for the filename. Optional.
    """
    url = (url or "").strip()
    if not url.lower().startswith(("http://", "https://")):
        return "Error: give a direct http(s) URL to the image file itself."

    try:
        headers = {"User-Agent": _USER_AGENT}
        timeout = aiohttp.ClientTimeout(total=ATTACH_TIMEOUT_SECONDS)
        async with aiohttp.ClientSession(headers=headers, timeout=timeout) as session:
            async with session.get(url) as resp:
                if resp.status != 200:
                    return f"Error: fetching that URL returned HTTP {resp.status}."
                content_type = (resp.headers.get("Content-Type") or "").split(";")[0].strip()
                if not content_type.startswith("image/"):
                    return f"Error: that URL isn't an image ({content_type or 'unknown type'})."

                data = bytearray()
                async for chunk in resp.content.iter_chunked(65536):
                    data += chunk
                    if len(data) > MAX_UPLOAD_BYTES:
                        return (
                            f"Error: that image is over the "
                            f"{MAX_UPLOAD_BYTES // (1024 * 1024)}MB upload limit."
                        )
    except Exception as exc:
        log.warning(f"attach_image failed fetching {url}: {exc}")
        return f"Error fetching that image: {exc}"

    ext = content_type.split("/")[-1].lower() or "png"
    if ext == "jpeg":
        ext = "jpg"
    filename = f"{_filename(caption or url).rsplit('.', 1)[0]}.{ext}"

    _hold(GeneratedImage(filename, bytes(data), caption or url))
    log.info(f"Attached an external image ({len(data) // 1024}KB) from: {url[:80]}")
    return (
        f"Done — the image is attached to your reply. Comment on it "
        "naturally; don't link it or write ![]() for it."
    )


async def _generate_loading_if_needed(client, prompt: str, size: str) -> bytes:
    """Generate, and load an image model first if that's what was missing.

    Attempt-then-load rather than check-then-generate: the check costs a round
    trip on every call to guard against a state that is normal only once, and
    it races anyway — an admin can unload between the check and the call.
    """
    from bananabot.engines import ImageModelNotLoaded, engine

    try:
        return await engine.generate_image(client, prompt, size)
    except ImageModelNotLoaded:
        pass

    # Same rule the chat slot uses when it finds itself empty — loaded wins,
    # else load the first the backend lists. Only the timing differs: chat
    # resolves up front because generating against an unloaded model just
    # fails, while here the 503 *is* the signal, so asking first would cost a
    # round trip on every call and still race an admin unloading.
    if not await engine.slots["image"].resolve(client):
        raise ImageModelNotLoaded(
            "No image model is loaded, and the backend lists none to load. "
            "Load one with /admin load slot:image."
        )
    return await engine.generate_image(client, prompt, size)
