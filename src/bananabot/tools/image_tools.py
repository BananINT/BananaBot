"""
Putting a picture in the reply, generated or borrowed.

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

attach_images exists because Discord does not render `![alt](url)` — that
markdown extension simply isn't part of its parser, so a model told to "just
link the image" writes a line that displays as literal text. A bare image URL
on its own line *does* auto-embed, but that's an unfurl the client generates
client-side: unstyled, capped at a handful per message, and gone the moment
the link stops resolving. A real attachment (this tool, exactly like
generate_image) is the only reliable way to put a picture the model didn't
generate itself into a reply.
"""
from __future__ import annotations

import asyncio
import io
import re
import unicodedata
from typing import Annotated, Literal, NamedTuple, TypedDict
from urllib.parse import unquote, urlparse

import aiohttp
import httpx

from bananabot.interfaces.tools import set_tool_metadata
from bananabot.network.google_drive import direct_url
from bananabot.log import get_logger
from bananabot.network.network_safety import UnsafeURL, get_public
from bananabot.platform.capabilities import sends_files
from bananabot.tools.file_collector import AttachmentCollector, register_file_collector

log = get_logger(__name__)

# What the backend is asked for when the model doesn't say. Unsloth validates
# the range and rejects anything under 256 or over 2048, so an odd request
# fails loudly rather than being silently reinterpreted.
DEFAULT_SIZE = "1024x1024"
_SIZE_PATTERN = re.compile(r"^\d{3,4}x\d{3,4}$")

ImageSize = Literal[
    "1024x1024",
    "1280x768",
    "768x1280",
    "landscape",
    "portrait",
    "square",
]

SIZE_ALIASES: dict[str, str] = {
    "square": "1024x1024",
    "1:1": "1024x1024",
    "landscape": "1280x768",
    "wide": "1280x768",
    "16:9": "1344x768",
    "portrait": "768x1280",
    "tall": "768x1280",
    "9:16": "768x1344",
    "4:3": "1152x864",
    "3:4": "864x1152",
}

def destination_upload_limit() -> int:
    """The platform's actual allowance for this request's conversation, not a guess."""
    from bananabot.platform.request import upload_limit

    return upload_limit()

# Margin over the image endpoint's own HTTP timeout, so a slow render ends
# with the backend's timeout (which says what happened) rather than
# run_tool abandoning the call mid-wait.
_TOOL_MARGIN_SECONDS = 30.0


def generate_timeout_seconds() -> float:
    """generate_image's budget, read by tool_runner.run_tool in place of
    TOOL_TIMEOUT_SECONDS, which is sized for a web fetch. A first render
    after a cold load is minutes: the model weights come off disk, and the
    first pass builds the CUDA graphs."""
    from bananabot.settings.config import config

    return float(config.image_timeout_seconds) + _TOOL_MARGIN_SECONDS


class GeneratedImage(NamedTuple):
    filename: str
    data: bytes
    prompt: str


_collector = AttachmentCollector[GeneratedImage]("image")
register_file_collector(_collector, order=10)


def start_collecting() -> None:
    """Open a fresh holding area for this request."""
    _collector.start()


def take_pending() -> list[GeneratedImage]:
    """Hand over everything generated during this request, and reset."""
    return _collector.take()


def _hold(image: GeneratedImage) -> None:
    _collector.hold(image)


def hold_image(filename: str, data: bytes, prompt: str = "") -> None:
    """Queue an image to be attached to the outgoing Discord reply."""
    _hold(GeneratedImage(filename, data, prompt))


def _filename(prompt: str) -> str:
    """A readable filename from the prompt, so a channel full of them can be
    told apart without opening each one."""
    plain = "".join(c for c in unicodedata.normalize("NFKD", prompt) if not unicodedata.combining(c))
    slug = re.sub(r"[^a-z0-9]+", "-", plain.lower()).strip("-")[:40].strip("-")
    return f"{slug or 'image'}.png"


@sends_files
async def generate_image(prompt: str, size: ImageSize = DEFAULT_SIZE) -> str:
    """
    Generate an original image, drawing, or illustration from a descriptive prompt.

    Args:
        prompt: Detailed visual description in English of what to draw.
        size: Pixel dimensions (e.g. '1024x1024', '1280x768', '768x1280') or aspect preset ('landscape', 'portrait', 'square').
    """
    from bananabot.interfaces.engine import ImageModelNotLoaded
    from bananabot.models.model_targets import targets

    backend = targets["image"].backend
    if backend is None:
        return (
            "Error: Image generation isn't available: "
            f"{targets['image'].provider.display_label} can't do it."
        )

    if not prompt or not prompt.strip():
        return "Error: no prompt given. Say what should be drawn."

    clean_size = (size or DEFAULT_SIZE).lower().replace(" ", "").replace("*", "x")
    if clean_size in SIZE_ALIASES:
        clean_size = SIZE_ALIASES[clean_size]

    if not _SIZE_PATTERN.match(clean_size):
        return (
            f"Error: '{size}' isn't a valid size. Use WIDTHxHEIGHT between "
            f"256x256 and 2048x2048, e.g. {DEFAULT_SIZE} or 'landscape'/'square'."
        )
    size = clean_size

    # The image target's own backend, on the image provider's endpoint —
    # whichever server that is, independent of chat.
    try:
        data = await backend.generate(prompt, size)
    except ImageModelNotLoaded as exc:
        return f"Error: {exc} Ask an admin to run /admin load slot:image."
    except httpx.TimeoutException:
        # httpx's timeout errors carry no message, so the generic branch
        # below told the model nothing ("Error generating the image: ").
        from bananabot.settings.config import config

        log.warning(f"Image generation timed out after {config.image_timeout_seconds}s.")
        return (
            f"Error: the image took longer than {config.image_timeout_seconds}s "
            "to render and was abandoned. Don't retry it in this reply; "
            "say it timed out (an admin can raise the image generation timeout)."
        )
    except Exception as exc:
        log.warning(f"Image generation failed: {exc}")
        return f"Error generating the image: {exc or type(exc).__name__}"

    limit = destination_upload_limit()
    if len(data) > limit:
        return (
            f"Error: the image came out at {len(data) // (1024 * 1024)}MB, over "
            "this channel's upload limit. Ask for a smaller size."
        )

    _hold(GeneratedImage(_filename(prompt), data, prompt))
    log.info(f"Generated a {size} image ({len(data) // 1024}KB) for: {prompt[:60]}")
    return f"[Image '{prompt[:50]}' generated ({size}) and attached to reply]"


# Announced as an attribute rather than an argument because run_tool is
# handed the bare callable — there is no call site in between that knows this
# tool is the slow one.
set_tool_metadata(generate_image, timeout=generate_timeout_seconds)

# Discord's own CDN can be slow on a cold fetch, but this is still "download
# one file," not a render — nowhere near a render's timeout.
ATTACH_TIMEOUT_SECONDS = 20.0

# Matches web_tools.WebFetch's — some hosts block requests with no
# browser-shaped User-Agent, and there's no reason for the two fetchers in
# this codebase to be told apart by one.
_USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
)


class WebImage(TypedDict):
    url: Annotated[str, "Direct http(s) address of the picture itself, or a Google Drive file link"]
    name: Annotated[str, "What it shows, in a few words: becomes the file's name"]


# How many pictures of one call are downloaded at a time.
_PARALLEL_DOWNLOADS = 6

_PICTURE_EXTENSION = re.compile(r"\.(?:png|jpe?g|gif|webp|svg|avif|bmp|ico)$", re.IGNORECASE)
_SVG = re.compile(rb"<svg[\s>]", re.IGNORECASE)


def _picture_kind(data: bytes, content_type: str) -> tuple[str, str] | None:
    """`(file extension, size in pixels or "")` of a picture, None for anything
    else. From the bytes first: file hosts serve pictures as plain downloads."""
    from PIL import Image

    try:
        with Image.open(io.BytesIO(data)) as picture:  # reads the header only
            extension = (picture.format or "png").lower()
            return {"jpeg": "jpg", "mpo": "jpg"}.get(extension, extension), f"{picture.width}x{picture.height}"
    except Exception:
        pass
    if "html" not in content_type and _SVG.search(data[:20_000]):
        return "svg", "vector"
    if content_type.startswith("image/"):
        return re.sub(r"[^a-z0-9]", "", content_type.split("/")[1].split("+")[0]) or "png", ""
    return None


async def _download_picture(session: aiohttp.ClientSession, url: str, name: str) -> tuple[GeneratedImage, str] | str:
    """The picture at `url` and its size in pixels, or what is wrong with it."""
    if not url.lower().startswith(("http://", "https://")):
        return "not a direct http(s) address"
    try:
        async with await get_public(session, direct_url(url)) as resp:
            if resp.status != 200:
                return f"HTTP {resp.status}"
            content_type = (resp.headers.get("Content-Type") or "").split(";")[0].strip().lower()
            limit = destination_upload_limit()
            data = bytearray()
            async for chunk in resp.content.iter_chunked(65536):
                data += chunk
                if len(data) > limit:
                    return f"over the {limit // (1024 * 1024)}MB upload limit of this channel"
    except UnsafeURL as exc:
        return f"unsafe address: {exc}"
    except asyncio.TimeoutError:
        return "took too long to download"
    except Exception as exc:
        log.warning(f"attach_images failed fetching {url}: {exc}")
        return str(exc) or type(exc).__name__

    kind = _picture_kind(bytes(data), content_type)
    if kind is None:
        return f"not a picture ({content_type or 'unknown type'}); give the address of the image file itself"
    extension, size = kind
    label = name or unquote(urlparse(url).path.rsplit("/", 1)[-1])
    stem = _filename(_PICTURE_EXTENSION.sub("", label)).rsplit(".", 1)[0]
    return GeneratedImage(f"{stem}.{extension}", bytes(data), label), size


@sends_files
async def attach_images(images: list[WebImage]) -> str:
    """
    Attach pictures from the web (logos, photos, icons…) to your reply as files, each
    from its own direct address, any number in one call.

    Args:
        images: Every picture to attach, each with url and name.
    """
    wanted: list[tuple[str, str]] = []
    for item in images if isinstance(images, list) else [images]:
        if isinstance(item, str):
            item = {"url": item}
        if isinstance(item, dict) and (url := str(item.get("url") or "").strip()):
            wanted.append((url, str(item.get("name") or item.get("caption") or "").strip()))
    if not wanted:
        return "Error: give the pictures as a list, each with url and name."

    gate = asyncio.Semaphore(_PARALLEL_DOWNLOADS)
    timeout = aiohttp.ClientTimeout(total=ATTACH_TIMEOUT_SECONDS)
    async with aiohttp.ClientSession(headers={"User-Agent": _USER_AGENT}, timeout=timeout) as session:

        async def one(url: str, name: str) -> tuple[GeneratedImage, str] | str:
            async with gate:
                return await _download_picture(session, url, name)

        results = await asyncio.gather(*(one(url, name) for url, name in wanted))

    attached: list[str] = []
    failed: list[str] = []
    used: set[str] = set()
    for (url, name), result in zip(wanted, results):
        if isinstance(result, str):
            failed.append(f"- {name or 'picture'}: {result} — {url}")
            continue
        image, size = result
        stem, extension = image.filename.rsplit(".", 1)
        filename, n = image.filename, 1
        while filename in used:
            n += 1
            filename = f"{stem}-{n}.{extension}"
        used.add(filename)
        _hold(image._replace(filename=filename))
        about = ", ".join(part for part in (size, f"{max(1, len(image.data) // 1024)} KB") if part)
        attached.append(f"- {filename} ({about}) from {url}")

    log.info(f"Attached {len(attached)} of {len(wanted)} picture(s) from the web")
    if not attached:
        return "Error: nothing was attached.\n" + "\n".join(failed)
    text = f"[{len(attached)} of {len(wanted)} attached to your reply]\n" + "\n".join(attached)
    return f"{text}\n\nNot attached:\n" + "\n".join(failed) if failed else text


# Dozens of pictures are one call.
set_tool_metadata(attach_images, timeout=180.0)
