"""
tools/history_tools.py — pulling a picture back out of scroll-back.

context.py deliberately never sends the model a scroll-back image's pixels
(the "named, never fetched" rule) — a picture costs ~800 tokens of the
window whether or not anyone ends up asking about it, so build_conversation
renders it as an empty `<IMAGE name></IMAGE>` pair: something existed, you
weren't given it. This tool is the on-demand escape hatch: the model asks
for one by the name in its tag, and — on the engines where the tool round is
ours to extend — the picture is spliced into the conversation as a fresh
turn before the model continues, exactly where a live human would just look
up at the channel again.

The splicing itself isn't here. Like image_tools.generate_image, this
answers the model with a sentence and drops the bytes in a per-request
holding area (a ContextVar, safe for the same reason: one per asyncio task,
so two channels reloading an image at once can't collect each other's). The
difference is direction — generate_image's holding area feeds the *outgoing*
Discord reply, this one feeds *back into* the conversation the engine is
mid-way through building, which is why it's drained by openai_engine.py and
anthropic_engine.py, not by generation.py's finalize step.

Not offered on the LM Studio engine at all (tools/__init__.get_all_tools
filters it out): that engine hands its whole tool-calling loop to the SDK's
act(), which lets a tool return a string and nothing else — there is no hook
to splice a message into a round already in flight.
"""
from __future__ import annotations

from contextvars import ContextVar
from typing import NamedTuple

from bananabot.log import get_logger

log = get_logger(__name__)

# How far back to look for the named attachment. Deep enough to reach past
# the ambient window the model was shown (context.DEFAULT_AMBIENT_MESSAGES),
# since the whole point is reaching an image the current window dropped or
# never carried; bounded so a bogus name doesn't walk the entire channel.
HISTORY_SEARCH_LIMIT = 200


class ReloadedImage(NamedTuple):
    name: str
    data: str  # base64


_pending: ContextVar[list[ReloadedImage] | None] = ContextVar(
    "bananabot_pending_reloads", default=None
)


def start_collecting() -> None:
    """Open a fresh holding area for this request. Called by generation.py
    at the top of a request, same as image_tools.start_collecting."""
    _pending.set([])


def take_pending() -> list[ReloadedImage]:
    """Hand over everything reloaded since the last call, and reset.

    Called once per tool round by the engines that support splicing (not
    once per whole request), so an image reloaded early in a multi-round
    generation is spliced in for the very next round rather than sitting
    unused until the reply is already written.
    """
    images = _pending.get() or []
    _pending.set([])
    return images


async def reload_image(filename: str) -> str:
    """
    Bring an image's actual pixels back into view when you've only seen it
    named — an <IMAGE name></IMAGE> pair with nothing between the tags means
    the picture exists in this channel but wasn't shown to you. Call this
    with that exact name before answering anything that requires looking at
    it; never guess at an image's contents from its filename alone.

    Args:
        filename: The image's name, exactly as it appears in its <IMAGE
            name> tag.
    """
    from bananabot.attachments import download_image_as_base64
    from bananabot.tools.discord_context import current

    ctx = current()
    if ctx.channel is None:
        log.warning("reload_image called outside a bound request; refusing it.")
        return "Error: no channel to search from here."

    filename = (filename or "").strip()
    if not filename:
        return "Error: no filename given — use the name from the <IMAGE> tag."

    try:
        async for message in ctx.channel.history(limit=HISTORY_SEARCH_LIMIT):
            for attachment in message.attachments:
                if attachment.filename != filename:
                    continue
                if not (attachment.content_type or "").startswith("image/"):
                    return f"Error: '{filename}' isn't an image."

                data = await download_image_as_base64(attachment)
                if data is None:
                    return f"Error: '{filename}' could not be downloaded."

                images = _pending.get()
                if images is None:
                    log.warning(
                        "reload_image found nothing collecting it; discarding."
                    )
                    return (
                        "Error: this request can't have images spliced back "
                        "in — say you can't look it up right now."
                    )
                images.append(ReloadedImage(filename, data))
                log.info(f"Reloaded '{filename}' from channel history.")
                return (
                    f"Done — '{filename}' is back in view, in a fresh message "
                    "just above. Look at it before answering."
                )
    except Exception as exc:
        log.warning(f"reload_image failed searching history: {exc}")
        return f"Error searching the channel for '{filename}': {exc}"

    return (
        f"Error: no image named '{filename}' found in the last "
        f"{HISTORY_SEARCH_LIMIT} messages of this channel."
    )
