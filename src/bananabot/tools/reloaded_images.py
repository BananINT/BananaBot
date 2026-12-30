"""Pictures a tool fetched, for the engine to show the model in the next round."""
from __future__ import annotations

from typing import NamedTuple

from bananabot.tools.file_collector import AttachmentCollector, register_collector_starter


class ReloadedImage(NamedTuple):
    name: str
    data: str  # base64


_collector = AttachmentCollector[ReloadedImage]("reloads", warn_on_uncollected=False)
register_collector_starter(_collector.start)


def start_collecting() -> None:
    """Open a fresh holding area for this request."""
    _collector.start()


def take_pending() -> list[ReloadedImage]:
    """Hand over everything reloaded since the last call, and reset."""
    return _collector.take()


def hold_reloaded(image: ReloadedImage) -> bool:
    """Queue a picture for the next round; False when nothing is collecting."""
    return _collector.hold(image)


# Tools whose pictures the engines attach to the result that asked for them.
IMAGE_SPLICING_TOOLS = ("recall_attachment", "watch_video")


def can_show_images() -> bool:
    """Whether recalled pixels will actually reach the model this request.

    Needs both a vision model and an engine that splices tool images into the
    next round — LM Studio's act() loop has no way to, and telling a model a
    picture is coming when none does is how it ends up describing one it never
    saw.
    """
    from bananabot.engines import engine
    from bananabot.models.model_state import model_supports_vision

    return model_supports_vision() and engine.shows_tool_images()
