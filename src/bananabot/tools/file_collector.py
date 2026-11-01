"""
tools/file_collector.py — Centralized registration and draining of pending tool-generated files.
"""
from __future__ import annotations

from contextvars import ContextVar
from typing import Callable, Generic, TypeVar

from bananabot.log import get_logger

log = get_logger(__name__)

T = TypeVar("T")


class AttachmentCollector(Generic[T]):
    """Manages an isolated per-request collection queue for one tool subsystem."""

    def __init__(self, name: str, warn_on_uncollected: bool = True) -> None:
        self.name = name
        self.warn_on_uncollected = warn_on_uncollected
        self._var: ContextVar[list[T] | None] = ContextVar(
            f"bananabot_pending_{name}", default=None
        )

    def start(self) -> None:
        """Open a fresh holding area for the current request context."""
        self._var.set([])

    def hold(self, item: T) -> bool:
        """Queue an item if a collector is active in this context. Returns False if uncollected."""
        pending = self._var.get()
        if pending is None:
            if self.warn_on_uncollected:
                log.warning(f"A {self.name} file was generated with nothing collecting it; discarding.")
            return False
        pending.append(item)
        return True

    def take(self) -> list[T]:
        """Hand over everything queued during this request context, and reset."""
        items = self._var.get() or []
        self._var.set([])
        return items

    @property
    def is_active(self) -> bool:
        return self._var.get() is not None


_COLLECTORS: list[Callable[[], None]] = []


def register_collector_starter(starter: Callable[[], None]) -> None:
    """Register a starter callable to be invoked on start_all_collecting()."""
    if starter not in _COLLECTORS:
        _COLLECTORS.append(starter)


def start_all_collecting() -> None:
    """Initialize fresh holding areas across all registered tool collectors."""
    for starter in _COLLECTORS:
        try:
            starter()
        except Exception as exc:
            log.warning(f"Error starting attachment collector: {exc}")


def drain_all_pending_files() -> list[tuple[str, bytes]]:
    """Drain all pending file attachments produced by tools in the current context."""
    files: list[tuple[str, bytes]] = []

    try:
        from bananabot.tools.image_tools import take_pending as take_images

        for img in take_images():
            files.append((img.filename, img.data))
    except Exception:
        pass

    try:
        from bananabot.tools.sandbox_tools import take_pending as take_sandbox

        for sfile in take_sandbox():
            files.append((sfile.filename, sfile.data))
    except Exception:
        pass

    try:
        from bananabot.tools.knowledge_tools import take_pending as take_media

        for med in take_media():
            files.append((med.filename, med.data))
    except Exception:
        pass

    try:
        from bananabot.tools.music_tools import take_pending as take_music

        for trk in take_music():
            files.append((trk.filename, trk.data))
    except Exception:
        pass

    try:
        from bananabot.tools.speech_tools import take_pending as take_speech

        for sp in take_speech():
            files.append((sp.filename, sp.data))
    except Exception:
        pass

    try:
        from bananabot.tools.audio_tools import take_pending as take_audio

        for clip in take_audio():
            files.append((clip.filename, clip.data))
    except Exception:
        pass

    return files
