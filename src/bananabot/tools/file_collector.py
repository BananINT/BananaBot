"""Per-request queues of what tools produce, and the drain of the files among them."""
from __future__ import annotations

from contextvars import ContextVar
from typing import Callable, Generic, TypeVar

from bananabot.interfaces.tools import PendingFile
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
_FILE_COLLECTORS: dict[int, AttachmentCollector] = {}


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


def register_file_collector(collector: AttachmentCollector, order: int) -> None:
    """Start `collector` with every request, and send what it holds (items are
    `PendingFile`s) with the reply, lowest `order` first."""
    register_collector_starter(collector.start)
    _FILE_COLLECTORS[order] = collector


def drain_all_pending_files() -> list[tuple[str, bytes]]:
    """Drain all pending file attachments produced by tools in the current context."""
    files: list[tuple[str, bytes]] = []
    for _, collector in sorted(_FILE_COLLECTORS.items()):
        try:
            item: PendingFile
            for item in collector.take():
                files.append((item.filename, item.data))
        except Exception:
            pass
    return files
