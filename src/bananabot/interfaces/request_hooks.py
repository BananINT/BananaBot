"""What a caller of a managed request plugs into it."""
from __future__ import annotations

from typing import Protocol

from bananabot.interfaces.reply import SentMessage


class UpdateCallback(Protocol):
    """Renders a streaming reply in place of the live view."""

    async def __call__(
        self, partial: str, model: str, state: str, sent: SentMessage | None, /
    ) -> SentMessage | None:
        """`state` is "animation" or "writing". Returns the message being
        streamed into, which is handed back as `sent` on the next call; None
        when there is none to track."""
        ...


class FinalizeCallback(Protocol):
    """Posts the finished reply in place of the live view. One that sends
    another message than `sent` reports it with `reply_details.note_sent`."""

    async def __call__(
        self,
        reply: str,
        model: str,
        used_vision: bool,
        tokens: int,
        tps: float,
        reasoning: str,
        sent: SentMessage | None,
        tool_events: list[dict] | None,
        /,
    ) -> None: ...


class CancelHandle(Protocol):
    """Stops a generation at the engine, without cancelling its task."""

    async def cancel(self) -> None: ...
