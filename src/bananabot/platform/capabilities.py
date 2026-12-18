"""
capabilities.py — optional features, as small Protocols.

A platform implements whichever of these it genuinely supports, on the same
adapter object. The core never assumes one: it asks `capabilities_of(adapter)`
(or `isinstance(adapter, Editable)`) and picks a fallback — buffer and send
once instead of live-editing, post a trace as a file instead of a thread, ask
for approval in text instead of buttons. Signatures are the minimum the core
needs, not a mirror of any one platform's API.
"""
from __future__ import annotations

from contextlib import AbstractAsyncContextManager
from typing import Any, Protocol, runtime_checkable

from bananabot.platform.adapter import Content, PlatformAdapter
from bananabot.platform.model import Conversation, Message, MessageRef, User


@runtime_checkable
class Editable(Protocol):
    """Edit and delete a message we sent — what live-streamed replies need."""

    async def edit(self, ref: MessageRef, content: Content) -> None: ...

    async def delete(self, ref: MessageRef) -> None: ...


@runtime_checkable
class History(Protocol):
    """Read past messages from the platform (backfill, search)."""

    async def fetch_history(
        self, conversation: Conversation, limit: int, before: str | None = None
    ) -> list[Message]: ...


@runtime_checkable
class Typing(Protocol):
    """A "bot is typing" indicator for the duration of a block."""

    def typing(self, conversation: Conversation) -> AbstractAsyncContextManager[None]: ...


@runtime_checkable
class Threads(Protocol):
    """Create a sub-conversation (used for thinking traces)."""

    async def create_thread(
        self, ref: MessageRef, name: str
    ) -> Conversation: ...


@runtime_checkable
class Reactions(Protocol):
    async def add_reaction(self, ref: MessageRef, emoji: str) -> None: ...


@runtime_checkable
class Interactive(Protocol):
    """Buttons/prompts the user can answer; returns the chosen option id, or
    None on timeout."""

    async def prompt(
        self,
        conversation: Conversation,
        text: str,
        options: list[tuple[str, str]],
        *,
        to: User | None = None,
        timeout: float = 120.0,
    ) -> str | None: ...


@runtime_checkable
class Polls(Protocol):
    async def create_poll(
        self,
        conversation: Conversation,
        question: str,
        answers: list[str],
        *,
        duration_hours: int = 24,
        multiple: bool = False,
    ) -> MessageRef: ...


@runtime_checkable
class Directory(Protocol):
    """Look up people and roles by name."""

    async def find_member(
        self, conversation: Conversation, query: str
    ) -> list[User]: ...


@runtime_checkable
class Commands(Protocol):
    """Register slash-style commands with the platform."""

    async def register_commands(self, commands: list[Any]) -> None: ...


@runtime_checkable
class Voice(Protocol):
    """Send a spoken reply (a voice message)."""

    async def send_voice(
        self, conversation: Conversation, audio: bytes, duration: float
    ) -> MessageRef: ...


CAPABILITIES: dict[str, type] = {
    "Editable": Editable,
    "History": History,
    "Typing": Typing,
    "Threads": Threads,
    "Reactions": Reactions,
    "Interactive": Interactive,
    "Polls": Polls,
    "Directory": Directory,
    "Commands": Commands,
    "Voice": Voice,
}


def capabilities_of(adapter: PlatformAdapter | object) -> frozenset[str]:
    """The names of the optional capabilities this adapter implements."""
    return frozenset(name for name, proto in CAPABILITIES.items() if isinstance(adapter, proto))
