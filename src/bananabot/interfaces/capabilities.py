"""
Optional platform features. A platform implements whichever it genuinely
supports, on its adapter object. Shared code never assumes one: it checks
(`isinstance(adapter, Editable)`) and falls back when it is absent.
"""
from __future__ import annotations

from typing import TYPE_CHECKING, Protocol, runtime_checkable

from bananabot.interfaces.adapter import Content
from bananabot.interfaces.messages import Conversation, Message, MessageRef, User

if TYPE_CHECKING:
    from bananabot.interfaces.commands import CommandSpec


@runtime_checkable
class Editable(Protocol):
    """Edit and delete a message we sent — what live-streamed replies need."""

    async def edit(self, ref: MessageRef, content: Content) -> None: ...

    async def delete(self, ref: MessageRef) -> None: ...


@runtime_checkable
class History(Protocol):
    """Read past messages from the platform (backfill, search, the context
    window)."""

    async def fetch_history(
        self, conversation: Conversation, limit: int, before: str | None = None
    ) -> list[Message]:
        """The newest `limit` messages (before `before`, when given), newest
        first."""
        ...

    async def fetch_message(self, ref: MessageRef) -> Message | None:
        """One message by reference; None when it is gone or unreadable."""
        ...


@runtime_checkable
class Threads(Protocol):
    """Create a sub-conversation (used for thinking traces)."""

    async def create_thread(
        self, ref: MessageRef, name: str
    ) -> Conversation: ...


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
    """Look up people, channels and roles by name."""

    async def find_member(
        self, conversation: Conversation, query: str
    ) -> list[User]: ...

    async def find_channel(
        self, conversation: Conversation, query: str
    ) -> list[Conversation]: ...

    async def find_role(
        self, conversation: Conversation, query: str
    ) -> list[str]:
        """Names of the roles matching `query` (platforms without roles
        simply don't implement `Directory`)."""
        ...


@runtime_checkable
class Commands(Protocol):
    """The platform has a command surface of its own (slash commands).

    `bootstrap.run` calls `register_commands` once per such adapter, after the
    adapter is connected, with every neutral `CommandSpec`. The adapter exposes what it can
    natively and returns the *names* it now serves itself; the core then
    leaves exactly those alone and still runs every other spec as a `!name`
    text command. Returning an empty set keeps all text commands. Called
    right after the adapter is registered, so a platform that needs a
    connection first waits inside it. Until it has answered (or if it
    raises) the core fails closed: no `!name` text command is run for that
    platform. An adapter may instead declare a static `native_commands`
    set, in force from registration.
    """

    async def register_commands(self, specs: "list[CommandSpec]") -> set[str]: ...


@runtime_checkable
class Voice(Protocol):
    """Send a spoken reply (a voice message)."""

    async def send_voice(
        self, conversation: Conversation, audio: bytes, duration: float
    ) -> MessageRef: ...


@runtime_checkable
class VoiceChannels(Protocol):
    """Join the requester's voice channel, play audio into it, and leave.

    Distinct from `Voice` (a spoken *message* in the text channel): this is a
    live call. Each method returns a short status line for the model, since
    that is all the tools built on it do with the outcome.
    """

    async def join_voice(self, conversation: Conversation, user: User) -> str | None:
        """Join the voice channel `user` is in; None on success, else why not."""
        ...

    async def play_audio(self, conversation: Conversation, label: str, audio: bytes) -> str: ...

    async def leave_voice(self, conversation: Conversation) -> str: ...


@runtime_checkable
class VoiceOverview(VoiceChannels, Protocol):
    """Lets the web admin list the live calls and end them."""

    def voice_sessions(self) -> list:
        """Objects with `guild`, `channel` and `now_playing`."""
        ...

    async def leave_all_voice(self) -> int:
        """Leave every call; returns how many were left."""
        ...
