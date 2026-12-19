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
from typing import TYPE_CHECKING, Protocol, runtime_checkable

from bananabot.platform.adapter import Content, PlatformAdapter
from bananabot.platform.model import Conversation, Message, MessageRef, User

if TYPE_CHECKING:
    from bananabot.commands.spec import CommandSpec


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
    adapter is connected, with every neutral `CommandSpec`
    (`bananabot.commands.spec.registered()`). The adapter exposes what it can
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

    Optional extras on the adapter (not part of this Protocol), used by the
    web admin: `voice_sessions() -> list` (objects with `guild`, `channel`,
    `now_playing`) and `async leave_all_voice() -> int`.
    """

    async def join_voice(self, conversation: Conversation, user: User) -> str | None:
        """Join the voice channel `user` is in; None on success, else why not."""
        ...

    async def play_audio(self, conversation: Conversation, label: str, audio: bytes) -> str: ...

    async def leave_voice(self, conversation: Conversation) -> str: ...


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
    "VoiceChannels": VoiceChannels,
}


def capabilities_of(adapter: PlatformAdapter | object) -> frozenset[str]:
    """The names of the optional capabilities this adapter implements."""
    return frozenset(name for name, proto in CAPABILITIES.items() if isinstance(adapter, proto))


def requires(*capability_names: str):
    """Mark a tool as needing optional platform capabilities.

    Sets `fn.__requires__` on the original function and returns it unwrapped:
    tool schemas are derived from the function's own signature and docstring
    (`engines.payloads.describe_tool`), so a wrapper would risk changing what
    the model sees. Unknown names fail at import, so a typo can't silently
    turn into a tool that no platform ever offers.
    """
    unknown = [n for n in capability_names if n not in CAPABILITIES]
    if unknown:
        raise ValueError(f"unknown capability name(s): {', '.join(unknown)}")

    def mark(fn):
        fn.__requires__ = frozenset(capability_names)
        return fn

    return mark


def only_on(*platform_names: str):
    """Mark a tool as working on the named platforms only.

    For tools that still reach for one platform's own objects (a Discord
    guild, say) rather than going through the adapter: the capability gate
    alone would offer them to any platform that happens to implement
    `History`. Sets `fn.__platforms__` and returns `fn` unwrapped, like
    `requires`.
    """
    if not platform_names:
        raise ValueError("only_on needs at least one platform name")

    def mark(fn):
        fn.__platforms__ = frozenset(platform_names)
        return fn

    return mark


def supported_tools(tools, adapter: PlatformAdapter | object | None):
    """`tools` minus those needing a capability or platform `adapter` lacks,
    order kept.

    A tool without `__requires__` (every MCP tool, and most built-ins) is
    always kept. `adapter=None` means "don't filter" — callers that have no
    adapter (tests, schema dumps) get the full list as before.
    """
    if adapter is None:
        return list(tools)
    have = capabilities_of(adapter)
    name = getattr(adapter, "name", None)

    def offered(tool) -> bool:
        platforms = getattr(tool, "__platforms__", None)
        if platforms and name not in platforms:
            return False
        return getattr(tool, "__requires__", frozenset()) <= have

    return [t for t in tools if offered(t)]
