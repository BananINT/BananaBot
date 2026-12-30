"""
The minimum a chat platform must do for the core to run on it. Everything else
is optional (the protocols below `PlatformAdapter`, and capabilities.py) and the
core checks for it before using, so a platform implementing only
`PlatformAdapter` is a complete, if plain, chat bot.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal, Protocol, runtime_checkable

from bananabot.interfaces.messages import Conversation, Message, MessageRef, User

if TYPE_CHECKING:
    from bananabot.interfaces.approvals import ApprovalChannel
    from bananabot.interfaces.reply import ReplySink


class AdapterStartError(Exception):
    """`PlatformAdapter.start` raises this when the platform cannot start for a
    reason the operator has to fix (a bad token, say). The message is shown
    as is, without a traceback. Only that platform stops: the others and the
    web admin keep running (see `bootstrap.run`)."""


class AdapterNeedsSetup(AdapterStartError):
    """The platform has not been configured yet (a missing credential). It is
    shown as "needs setup", not as a failure."""


@dataclass(frozen=True)
class Limits:
    """What the platform will accept, so delivery can split and fall back
    instead of being rejected. `markdown` names the dialect the model's output
    should be formatted in (e.g. "discord", "plain")."""

    max_message_len: int
    max_upload_bytes: int  # 0: files can't be sent at all
    markdown: str = "plain"


@dataclass(frozen=True)
class OutgoingFile:
    filename: str
    data: bytes


@dataclass(frozen=True)
class Content:
    """One outgoing message: text and/or files."""

    text: str = ""
    files: tuple[OutgoingFile, ...] = ()


@runtime_checkable
class PlatformAdapter(Protocol):
    name: str
    limits: Limits

    @property
    def self_user(self) -> User: ...

    async def start(self) -> None:
        """Connect and serve; returns when the platform's client has stopped
        (for whatever reason). Run as a task by `bootstrap.run`, which
        registers the adapter first and calls `stop` on shutdown."""
        ...

    async def stop(self) -> None:
        """Disconnect. Must make a running `start` return, and be safe to
        call when `start` already ended."""
        ...

    def is_addressed(self, message: Message) -> bool:
        """Whether this message is talking to the bot (a DM, a mention, a
        reply to us) — the platform decides what that means."""
        ...

    async def send(
        self,
        conversation: Conversation,
        content: Content,
        reply_to: MessageRef | None = None,
    ) -> MessageRef: ...

    def reply_sink(self, message: Message) -> "ReplySink":
        """Where the answer to `message` goes: the object the generation
        machinery sends, edits and reports errors through."""
        ...


# ── Optional abilities ────────────────────────────────────────────────────────


@runtime_checkable
class Mentions(Protocol):
    def mention(self, user_id: str, name: str = "") -> str:
        """How a message pings this user. A platform without it gets `@name`."""
        ...


@runtime_checkable
class UnpromptedReplies(Protocol):
    def conversation_sink(self, conversation_id: str, requester_id: str) -> "ReplySink | None":
        """A sink for a request nobody sent (a due reminder), so it gets a
        model-written answer like any other request. Without it, or when it
        returns None, such a message is sent as plain text through `send`."""
        ...


@runtime_checkable
class NativeApprovals(Protocol):
    async def approval_channel(self, conversation: Conversation) -> "ApprovalChannel":
        """How a security approval is shown and answered here. Without it the
        prompt is a text message answered with a `yes`/`no` reply, which the
        core feeds to the authorization manager for any adapter."""
        ...


@dataclass(frozen=True)
class Contact:
    id: str  # the person's or channel's namespaced id
    name: str
    kind: Literal["person", "channel"]
    where: str  # the server or platform, to tell namesakes apart
    username: str = ""  # a second name it goes by, if any


@runtime_checkable
class ContactDirectory(Protocol):
    """Who and where the bot can write to on someone's behalf. The platform
    decides what the person asking may reach. Without it, the contacts are the
    people whose direct messages are on record."""

    async def find_contacts(self, query: str, requester_id: str) -> list[Contact]: ...

    async def open_contact(self, contact: Contact) -> Conversation: ...


@runtime_checkable
class ConnectionStatus(Protocol):
    @property
    def connected(self) -> bool:
        """Whether the platform can serve right now. Without it, it counts as
        connected when `self_user` resolves."""
        ...


@runtime_checkable
class UploadLimits(Protocol):
    def upload_limit_for(self, conversation: Conversation) -> int:
        """Largest file this conversation takes, in bytes, where that differs
        from `limits.max_upload_bytes`. Must not block."""
        ...


@runtime_checkable
class DeclaresCommands(Protocol):
    # Neutral command names served natively; in force from registration.
    native_commands: frozenset[str]


@runtime_checkable
class ReportsLatency(Protocol):
    @property
    def latency(self) -> float | None:
        """Gateway latency in seconds, shown by the web admin."""
        ...
