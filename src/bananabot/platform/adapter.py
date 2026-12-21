"""
adapter.py — the minimum a chat platform must do for the core to run on it.

Deliberately small: connect, say who we are, decide whether a message is
addressed to us, and send. Everything else (edits, history, typing, threads,
reactions, polls…) is an optional capability in `capabilities.py`; the core
checks for one before using it and degrades when it is absent. A platform
that implements only this file is a complete, if plain, chat bot.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Protocol, runtime_checkable

from bananabot.platform.model import Conversation, Message, MessageRef, User

if TYPE_CHECKING:
    from bananabot.platform.reply import ReplySink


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

    # Optional, not part of the Protocol's required surface:
    #
    #   connected: bool (property) — whether the platform can serve right now.
    #       Without it the registry treats `self_user` resolving as connected.
    #   mention(user_id: str, name: str) -> str — how a message pings a user
    #       (Discord: `<@id>`). Without it a reminder says `@name`.
    #   conversation_sink(conversation_id: str, requester_id: str)
    #       -> ReplySink | None — a sink for a request nobody sent (a due
    #       reminder), so it gets a model-written answer like any other
    #       request. Without it (or returning None) such a message is sent
    #       as plain text through `send`.
    #   approval_channel(conversation) -> ApprovalChannel (sync or async) —
    #       how a security approval is shown and answered here
    #       (`platform/approvals.py`; Discord: a message with ✅/❌ reactions,
    #       answered through `AuthorizationManager.handle_reaction`).
    #       Without it the prompt is a text message answered with a `yes`/`no`
    #       reply, which the core feeds to the manager for any adapter.
    #   find_contacts(query, requester_id) -> list[Contact] and
    #       open_contact(contact) -> Conversation (both async) — who and where
    #       the bot can write to on someone's behalf (`platform/contacts.py`).
    #       Without them, the people whose direct messages are on record.
    #   latency (float | None property), voice_sessions() / leave_all_voice()
    #       — shown by the web admin when present (see `VoiceChannels`).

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


PlatformName = str  # a platform's catalogue name, e.g. "discord"
