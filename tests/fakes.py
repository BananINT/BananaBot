"""
Shared in-memory platform doubles: a non-Discord platform ("fake") with and
without the History capability, and the sink it replies through.
"""
from __future__ import annotations

import asyncio
from datetime import datetime, timedelta, timezone

from bananabot.interfaces.adapter import Content, Limits
from bananabot.interfaces.messages import Conversation, Message, MessageRef, User
from bananabot.interfaces.reply import ReplySink, SentMessage

T0 = datetime.now(timezone.utc).replace(microsecond=0) - timedelta(days=1)
CONV = Conversation("fake:room", "group", None, "room")
DM = Conversation("fake:dm", "dm")
BOT = User("fake:bot", "Banana", True)
ALICE = User("fake:alice", "Alice")


def msg(n: int, text: str, *, author: User = ALICE, reply_to: str | None = None,
        mentions: tuple[User, ...] = (), conversation: Conversation = CONV) -> Message:
    return Message(
        id=f"fake:{n}", conversation=conversation, author=author, text=text,
        created_at=T0 + timedelta(minutes=n), reply_to=reply_to, mentions=mentions,
    )


class FakeSink(ReplySink):
    limits = Limits(2000, 1_000_000, "plain")
    capabilities = frozenset()

    def __init__(self, conversation: Conversation = CONV, requester: User = ALICE) -> None:
        self.conversation = conversation
        self.requester = requester
        self.bot_name = "Banana"
        self.sent: list[Content] = []
        self.private: list[str] = []

    async def send_first(self, content: Content) -> SentMessage:
        self.sent.append(content)
        return SentMessage(MessageRef(f"fake:out{len(self.sent)}", self.conversation.id), content)

    send_next = send_first

    async def notice_private(self, text: str) -> None:
        self.private.append(text)


class NoHistoryAdapter:
    """A platform with the basics only: no History, so it is served from the record."""

    name = "fake"
    limits = Limits(2000, 1_000_000, "plain")
    self_user = BOT

    def __init__(self) -> None:
        self.sink = FakeSink()
        self._stopped = asyncio.Event()
        self.sent: list[tuple[Conversation, Content]] = []

    async def start(self):
        await self._stopped.wait()

    async def stop(self):
        self._stopped.set()

    def is_addressed(self, message: Message) -> bool:
        return message.conversation.kind == "dm" or self.self_user in message.mentions

    async def send(self, conversation, content, reply_to=None):
        self.sent.append((conversation, content))
        return MessageRef(f"fake:sent{len(self.sent)}", conversation.id)

    def reply_sink(self, message: Message) -> ReplySink:
        return self.sink


class FakeAdapter(NoHistoryAdapter):
    """The same platform with history (and nothing else)."""

    def __init__(self, messages: list[Message] | None = None) -> None:
        super().__init__()
        self.messages = messages if messages is not None else []
        self.fetched: list[MessageRef] = []

    async def send(self, conversation, content, reply_to=None):
        ref = await super().send(conversation, content, reply_to)
        self.messages.append(Message(
            id=ref.id, conversation=conversation, author=self.self_user,
            text=content.text, created_at=T0 + timedelta(days=1, minutes=len(self.sent)),
        ))
        return ref

    async def fetch_history(self, conversation, limit, before=None):
        ordered = [m for m in self.messages if m.conversation.id == conversation.id]
        return list(reversed(ordered))[:limit]  # newest first

    async def fetch_message(self, ref: MessageRef):
        self.fetched.append(ref)
        return next((m for m in self.messages if m.id == ref.id), None)
