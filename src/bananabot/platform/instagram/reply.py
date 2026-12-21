"""reply.py — an answer in an Instagram DM: plain messages, sent once finished."""
from __future__ import annotations

import asyncio
from contextlib import contextmanager
from typing import TYPE_CHECKING, Iterator

from bananabot.log import get_logger
from bananabot.platform.adapter import Content
from bananabot.platform.model import Conversation, User
from bananabot.platform.reply import ReplySink, SentMessage
from bananabot.platform.request import RequestContext, bind_request

if TYPE_CHECKING:
    from bananabot.platform.instagram.adapter import InstagramAdapter

log = get_logger(__name__)

# Instagram drops the indicator by itself after a while.
TYPING_SECONDS = 15


class InstagramReplySink(ReplySink):
    def __init__(self, adapter: "InstagramAdapter", conversation: Conversation, requester: User) -> None:
        self._adapter = adapter
        self.limits = adapter.limits
        self.conversation = conversation
        self.requester = requester
        self.bot_name = adapter.self_user.name

    async def send_first(self, content: Content) -> SentMessage:
        return SentMessage(await self._adapter.send(self.conversation, content))

    send_next = send_first

    async def notice_private(self, text: str) -> None:
        """A DM is already private. A notice that cannot be delivered is logged:
        it usually reports a failure to deliver in the first place."""
        try:
            await self._adapter.send(self.conversation, Content(text=text))
        except Exception as exc:
            log.warning(f"Instagram: could not send a notice: {exc}")

    async def typing_loop(self) -> None:
        while True:
            try:
                await self._adapter.show_typing(self.conversation)
            except Exception as exc:
                log.debug(f"Instagram: no typing indicator: {exc}")
            await asyncio.sleep(TYPING_SECONDS)

    def environment_note(self) -> str:
        return (
            "\n\n<ENV>\nThis is a private Instagram direct message. Only plain text can be sent here: "
            "no Markdown, images, audio or other files, so do not generate or attach any. "
            "Keep replies short.\n</ENV>"
        )

    @contextmanager
    def bind_request(self, anchor_message_id: int = 0) -> Iterator[RequestContext]:
        with bind_request(RequestContext(
            adapter=self._adapter, conversation=self.conversation, requester=self.requester,
        )) as ctx:
            yield ctx
