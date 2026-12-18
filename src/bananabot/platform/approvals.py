"""
approvals.py — *how* to ask a human to approve something.

`authorization.py` decides *what* to ask (policy, prompt wording, who may
answer, timeouts). An `ApprovalChannel` is only the delivery side: put a
prompt in front of people, rewrite it once there is an outcome, take it away.
The core never assumes the channel is a Discord message with reactions, so a
platform that can only send text still gets a working (if plainer) approval
flow: `TextReplyApprovals` asks for a `yes`/`no` reply.

Answers do not flow through the channel. Each platform feeds them to the
manager in its own way (Discord reactions via `handle_reaction`, text replies
via `handle_text_reply`), which keeps this interface three methods long.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Literal

from bananabot.log import get_logger
from bananabot.platform.adapter import Content, PlatformAdapter
from bananabot.platform.capabilities import Editable
from bananabot.platform.model import Conversation, MessageRef, split_id

log = get_logger(__name__)

Outcome = Literal["granted", "denied", "timeout"]


class ApprovalChannel(ABC):
    """Delivery of one approval prompt. The `handle` returned by `post` is
    opaque to the manager and passed back to `resolve`/`withdraw`."""

    @abstractmethod
    def instructions(self, requester: str) -> str:
        """The tail of the prompt telling people how to answer; `requester`
        is the already-rendered mention of who the action is for."""

    @abstractmethod
    def mention(self, user: int | str, name: str = "") -> str:
        """How to name a user inside prompt text on this platform."""

    @abstractmethod
    async def post(self, prompt_text: str) -> Any:
        """Show the prompt and return its handle. Raising means it could not
        be shown, which the manager treats as a denial."""

    @abstractmethod
    async def resolve(self, handle: Any, outcome: Outcome, text: str) -> None:
        """Replace the prompt with `text` now that there is an outcome."""

    @abstractmethod
    async def withdraw(self, handle: Any) -> None:
        """Take the prompt away without an outcome (the request was cancelled)."""


class TextReplyApprovals(ApprovalChannel):
    """Approval for adapters with neither reactions nor buttons: the prompt is
    an ordinary message and the answer is a `yes`/`no` reply.

    Without `Editable` the prompt cannot be rewritten or removed, so the
    outcome is announced as a short follow-up message instead, and `withdraw`
    leaves the (now stale) prompt in place rather than guessing.
    """

    def __init__(self, adapter: PlatformAdapter, conversation: Conversation) -> None:
        self.adapter = adapter
        self.conversation = conversation

    def instructions(self, requester: str) -> str:
        return (
            "Reply `yes` to **authorize & allow** or `no` to **deny & block**.\n"
            f"-# Only the AI request initiator ({requester}) or the bot admin can answer."
        )

    def mention(self, user: int | str, name: str = "") -> str:
        if name:
            return name
        try:
            return split_id(user)[1] if isinstance(user, str) else str(user)
        except ValueError:
            return str(user)

    async def post(self, prompt_text: str) -> MessageRef:
        return await self.adapter.send(self.conversation, Content(text=prompt_text))

    async def resolve(self, handle: MessageRef, outcome: Outcome, text: str) -> None:
        try:
            if isinstance(self.adapter, Editable):
                await self.adapter.edit(handle, Content(text=text))
            else:
                await self.adapter.send(self.conversation, Content(text=text), reply_to=handle)
        except Exception as exc:
            log.debug(f"Failed to announce authorization outcome ({outcome}): {exc}")

    async def withdraw(self, handle: MessageRef) -> None:
        if isinstance(self.adapter, Editable):
            try:
                await self.adapter.delete(handle)
            except Exception:
                pass
