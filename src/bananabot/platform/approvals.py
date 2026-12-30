"""The approval channel that works on any adapter."""
from __future__ import annotations

from bananabot.log import get_logger
from bananabot.interfaces.adapter import Content, PlatformAdapter
from bananabot.interfaces.capabilities import Editable
from bananabot.interfaces.messages import Conversation, MessageRef, split_id
from bananabot.interfaces.approvals import ApprovalChannel, Outcome

log = get_logger(__name__)


class TextReplyApprovals(ApprovalChannel[MessageRef]):
    """Approval for adapters with neither reactions nor buttons: the prompt is
    an ordinary message and the answer is a `yes`/`no` reply.

    Without `Editable` the prompt cannot be rewritten or removed, so the
    outcome is announced as a short follow-up message instead, and `withdraw`
    leaves the (now stale) prompt in place rather than guessing.
    """

    answered_by_text_reply = True

    def __init__(self, adapter: PlatformAdapter, conversation: Conversation) -> None:
        self.adapter = adapter
        self.conversation = conversation

    def instructions(self, admin: str) -> str:
        return f"Only {admin} can answer: reply `yes` or `no` here, or use the dashboard."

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
