"""
For what is big enough to need the admin: anything security sensitive (today,
sandbox network access to uncommon hosts) and anything posted publicly on
behalf of the bot's account. Ordinary use, such as sending someone a message,
never comes here. The operation pauses until the admin answers, in the
conversation (from a chat linked to their account) or on the dashboard.

*What* to ask is decided here; *how* to ask is an `ApprovalChannel`: the
adapter's own (`NativeApprovals`), else a `yes`/`no` text reply.

The authorization scope is request-scoped by default: authorizations granted
during an AI response remain active only until that response completes.
"""
from __future__ import annotations

import asyncio
from typing import Any

from bananabot.log import get_logger
from bananabot.access import account
from bananabot.access.account import is_admin
from bananabot.access.network_policy import SandboxNetworkPolicy
from bananabot.interfaces.adapter import NativeApprovals, PlatformAdapter
from bananabot.interfaces.approvals import ApprovalChannel, ReactionApprovals
from bananabot.platform.approvals import TextReplyApprovals
from bananabot.interfaces.messages import Conversation, ensure_id
from bananabot.interfaces.authorization import AuthorizableAction, AuthorizationPolicy, PendingAuthorization

log = get_logger(__name__)


async def _approval_channel(adapter: PlatformAdapter, conversation: Conversation) -> ApprovalChannel:
    """The adapter's own approval channel, else the text-reply fallback that
    works on any adapter."""
    if isinstance(adapter, NativeApprovals):
        return await adapter.approval_channel(conversation)
    return TextReplyApprovals(adapter, conversation)


def _admin_mentions(approvals: ApprovalChannel, conversation: Conversation) -> str:
    """The admin's own chats on this platform, to ping them; "the admin" if none."""
    platform = conversation.id.partition(":")[0]
    here = [(i, name) for i, name in account.chats().items() if i.startswith(f"{platform}:")]
    return ", ".join(approvals.mention(i, name) for i, name in here) or "the admin"


class AuthorizationManager:
    """Central singleton managing expandable authorization requests."""

    def __init__(self) -> None:
        self._policies: dict[str, AuthorizationPolicy] = {}
        # prompt key -> PendingAuthorization; insertion order is age, which
        # `handle_text_reply` relies on to answer the oldest prompt first.
        self._pending: dict[int | str, PendingAuthorization] = {}

        # Register default policies
        self.register_policy(SandboxNetworkPolicy())

    def register_policy(self, policy: AuthorizationPolicy) -> None:
        self._policies[policy.category] = policy

    def is_allowed(self, category: str, target: str, details: dict[str, Any] | None = None) -> bool:
        policy = self._policies.get(category)
        if policy is None:
            return False
        return policy.is_automatically_allowed(target, details or {})

    def get_authorized_hosts(self, conversation: str) -> list[str]:
        policy = self._policies.get("sandbox_network")
        return policy.granted_targets(conversation) if policy else []

    def clear_request_authorizations(self, conversation: str | None = None) -> None:
        for policy in self._policies.values():
            policy.clear_request_authorizations(conversation)

    def has_pending_request(self, message_id: int | str) -> bool:
        return message_id in self._pending

    def get_pending_message_ids(self) -> set[int | str]:
        return set(self._pending.keys())

    async def cancel_pending_authorizations(self, channel_id: int | str | None = None) -> None:
        """Cancel and delete any pending authorization requests for a channel (or all channels).

        `channel_id` may be the native int generation.py passes for Discord or
        a namespaced conversation id.
        """
        wanted = None if channel_id is None else ensure_id(channel_id)
        to_cancel = [
            p
            for p in list(self._pending.values())
            if wanted is None or p.action.conversation_key == wanted
        ]
        for pending in to_cancel:
            self._pending.pop(pending.message_id, None)
            if not pending.future.done():
                pending.future.set_result(False)
            if pending.message and pending.channel is not None:
                await pending.channel.withdraw(pending.message)

    async def authorize_action(
        self,
        action: AuthorizableAction | None = None,
        timeout: float = 60.0,
        *,
        adapter: PlatformAdapter | None = None,
        conversation: Conversation | None = None,
    ) -> bool:
        """Request real-time authorization from a human.

        The adapter chooses how the prompt is shown (see `_approval_channel`).
        """
        assert action is not None, "authorize_action requires an action"
        # 1. Check if policy permits automatically
        policy = self._policies.get(action.category)
        details = {"conversation": action.conversation_key, **action.details}
        if policy and policy.is_automatically_allowed(action.target, details):
            return True

        if adapter is None:
            log.warning("No platform adapter available to authorize '%s'.", action.target)
            return False
        conversation = conversation or Conversation(id=action.conversation_key, kind="group")
        try:
            approvals = await _approval_channel(adapter, conversation)
        except Exception as exc:
            log.warning(f"Could not set up authorization in {conversation.id}: {exc}")
            return False
        op_key: int | str = conversation.id

        from bananabot.pipeline.generation import active_op_for

        op = active_op_for(op_key)
        prev_pause_status = op.pause_status if op else None
        if op:
            op.pause_status = f"⏳ Waiting for the admin to approve {action.target}…"

        requester_name = action.requester_name
        requester = approvals.mention(
            action.requester_key or action.requester_id,
            requester_name,
        )
        prompt_text = (
            f"🛡️ **Admin approval needed**\n"
            f"{action.description}: `{action.target}`\n"
            f"Asked for by {requester}\n\n"
            f"{approvals.instructions(_admin_mentions(approvals, conversation))}"
        )

        try:
            msg = await approvals.post(prompt_text)
        except Exception as exc:
            log.error(f"Failed to send authorization message: {exc}")
            if op:
                op.pause_status = prev_pause_status
            return False

        loop = asyncio.get_running_loop()
        future: asyncio.Future[bool] = loop.create_future()
        key = msg.id
        pending = PendingAuthorization(
            action=action, message_id=key, future=future, message=msg, channel=approvals
        )
        self._pending[key] = pending

        try:
            approved = await asyncio.wait_for(future, timeout=timeout)
            if approved and policy:
                policy.on_authorized(action.target, details)
            return approved
        except asyncio.TimeoutError:
            log.info(f"Authorization for '{action.target}' timed out after {timeout}s.")
            await approvals.resolve(
                msg,
                "timeout",
                f"⏰ **Not approved in time**\n"
                f"{action.description}: `{action.target}` (no answer within {timeout:.0f}s)",
            )
            return False
        finally:
            self._pending.pop(key, None)
            if op:
                op.pause_status = prev_pause_status

    def pending(self) -> list[PendingAuthorization]:
        """The requests waiting for an answer, oldest first."""
        return [p for p in self._pending.values() if not p.future.done()]

    async def answer_from_dashboard(self, key: str, approved: bool) -> bool:
        """Answer the request whose `message_id` is `key`; False if it is gone."""
        found = next((p for p in self.pending() if str(p.message_id) == key), None)
        if found is None:
            return False
        await self._settle(found, approved)
        return True

    async def _settle(self, pending: PendingAuthorization, approved: bool) -> None:
        """Record the answer and rewrite the prompt. The future is resolved
        first so the waiting tool resumes without waiting on the edit."""
        pending.future.set_result(approved)
        if not (pending.message and pending.channel is not None):
            return
        action = pending.action
        if approved:
            await pending.channel.resolve(
                pending.message,
                "granted",
                f"✅ **Approved by the admin**\n{action.description}: `{action.target}`",
            )
        else:
            await pending.channel.resolve(
                pending.message,
                "denied",
                f"🚫 **Denied by the admin**\n{action.description}: `{action.target}`",
            )

    async def handle_reaction(
        self,
        bot: object,
        message_id: int,
        user_id: int,
        emoji: str,
    ) -> bool:
        """Handle reaction on an authorization message. `bot` is the platform
        client that reported it, handed to the prompt's channel."""
        pending = self._pending.get(message_id)
        if pending is None or pending.future.done():
            return False
        channel = pending.channel
        if not isinstance(channel, ReactionApprovals):
            return False

        if not is_admin(user_id):
            if pending.message:
                await channel.remove_reaction(pending.message, bot, user_id, emoji)
            return False

        approved = channel.reaction_answer(emoji)
        if approved is None:
            return False
        await self._settle(pending, approved)
        return True

    async def handle_text_reply(self, conversation_id: str, author_id: str, text: str) -> bool:
        """Offer an incoming text message as an answer to a text-reply prompt.

        Returns True when the message was consumed (it answered the oldest
        pending prompt in that conversation), so the caller does not also
        treat it as a question for the model. Anything else — other words,
        someone who may not answer, no prompt waiting — is left alone.
        """
        answer = text.strip().lower()
        if answer in ("yes", "y"):
            approved = True
        elif answer in ("no", "n"):
            approved = False
        else:
            return False

        pending = next(
            (
                p
                for p in self._pending.values()
                if p.channel is not None and p.channel.answered_by_text_reply
                and not p.future.done()
                and p.action.conversation_key == conversation_id
            ),
            None,
        )
        if pending is None:
            return False
        if not is_admin(author_id):
            return False

        await self._settle(pending, approved)
        return True


authorization_manager = AuthorizationManager()
