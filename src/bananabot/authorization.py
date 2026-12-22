"""
authorization.py — Expandable real-time authorization engine for BananaBot.

For what is big enough to need the admin: anything security sensitive (today,
sandbox network access to uncommon hosts) and anything posted publicly on
behalf of the bot's account. Ordinary use, such as sending someone a message,
never comes here. The operation pauses until the admin answers, in the
conversation (from a chat linked to their account) or on the dashboard.

*What* to ask lives here; *how* to ask is an `ApprovalChannel`
(`platform/approvals.py`): the adapter's own `approval_channel` (Discord
reactions), else a `yes`/`no` text reply.

The authorization scope is request-scoped by default: authorizations granted
during an AI response remain active only until that response completes.
"""
from __future__ import annotations

import asyncio
import fnmatch
import inspect
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Optional
from urllib.parse import urlparse

import discord

from bananabot.log import get_logger
from bananabot import account
from bananabot.permissions import is_admin
from bananabot.platform.approvals import ApprovalChannel, TextReplyApprovals
from bananabot.platform.discord.approvals import (  # noqa: F401  (re-exported)
    APPROVE_EMOJI,
    DENY_EMOJI,
    DiscordReactionApprovals,
)
from bananabot.platform.model import Conversation, ensure_id

log = get_logger(__name__)


@dataclass
class AuthorizableAction:
    category: str  # e.g. "sandbox_network", "command", "file"
    target: str  # e.g. "example.com", "rm -rf ..."
    description: str
    requester_id: int | str
    requester_name: str
    channel_id: int | str
    details: dict[str, Any] = field(default_factory=dict)
    # Namespaced ids for non-Discord requests. Discord callers keep filling the
    # native ints above (the prompt mentions `<@requester_id>`) and may leave
    # these empty; they only key the text-reply flow and cancellation.
    conversation_id: str = ""
    requester_key: str = ""

    @property
    def conversation_key(self) -> str:
        """The namespaced conversation this request was raised in."""
        if self.conversation_id:
            return self.conversation_id
        return ensure_id(self.channel_id) if self.channel_id else ""


@dataclass
class PendingAuthorization:
    action: AuthorizableAction
    # The key in `_pending`: the Discord message id, or the namespaced id of
    # the prompt on another platform.
    message_id: int | str
    future: asyncio.Future[bool]
    created_at: float = field(default_factory=time.monotonic)
    # The channel's handle on the prompt (a discord.Message for Discord).
    message: Any = None
    channel: Optional[ApprovalChannel] = None


class AuthorizationPolicy(ABC):
    @property
    @abstractmethod
    def category(self) -> str:
        """Category string identifier (e.g. 'sandbox_network')."""
        pass

    @abstractmethod
    def is_automatically_allowed(self, target: str, details: dict[str, Any]) -> bool:
        """Return True if target is pre-approved or safe without asking."""
        pass

    @abstractmethod
    def on_authorized(self, target: str, details: dict[str, Any]) -> None:
        """Hook invoked when authorization is granted for this response."""
        pass

    @abstractmethod
    def clear_request_authorizations(self, conversation: str | None = None) -> None:
        """Reset what was granted in `conversation` (None: everywhere) at the
        end of a response."""
        pass


class SandboxNetworkPolicy(AuthorizationPolicy):
    """Policy for sandbox outbound network requests.

    Common developer hosts (GitHub, PyPI, NPM, distro repositories, CDNs, DNS)
    are permitted automatically. All other hosts require real-time authorization.
    Authorizations persist only for the duration of the active response execution.
    """

    DEFAULT_COMMON_HOSTS = {
        # GitHub & Git repos
        "github.com",
        "*.github.com",
        "raw.githubusercontent.com",
        "*.githubusercontent.com",
        "gist.github.com",
        "gist.githubusercontent.com",
        "gitlab.com",
        "*.gitlab.com",
        # PyPI / Python
        "pypi.org",
        "*.pypi.org",
        "pythonhosted.org",
        "*.pythonhosted.org",
        "files.pythonhosted.org",
        "pypi.python.org",
        # NPM / Node / JavaScript
        "npmjs.org",
        "*.npmjs.org",
        "npmjs.com",
        "*.npmjs.com",
        "registry.npmjs.org",
        "registry.yarnpkg.com",
        "yarnpkg.com",
        # Linux distros (apt-get packages)
        "deb.debian.org",
        "*.debian.org",
        "security.debian.org",
        "archive.ubuntu.com",
        "security.ubuntu.com",
        # Common web asset CDNs
        "cdnjs.cloudflare.com",
        "cdn.jsdelivr.net",
        "unpkg.com",
        # Rust / Cargo / Go
        "crates.io",
        "*.crates.io",
        "proxy.golang.org",
        "sum.golang.org",
        # DNS servers & localhost
        "127.0.0.11",
        "1.1.1.1",
        "1.0.0.1",
        "8.8.8.8",
        "8.8.4.4",
        "9.9.9.9",
        "localhost",
        "127.0.0.1",
    }

    def __init__(self, extra_common_hosts: list[str] | None = None) -> None:
        self.common_hosts: set[str] = set(self.DEFAULT_COMMON_HOSTS)
        if extra_common_hosts:
            self.common_hosts.update(extra_common_hosts)
        # Hosts approved for the response being written, by conversation: a yes
        # in one chat says nothing about the others.
        self.request_authorized_hosts: dict[str, set[str]] = {}

    @property
    def category(self) -> str:
        return "sandbox_network"

    def normalize_host(self, host_or_url: str) -> str:
        cleaned = host_or_url.strip().lower()
        if "://" in cleaned:
            parsed = urlparse(cleaned)
            cleaned = parsed.netloc or parsed.path
        if ":" in cleaned:
            cleaned = cleaned.split(":")[0]
        return cleaned.strip("/.")

    def is_automatically_allowed(self, target: str, details: dict[str, Any]) -> bool:
        host = self.normalize_host(target)
        if not host:
            return True

        if host in self.request_authorized_hosts.get(details.get("conversation", ""), ()):
            return True

        for pattern in self.common_hosts:
            if pattern == host or fnmatch.fnmatch(host, pattern):
                return True

        return False

    def on_authorized(self, target: str, details: dict[str, Any]) -> None:
        host = self.normalize_host(target)
        if host:
            self.request_authorized_hosts.setdefault(details.get("conversation", ""), set()).add(host)
            log.info(f"Sandbox network host authorized for current response: '{host}'")

    def clear_request_authorizations(self, conversation: str | None = None) -> None:
        if conversation is None:
            self.request_authorized_hosts.clear()
        else:
            self.request_authorized_hosts.pop(conversation, None)


async def _approval_channel(adapter: Any, conversation: Conversation) -> ApprovalChannel:
    """The adapter's own approval channel (`approval_channel`, sync or async),
    else the text-reply fallback that works on any adapter."""
    make = getattr(adapter, "approval_channel", None)
    if callable(make):
        channel = make(conversation)
        if inspect.isawaitable(channel):
            channel = await channel
        return channel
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

    def get_policy(self, category: str) -> Optional[AuthorizationPolicy]:
        return self._policies.get(category)

    def is_allowed(self, category: str, target: str, details: dict[str, Any] | None = None) -> bool:
        policy = self._policies.get(category)
        if policy is None:
            return False
        return policy.is_automatically_allowed(target, details or {})

    def get_authorized_hosts(self, conversation: str) -> list[str]:
        policy = self._policies.get("sandbox_network")
        if isinstance(policy, SandboxNetworkPolicy):
            return sorted(policy.request_authorized_hosts.get(conversation, ()))
        return []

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
        adapter: Any = None,
        conversation: Conversation | None = None,
    ) -> bool:
        """Request real-time authorization from a human.

        The adapter chooses how the prompt is shown: its optional
        `approval_channel(conversation)` (Discord: a message answered with
        reactions), else `TextReplyApprovals`, a `yes`/`no` reply posted
        through `adapter.send`.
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

        from bananabot.generation import active_op_for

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
        bot: discord.Client,
        channel: discord.abc.Messageable,
        message_id: int,
        user_id: int,
        emoji: str,
    ) -> bool:
        """Handle reaction on an authorization message."""
        pending = self._pending.get(message_id)
        if pending is None or pending.future.done():
            return False

        if not is_admin(user_id):
            if pending.message:
                try:
                    user = bot.get_user(user_id) or discord.Object(user_id)
                    await pending.message.remove_reaction(emoji, user)
                except Exception:
                    pass
            return False

        if emoji == APPROVE_EMOJI:
            await self._settle(pending, True)
            return True

        if emoji == DENY_EMOJI:
            await self._settle(pending, False)
            return True

        return False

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
                if isinstance(p.channel, TextReplyApprovals)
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
