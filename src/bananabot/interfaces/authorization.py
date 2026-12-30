"""
What is asked of the admin, and the policies that decide what needs asking.
"""
from __future__ import annotations

import asyncio
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Optional

from bananabot.interfaces.approvals import ApprovalChannel, PromptHandle
from bananabot.interfaces.messages import ensure_id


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
    message: Optional[PromptHandle] = None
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

    def granted_targets(self, conversation: str) -> list[str]:
        """Targets granted for the response being written in `conversation`,
        sorted. Empty for a policy that keeps none."""
        return []
