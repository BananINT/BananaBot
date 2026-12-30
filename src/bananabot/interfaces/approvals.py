"""
How a human is asked to approve something: only the delivery of the prompt.
Answers do not flow through the channel; each platform feeds them to the
authorization manager (reactions, text replies).
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Generic, Literal, Protocol, TypeVar


Outcome = Literal["granted", "denied", "timeout"]


class PromptHandle(Protocol):
    """A posted prompt. The manager files it under `id` and otherwise only
    hands it back to the channel that posted it."""

    @property
    def id(self) -> int | str: ...


HandleT = TypeVar("HandleT", bound=PromptHandle)


class ApprovalChannel(ABC, Generic[HandleT]):
    """Delivery of one approval prompt."""

    # True: a `yes`/`no` text reply in the conversation answers the prompt.
    answered_by_text_reply: bool = False

    @abstractmethod
    def instructions(self, admin: str) -> str:
        """The tail of the prompt telling the admin (already rendered as a
        mention) how to answer here."""

    @abstractmethod
    def mention(self, user: int | str, name: str = "") -> str:
        """How to name a user inside prompt text on this platform."""

    @abstractmethod
    async def post(self, prompt_text: str) -> HandleT:
        """Show the prompt and return its handle. Raising means it could not
        be shown, which the manager treats as a denial."""

    @abstractmethod
    async def resolve(self, handle: HandleT, outcome: Outcome, text: str) -> None:
        """Replace the prompt with `text` now that there is an outcome."""

    @abstractmethod
    async def withdraw(self, handle: HandleT) -> None:
        """Take the prompt away without an outcome (the request was cancelled)."""


class ReactionApprovals(ApprovalChannel[HandleT]):
    """A prompt answered with a reaction on it."""

    @abstractmethod
    def reaction_answer(self, emoji: str) -> bool | None:
        """Approve (True), deny (False), or not an answer (None)."""

    @abstractmethod
    async def remove_reaction(self, handle: HandleT, client: object, user_id: int, emoji: str) -> None:
        """Take back a reaction from someone who may not answer. `client` is
        the platform client that reported it. Never raises."""
