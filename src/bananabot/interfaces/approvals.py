"""
How a human is asked to approve something: only the delivery of the prompt.
Answers do not flow through the channel; each platform feeds them to the
authorization manager (reactions, text replies).
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Literal


Outcome = Literal["granted", "denied", "timeout"]


class ApprovalChannel(ABC):
    """Delivery of one approval prompt. The `handle` returned by `post` is
    opaque to the manager and passed back to `resolve`/`withdraw`."""

    @abstractmethod
    def instructions(self, admin: str) -> str:
        """The tail of the prompt telling the admin (already rendered as a
        mention) how to answer here."""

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
