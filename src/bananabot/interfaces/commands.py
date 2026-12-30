"""
A platform-neutral command: its definition and what its handler gets.
"""
from __future__ import annotations

import abc
from dataclasses import dataclass, field
from typing import Any, Awaitable, Callable

from bananabot.interfaces.adapter import PlatformAdapter
from bananabot.interfaces.messages import Message, MessageRef


PREFIX = "!"


@dataclass(frozen=True)
class ParamSpec:
    name: str
    type: type = str  # str | int | bool
    required: bool = True
    description: str = ""
    choices: tuple[str, ...] = ()
    bounds: tuple[int, int] | None = None  # lowest and highest int accepted


@dataclass
class CommandContext(abc.ABC):
    """What a handler gets: who asked, where, and the parsed arguments."""

    adapter: PlatformAdapter
    message: Message
    args: dict[str, Any] = field(default_factory=dict)

    @abc.abstractmethod
    async def reply(self, text: str) -> MessageRef:
        """Answer in the conversation the command was typed in. Like the
        command, the answer stays out of the model's history."""


@dataclass(frozen=True)
class CommandSpec:
    name: str
    description: str
    handler: Callable[[CommandContext], Awaitable[None]]
    params: tuple[ParamSpec, ...] = ()
    admin_only: bool = False
    # Asks the model something, so it counts against the rate limit like chat.
    runs_model: bool = False

    def usage(self) -> str:
        parts = [f"{PREFIX}{self.name}"]
        parts += [f"<{p.name}>" if p.required else f"[{p.name}]" for p in self.params]
        return " ".join(parts)
