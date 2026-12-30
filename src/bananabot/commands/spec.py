"""
spec.py — neutral command definitions, a registry, and the text parser.

A platform with the `Commands` capability reports, from `register_commands`,
which of these it serves natively (Discord's slash commands); the core skips
exactly those names when typed as `!name` (see `core.handle_message`) so the
platform does not start reacting to them in chat on top. Every other command
is a text command.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Awaitable, Callable

from bananabot.platform.adapter import Content, PlatformAdapter
from bananabot.platform.model import Message, MessageRef
from bananabot.platform.reply import record_sent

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
class CommandContext:
    """What a handler gets: who asked, where, and the parsed arguments."""

    adapter: PlatformAdapter
    message: Message
    args: dict[str, Any] = field(default_factory=dict)

    async def reply(self, text: str) -> MessageRef:
        """Answer in the conversation the command was typed in. Like the
        command, the answer stays out of the model's history."""
        ref = await self.adapter.send(
            self.message.conversation,
            Content(text=text),
            reply_to=MessageRef(self.message.id, self.message.conversation.id),
        )
        if isinstance(ref, MessageRef):
            await record_sent(self.adapter, self.message.conversation, ref, text, hidden=True)
        return ref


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


_registry: dict[str, CommandSpec] = {}


def register(spec: CommandSpec) -> CommandSpec:
    _registry[spec.name] = spec
    return spec


def registered() -> list[CommandSpec]:
    return list(_registry.values())


def get(name: str) -> CommandSpec | None:
    return _registry.get(name.lower())


class CommandError(ValueError):
    """The text named a command but its arguments don't fit; the message is
    safe to show the user."""


def _convert(param: ParamSpec, raw: str) -> Any:
    try:
        if param.type is bool:
            if raw.lower() in ("true", "yes", "on", "1"):
                return True
            if raw.lower() in ("false", "no", "off", "0"):
                return False
            raise ValueError
        # "#3" is how ids are listed.
        value = param.type(raw.removeprefix("#") if param.type is int else raw)
    except ValueError:
        kind = "a number" if param.type is int else param.type.__name__
        raise CommandError(f"`{param.name}` must be {kind}.") from None
    if param.bounds and not param.bounds[0] <= value <= param.bounds[1]:
        raise CommandError(f"`{param.name}` must be between {param.bounds[0]} and {param.bounds[1]}.")
    if param.choices and str(value) not in param.choices:
        raise CommandError(f"`{param.name}` must be one of: {', '.join(param.choices)}.")
    return value


def command_name(text: str) -> str | None:
    """The lowercased name in `!name args`, or None when the text is not
    written as a command (whether or not that name is known)."""
    text = text.strip()
    if not text.startswith(PREFIX):
        return None
    words = text[len(PREFIX):].split(None, 1)
    # "! wow" is not a command.
    return words[0].lower() if words and not text[len(PREFIX)].isspace() else ""


def parse(text: str) -> tuple[CommandSpec, dict[str, Any]] | None:
    """`!name a b c` -> (spec, args), or None when the text is not a known
    command (so ordinary chat that happens to start with `!` is untouched).
    Raises `CommandError` when the command is known but its arguments are
    wrong. The last `str` parameter takes all the rest, line breaks included."""
    name = command_name(text)
    if name is None:
        return None
    rest = text.strip()[len(PREFIX) + len(name):]
    spec = get(name)
    if spec is None:
        return None
    rest = rest.strip()
    args: dict[str, Any] = {}
    for i, param in enumerate(spec.params):
        if not rest:
            if param.required:
                raise CommandError(f"Usage: `{spec.usage()}`")
            break
        last = i == len(spec.params) - 1
        if last and param.type is str:
            token, rest = rest, ""
        else:
            token, rest = (rest.split(None, 1) + [""])[:2]
        args[param.name] = _convert(param, token)
    if rest and spec.params:
        raise CommandError(f"Usage: `{spec.usage()}`")
    return spec, args
