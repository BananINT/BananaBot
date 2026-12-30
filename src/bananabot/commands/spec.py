"""
spec.py — neutral command definitions, a registry, and the text parser.

A platform with the `Commands` capability reports, from `register_commands`,
which of these it serves natively (Discord's slash commands); the core skips
exactly those names when typed as `!name` (see `core.handle_message`) so the
platform does not start reacting to them in chat on top. Every other command
is a text command.
"""
from __future__ import annotations

from typing import Any

from bananabot.interfaces.adapter import Content
from bananabot.interfaces.messages import MessageRef
from bananabot.platform.reply_recording import record_sent
from bananabot.interfaces.commands import CommandContext, CommandSpec, PREFIX, ParamSpec


class ChatCommandContext(CommandContext):
    """A command typed as `!name` in a chat."""

    async def reply(self, text: str) -> MessageRef:
        ref = await self.adapter.send(
            self.message.conversation,
            Content(text=text),
            reply_to=MessageRef(self.message.id, self.message.conversation.id),
        )
        if isinstance(ref, MessageRef):
            await record_sent(self.adapter, self.message.conversation, ref, text, hidden=True)
        return ref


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
