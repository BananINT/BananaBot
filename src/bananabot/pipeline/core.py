"""
core.py — the platform-neutral front door for an incoming message.

`handle_message` runs the gates every platform shares, in the order they have
always run on Discord, and only then hands off to `answer`, the part that
still builds context and calls the model:

    0. record the message when the platform has no History of its own (a
       `!name` command about to be run is recorded hidden)
    1. never answer ourselves
    2. other bots only when the admin allows it
    3. a pending text approval consumes "yes"/"no"
    4. text commands (all but those the platform serves natively); one that
       asks the model something passes the rate limit first
    5. is it addressed to us at all (the adapter decides what that means, and
       a person typing `!name` of a skill is too)
    6. rate limit (silent for bots, a notice for people)

`answer` is optional: left out, the shared `bananabot.pipeline.answer.answer_message`
runs with the sink the adapter makes for the message (imported on use, so the
gates stay importable without the generation machinery).
"""
from __future__ import annotations

from typing import Awaitable, Callable

from bananabot.settings.flags import is_bot_replies_enabled
from bananabot.commands import builtin  # noqa: F401 — registers the neutral commands
from bananabot.interfaces.commands import CommandSpec
from bananabot.commands.spec import ChatCommandContext, CommandError, command_name, parse, registered
from bananabot.log import get_logger
from bananabot.access.account import is_admin
from bananabot.interfaces.adapter import Content, PlatformAdapter
from bananabot.platform import record
from bananabot.platform import registry
from bananabot.interfaces.capabilities import Commands, History
from bananabot.interfaces.messages import Message, MessageRef
from bananabot.access.rate_limiter import check_rate_limit, rate_limit_message
from bananabot.knowledge.skills import called_skill

log = get_logger(__name__)

Answer = Callable[[Message], Awaitable[None]]
RateCheck = Callable[[str], Awaitable[tuple[bool, float]]]
Notify = Callable[[str], Awaitable[object]]

# A message that is only this is `!info`, with or without the emoji variation.
INFO_ALIASES = frozenset({"\u2139", "\u2139\ufe0f"})


async def handle_message(
    adapter: PlatformAdapter,
    message: Message,
    answer: Answer | None = None,
    *,
    rate_check: RateCheck | None = None,
    notify: Notify | None = None,
) -> bool:
    """Run the shared gates; return True when `answer` was invoked.

    `answer` defaults to `answer.answer_message` replying through the
    adapter's own sink, which is all a platform needs to provide.

    `rate_check` and `notify` let a platform keep its own mechanics where they
    differ in detail (Discord's cog looks the limiter up through its own module
    and replies with `message.reply`); by default the limiter is the shared one
    and the notice goes out through `adapter.send` as a reply.
    """
    ignored = message.author.id == adapter.self_user.id or (
        message.author.is_bot and not is_bot_replies_enabled()
    )
    # Decided before recording: a command must never be in the model's history.
    command = None if ignored else _text_command(adapter, message)

    # A platform that can't be asked for its history is served from the
    # record, so every message it delivers is written to it, ours and other
    # bots' included, before any gate can drop it. (Discord has History and is
    # recorded by its gateway cog, which also sees edits and deletions.)
    if not isinstance(adapter, History):
        await record.record(message, hidden=command is not None)

    if ignored:
        return False

    # A "yes"/"no" answers a pending text-reply approval, whatever the
    # platform's capabilities: the manager knows whether one is waiting here
    # (Discord's prompts are answered with reactions, so none is ever pending
    # as text and this never consumes a Discord message).
    from bananabot.access.authorization import authorization_manager

    if await authorization_manager.handle_text_reply(
        message.conversation.id, message.author.id, message.text
    ):
        if not isinstance(adapter, History):
            await record.mark_deleted(message.conversation.id, message.id)
        return False

    if command is not None:
        await _run_text_command(adapter, message, command, rate_check, notify)
        return False

    # `!name` of a skill needs no mention. From a bot it does: bots that talk
    # in `!commands` must not set each other off.
    if not adapter.is_addressed(message) and (
        message.author.is_bot or called_skill(message, adapter.self_user) is None
    ):
        return False

    if not await _within_limit(adapter, message, rate_check, notify):
        return False

    if answer is None:
        from bananabot.pipeline.answer import answer_message

        from bananabot.platform.reply_recording import recording

        await answer_message(adapter, message, recording(adapter.reply_sink(message), adapter))
    else:
        await answer(message)
    return True


def _text_command(
    adapter: PlatformAdapter, message: Message
) -> tuple[CommandSpec, dict] | CommandError | None:
    """The `!name args` command this message is, what is wrong with its
    arguments, or None when it is not one to run here."""
    text = message.text
    if text.strip() in INFO_ALIASES and not message.attachments:
        text = "!info"
    name = command_name(text)
    if name is None:
        return None
    # A platform that serves a command natively (what its `register_commands`
    # returned) must not also obey `!name` typed into chat; every other command
    # still runs as text.
    if isinstance(adapter, Commands):
        # Fail closed: until the platform has said what it serves, assume it
        # serves every command, so none is run twice.
        served = registry.native_commands(adapter)
        if served is None:
            served = frozenset(spec.name for spec in registered())
        if name in served:
            return None
    try:
        parsed = parse(text)
    except CommandError as err:
        return err
    # As with skills: a command that runs the model needs a mention from a bot,
    # or bots that talk in `!commands` would set each other off.
    if parsed and parsed[0].runs_model and message.author.is_bot and not adapter.is_addressed(message):
        return None
    return parsed


async def _run_text_command(
    adapter: PlatformAdapter,
    message: Message,
    command: tuple[CommandSpec, dict] | CommandError,
    rate_check: RateCheck | None,
    notify: Notify | None,
) -> None:
    ctx = ChatCommandContext(adapter, message)
    if isinstance(command, CommandError):
        await ctx.reply(str(command))
        return
    spec, args = command
    if spec.admin_only and not is_admin(message.author.id):
        await ctx.reply("This command is admin only.")
        return
    if spec.runs_model and not await _within_limit(adapter, message, rate_check, notify, hidden=True):
        return
    ctx.args = args
    await spec.handler(ctx)


async def _within_limit(
    adapter: PlatformAdapter,
    message: Message,
    rate_check: RateCheck | None,
    notify: Notify | None,
    *,
    hidden: bool = False,
) -> bool:
    """The rate limit; over it, a person is told so (`hidden` from history)."""
    allowed, retry_after = await (rate_check or check_rate_limit)(message.author.id)
    if allowed:
        return True
    # A bot is told nothing: the notice would ping it, and a bot that answers
    # pings is exactly what got it rate-limited — the reply would just keep the
    # two of us going back and forth.
    if message.author.is_bot:
        log.info("Rate-limited bot %s, ignoring its ping", message.author.name)
        return False
    text = rate_limit_message(retry_after)
    if notify is not None:
        await notify(text)
        return False
    from bananabot.platform.reply_recording import record_sent

    ref = await adapter.send(
        message.conversation,
        Content(text=text),
        reply_to=MessageRef(message.id, message.conversation.id),
    )
    if isinstance(ref, MessageRef):
        await record_sent(adapter, message.conversation, ref, text, hidden=hidden)
    return False
