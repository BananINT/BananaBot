"""
core.py — the platform-neutral front door for an incoming message.

`handle_message` runs the gates every platform shares, in the order they have
always run on Discord, and only then hands off to `answer`, the part that
still builds context and calls the model:

    0. record the message when the platform has no History of its own
    1. never answer ourselves
    2. other bots only when the admin allows it
    3. a pending text approval consumes "yes"/"no"
    4. text commands (all but those the platform serves natively)
    5. is it addressed to us at all (the adapter decides what that means)
    6. rate limit (silent for bots, a notice for people)

`answer` is optional: left out, the shared `bananabot.answer.answer_message`
runs with the sink the adapter makes for the message (imported on use, so the
gates stay importable without the generation machinery).
"""
from __future__ import annotations

from typing import Awaitable, Callable

from bananabot.bot_chat_state import is_bot_replies_enabled
from bananabot.commands import builtin  # noqa: F401 — registers the neutral commands
from bananabot.commands.spec import CommandContext, CommandError, command_name, parse, registered
from bananabot.log import get_logger
from bananabot.permissions import is_admin
from bananabot.platform.adapter import Content, PlatformAdapter
from bananabot.platform import record
from bananabot.platform import registry
from bananabot.platform.capabilities import Commands, History
from bananabot.platform.model import Message, MessageRef
from bananabot.rate_limiter import check_rate_limit, rate_limit_message

log = get_logger(__name__)

Answer = Callable[[Message], Awaitable[None]]
RateCheck = Callable[[str], Awaitable[tuple[bool, float]]]
Notify = Callable[[str], Awaitable[object]]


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
    # A platform that can't be asked for its history is served from the
    # record, so every message it delivers is written to it, ours and other
    # bots' included, before any gate can drop it. (Discord has History and is
    # recorded by its gateway cog, which also sees edits and deletions.)
    if not isinstance(adapter, History):
        await record.record(message)

    if message.author.id == adapter.self_user.id:
        return False
    if message.author.is_bot and not is_bot_replies_enabled():
        return False

    # A "yes"/"no" answers a pending text-reply approval, whatever the
    # platform's capabilities: the manager knows whether one is waiting here
    # (Discord's prompts are answered with reactions, so none is ever pending
    # as text and this never consumes a Discord message).
    from bananabot.authorization import authorization_manager

    if await authorization_manager.handle_text_reply(
        message.conversation.id, message.author.id, message.text
    ):
        return False

    # Likewise text commands: a platform that serves a command natively (what
    # its `register_commands` returned) must not also obey `!name` typed into
    # chat; every other command still runs as text.
    if await _run_text_command(adapter, message):
        return False

    if not adapter.is_addressed(message):
        return False

    allowed, retry_after = await (rate_check or check_rate_limit)(message.author.id)
    if not allowed:
        # A bot is told nothing: the notice would ping it, and a bot that
        # answers pings is exactly what got it rate-limited — the reply would
        # just keep the two of us going back and forth.
        if message.author.is_bot:
            log.info("Rate-limited bot %s, ignoring its ping", message.author.name)
            return False
        text = rate_limit_message(retry_after)
        if notify is not None:
            await notify(text)
        else:
            from bananabot.platform.reply import record_sent

            ref = await adapter.send(
                message.conversation,
                Content(text=text),
                reply_to=MessageRef(message.id, message.conversation.id),
            )
            if isinstance(ref, MessageRef):
                await record_sent(adapter, message.conversation, ref, text)
        return False

    if answer is None:
        from bananabot.answer import answer_message

        from bananabot.platform.reply import recording

        await answer_message(adapter, message, recording(adapter.reply_sink(message), adapter))
    else:
        await answer(message)
    return True


async def _run_text_command(adapter: PlatformAdapter, message: Message) -> bool:
    """Run `!name args` if the text is one; True when it was consumed."""
    if isinstance(adapter, Commands):
        name = command_name(message.text)
        if name is not None:
            # Fail closed: until the platform has said what it serves, assume
            # it serves every command, so none is run twice.
            served = registry.native_commands(adapter)
            if served is None:
                served = frozenset(spec.name for spec in registered())
            if name in served:
                return False
    ctx = CommandContext(adapter, message)
    try:
        parsed = parse(message.text)
    except CommandError as err:
        await ctx.reply(str(err))
        return True
    if parsed is None:
        return False
    spec, args = parsed
    if spec.admin_only and not is_admin(message.author.id):
        await ctx.reply("This command is admin only.")
        return True
    ctx.args = args
    await spec.handler(ctx)
    return True
