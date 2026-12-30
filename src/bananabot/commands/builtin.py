"""
builtin.py — the neutral commands that make sense without Discord.

Imported for its side effect (registration) by `core`.

What each does on Discord lives in its cog; the generation machinery is
imported on use, so the gates stay importable without it.
"""
from __future__ import annotations

from datetime import datetime

from bananabot.pipeline import prompts, reply_details
from bananabot.reminders import reminders
from bananabot.interfaces.commands import CommandContext, CommandSpec, ParamSpec
from bananabot.commands.spec import command_name, register, registered
from bananabot.log import get_logger
from bananabot.interfaces.messages import Message, split_id
from bananabot.knowledge.skills import invocable_skills, quiet

log = get_logger(__name__)

# /tldr's own default and range.
TLDR_COUNT = 15
TLDR_BOUNDS = (2, 50)
# How far back `!roast` and `!summary` look for something to work on.
_LOOK_BACK = 20
_REMINDERS_SHOWN = 25


async def _ftg(ctx: CommandContext) -> None:
    from bananabot.pipeline.generation import cancel_active_op

    platform, native = split_id(ctx.message.author.id)
    # Abort bookkeeping predates namespaced ids and compares against the
    # requester's native Discord int; other platforms' ids are kept as given.
    by_id: int | str = int(native) if platform == "discord" and native.isdigit() else ctx.message.author.id
    if await cancel_active_op(ctx.message.conversation.id, by_id, ctx.message.author.name):
        await ctx.reply(FTG_CANCELLED)
    else:
        await ctx.reply(FTG_NOTHING)


FTG_NOTHING = "⚠️ There is no ongoing operation in this channel."
FTG_CANCELLED = "🗑️ **Forget This Garbage!** Cancelling the ongoing operation..."


async def _help(ctx: CommandContext) -> None:
    lines = [f"`{s.usage()}` — {s.description}" for s in registered()]
    text = "Mention me or DM me to chat. Commands:\n" + "\n".join(lines)
    if skills := invocable_skills():
        text += "\n\nSkills:\n" + "\n".join(f"`!{s.name}` — {quiet(s.description)}" for s in skills)
    await ctx.reply(text)


async def _link(ctx: CommandContext) -> None:
    from bananabot.access import account

    # In private only: in a group anyone could read the code and send it first.
    if ctx.message.conversation.kind != "dm":
        await ctx.reply("Send that to me in a private message.")
        return
    author = ctx.message.author
    if account.redeem_link_code(ctx.args["code"], author.id, author.name):
        await ctx.reply("Linked: I know you are the admin here now.")
    else:
        await ctx.reply("That code isn't valid. Make a new one on the dashboard's Account page.")


register(CommandSpec("ftg", "Forget This Garbage — cancel the ongoing operation here", _ftg))
register(CommandSpec("help", "This message", _help))
register(CommandSpec(
    "link", "Admin: link this chat to your account", _link,
    (ParamSpec("code", description="From the dashboard's Account page"),),
))


async def _info(ctx: CommandContext) -> None:
    from bananabot.rendering.details_card import card_text

    details = await reply_details.latest(ctx.message.conversation.id)
    await ctx.reply(card_text(details) if details else "I have no details for a reply here yet.")


async def _ask_model(ctx: CommandContext, system_prompt: str, request) -> None:
    """Answer with one model request through the platform's own reply path, so
    streaming, limits, lockdown, the footer and the details work as for chat.
    No tools, and the answer stays out of the history like the command."""
    from bananabot.pipeline.generation import run_managed_request
    from bananabot.rendering.helpers import lms_error_msg
    from bananabot.platform.reply_recording import recording

    sink = recording(ctx.adapter.reply_sink(ctx.message), ctx.adapter, hidden=True)
    try:
        await run_managed_request(sink=sink, system_prompt=system_prompt, messages=[request])
    except Exception as err:
        log.error(f"Error in a text command: {err}")
        await sink.notice_private(lms_error_msg(err))


async def _tldr(ctx: CommandContext) -> None:
    from bananabot.pipeline.context import ChatMessage, channel_transcript, tag

    me = ctx.adapter.self_user
    transcript, lines = await channel_transcript(
        adapter=ctx.adapter, conversation=ctx.message.conversation, bot_id=me.id, bot_name=me.name,
        take=ctx.args.get("count", TLDR_COUNT), exclude={ctx.message.id},
    )
    if lines < 2:
        await ctx.reply("⚠️ Not enough messages to summarize.")
        return
    await _ask_model(
        ctx, prompts.TLDR_TEXT_PROMPT, ChatMessage(role="user", content=tag("RECENT", transcript))
    )


async def _translate(ctx: CommandContext) -> None:
    from bananabot.pipeline.context import ChatMessage

    await _ask_model(
        ctx,
        prompts.TRANSLATE_PROMPT.replace("{LANGUAGE}", ctx.args["language"]),
        ChatMessage(role="user", content=ctx.args["text"]),
    )


async def _previous_message(ctx: CommandContext) -> Message | None:
    """The newest earlier message here that isn't a command, whoever wrote it."""
    from bananabot.pipeline.context import recent_messages, message_body
    from bananabot.pipeline.core import INFO_ALIASES

    me = ctx.adapter.self_user
    conversation = ctx.message.conversation
    found = await recent_messages(
        None, _LOOK_BACK, bot_id=me.id, adapter=ctx.adapter, conversation=conversation
    )
    for message in reversed(found):  # oldest first
        text = message.text.strip()
        if message.id == ctx.message.id or message.created_at > ctx.message.created_at:
            continue
        if command_name(text) or text in INFO_ALIASES:
            continue
        if message_body(message, me.id, me.name) or message.attachments:
            return message
    return None


async def _quoted_request(ctx: CommandContext, message: Message):
    """An earlier message as the whole request: its text and what its
    attachments hold (pictures, or their text for a model that can't see)."""
    from bananabot.pipeline.attachments import attachment_blobs
    from bananabot.pipeline.context import ChatMessage, message_body

    me = ctx.adapter.self_user
    blobs = await attachment_blobs(message.attachments)
    parts = [message_body(message, me.id, me.name)]
    parts += [f"<{b.kind} {b.name}>\n{b.text.strip()}\n</{b.kind}>" for b in blobs if b.text.strip()]
    images = [b.image for b in blobs if b.image]
    content = "\n\n".join(filter(None, parts)) or "(User sent an image with no text)"
    return ChatMessage(role="user", content=content, images=images)


async def _on_message_or_text(ctx: CommandContext, system_prompt: str, verb: str) -> None:
    from bananabot.pipeline.context import ChatMessage

    if text := ctx.args.get("text"):
        request = ChatMessage(role="user", content=text)
    elif previous := await _previous_message(ctx):
        request = await _quoted_request(ctx, previous)
    else:
        await ctx.reply(f"There is no earlier message here to {verb}. Type it after the command.")
        return
    await _ask_model(ctx, system_prompt, request)


async def _roast(ctx: CommandContext) -> None:
    await _on_message_or_text(ctx, prompts.BANANA_PROMPT, "roast")


async def _summary(ctx: CommandContext) -> None:
    await _on_message_or_text(ctx, prompts.NOTEPAD_PROMPT, "summarize")


def _when(timestamp: float) -> str:
    """A date and time on the bot's clock, with its offset: there is no
    knowing the reader's timezone here."""
    moment = datetime.fromtimestamp(timestamp).astimezone()
    offset = moment.strftime("%z")
    return f"{moment:%a %d %b %Y %H:%M} (UTC{offset[:3]}:{offset[3:5]})"


async def _reminders(ctx: CommandContext) -> None:
    from bananabot.reminders import reminder_scheduler

    user = ctx.message.author.id
    if (wanted := ctx.args.get("id")) is not None:
        # Scoped to the caller: a miss says the same whether the id is someone
        # else's or nobody's.
        if reminders.cancel(wanted, user_id=user):
            await ctx.reply(f"🗑️ Cancelled reminder #{wanted}.")
        else:
            await ctx.reply(f"⚠️ You have no pending reminder #{wanted}.")
        return
    pending = reminders.pending(user_id=user)
    if not pending:
        await ctx.reply("You have no reminders pending.")
        return
    lines = []
    for r in pending[:_REMINDERS_SHOWN]:
        line = f"#{r.id} {_when(r.due_at)} — {quiet(' '.join(r.note.split())[:150])}"
        if r.repeats:
            line += f" · 🔁 every {reminder_scheduler.interval(r.repeat_minutes * 60)}"
        if r.channel_id != ctx.message.conversation.id:
            line += " (set in another chat)"
        lines.append(line)
    if len(pending) > _REMINDERS_SHOWN:
        lines.append(f"…and {len(pending) - _REMINDERS_SHOWN} more.")
    await ctx.reply("⏰ Your reminders\n" + "\n".join(lines) + "\nCancel one with !reminders <id>.")


register(CommandSpec("info", "Details of my latest reply here (or send just ℹ️)", _info))
register(CommandSpec(
    "tldr", "Summarize the last messages here", _tldr,
    (ParamSpec("count", int, required=False, bounds=TLDR_BOUNDS),), runs_model=True,
))
register(CommandSpec(
    "translate", "Translate text", _translate, (ParamSpec("language"), ParamSpec("text")), runs_model=True,
))
register(CommandSpec("reminders", "Your reminders; give an id to cancel one", _reminders,
                     (ParamSpec("id", int, required=False),)))
register(CommandSpec(
    "roast", "Roast a text, or the message before", _roast,
    (ParamSpec("text", required=False),), runs_model=True,
))
register(CommandSpec(
    "summary", "Sum up a text, or the message before", _summary,
    (ParamSpec("text", required=False),), runs_model=True,
))
