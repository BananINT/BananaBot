"""
builtin.py — the neutral commands that make sense without Discord.

Imported for its side effect (registration) by `core`.
"""
from __future__ import annotations

from bananabot.commands.spec import CommandContext, CommandSpec, ParamSpec, register, registered
from bananabot.platform.model import split_id


async def _ftg(ctx: CommandContext) -> None:
    from bananabot.generation import cancel_active_op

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
    await ctx.reply(
        "Mention me or DM me to chat. Commands:\n" + "\n".join(lines)
    )


async def _link(ctx: CommandContext) -> None:
    from bananabot.admin import account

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
