from __future__ import annotations

from typing import TYPE_CHECKING, Any

import discord

from bananabot.interfaces.messages import ensure_id, native_int

if TYPE_CHECKING:
    from bananabot.pipeline.generation import ActiveOp


async def send_private_error(
    bot: discord.Client,
    user_id: int,
    error_text: str,
    fallback: discord.Message | discord.abc.Messageable | None = None,
    view: discord.ui.View | None = None,
) -> discord.Message | None:
    """DM the calling user with an error instead of posting it publicly in the
    channel. Falls back to a channel reply only if the DM itself fails (e.g.
    the user has DMs disabled), so the error isn't silently dropped.

    A message is replied to and a channel is posted in: a request the bot
    raised itself (ChannelTarget — a reminder coming due) has no
    message behind it, and `.reply` on the channel would only fail into the
    same silence this function exists to avoid."""
    error_text = (error_text or "").strip() or "⚠️ An unexpected error occurred."
    try:
        user = bot.get_user(user_id) or await bot.fetch_user(user_id)
        kwargs: dict[str, Any] = {"content": error_text}
        if view is not None:
            kwargs["view"] = view
        return await user.send(**kwargs)
    except Exception:
        if fallback is not None:
            send = getattr(fallback, "reply", None) or getattr(fallback, "send", None)
            if send is None:
                return None
            try:
                kwargs = {"content": error_text}
                if view is not None:
                    kwargs["view"] = view
                return await send(**kwargs)
            except Exception:
                pass
    return None


async def send_cancellation_dms(
    bot: discord.Client,
    op: "ActiveOp",
    channel: discord.abc.Messageable,
) -> None:
    """DM the requester and the aborter about the cancellation."""
    if not op.aborted_by_id:
        return

    def _native(user_id: int | str) -> int:
        # Ids are native ints for Discord requests and may be namespaced
        # strings ("discord:1") when they came through a neutral sink.
        return user_id if isinstance(user_id, int) else native_int(user_id)

    same_person = ensure_id(op.requester_id) == ensure_id(op.aborted_by_id)

    channel_name = getattr(channel, "name", None)
    guild = getattr(channel, "guild", None)

    if channel_name and guild:
        location = f"in #{channel_name} of \"{guild.name}\""
    else:
        location = "in DM"

    # DM requester
    try:
        requester = await bot.fetch_user(_native(op.requester_id))
        if same_person:
            await requester.send(
                f"🗑️ **Forget This Garbage!** Your active operation {location} has been cancelled."
            )
        else:
            await requester.send(
                f"🗑️ **Forget This Garbage!** Your active operation {location} "
                f"was cancelled by **{op.aborted_by_name}**."
            )
    except Exception:
        pass

    # DM aborter (if different)
    if not same_person:
        try:
            aborter = await bot.fetch_user(_native(op.aborted_by_id))
            await aborter.send(
                f"🗑️ **Forget This Garbage!** You cancelled the active operation "
                f"requested by **{op.requester_name}** {location}."
            )
        except Exception:
            pass
