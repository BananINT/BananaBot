"""What the prompt says about a Discord channel: its scroll-back and where it is."""
from __future__ import annotations

from typing import Any

import discord

from bananabot.interfaces.messages import Conversation, Message
from bananabot.pipeline import context
from bananabot.platform.discord.convert import to_conversation, to_message


def _scrollback(channel: Any, bot_id: int | str) -> tuple[Conversation | None, context.HistoryFetch | None]:
    """`channel` as the conversation and history reader the pipeline takes."""
    if getattr(channel, "id", None) is None:
        return None, None
    history = getattr(channel, "history", None)
    if not callable(history):
        return to_conversation(channel), None

    async def fetch(limit: int) -> list[Message]:
        return [to_message(m, bot_id=bot_id) async for m in history(limit=limit)]

    return to_conversation(channel), fetch


async def build_conversation(
    channel: discord.abc.Messageable | None = None,
    *,
    bot_id: int | str,
    bot_name: str,
    text: str,
    blobs: list[context.Blob] | None = None,
    speaker: str,
    trigger: Message | None = None,
    adapter=None,
    ambient: int | None = None,
    note: str = "",
) -> list[context.ChatMessage]:
    """`context.build_conversation` over a channel's own history."""
    conversation, fetch = _scrollback(channel, bot_id)
    return await context.build_conversation(
        bot_id=bot_id, bot_name=bot_name, text=text, blobs=blobs, speaker=speaker,
        trigger=trigger, adapter=adapter, conversation=conversation, fetch=fetch,
        ambient=ambient, note=note,
    )


async def channel_transcript(
    channel: discord.abc.Messageable | None = None,
    *,
    bot_id: int | str,
    bot_name: str,
    take: int,
    exclude: set[int | str] | None = None,
) -> tuple[str, int]:
    """`context.channel_transcript` over a channel's own history."""
    conversation, fetch = _scrollback(channel, bot_id)
    return await context.channel_transcript(
        bot_id=bot_id, bot_name=bot_name, take=take, conversation=conversation,
        fetch=fetch, exclude=exclude,
    )


def environment_tag(
    target: discord.Interaction | discord.Message | discord.abc.Messageable,
) -> str:
    """Where this request is happening, as one short line.

    Deliberately not a labelled key/value block: "Server Name: X" spends a
    token on a label whose meaning is obvious from the value's position, and
    this rides on every single request.

    The place only, never who asked. This sits within the first few dozen
    tokens of every prompt, so anything per-user in it invalidates the
    prefix cache for a channel each time a different person speaks — and it
    would be saying twice what the conversation already says, since every
    message carries its speaker's name.
    """
    if isinstance(target, (discord.Interaction, discord.Message)):
        channel = target.channel
        guild = target.guild
    else:
        channel = target
        guild = getattr(target, "guild", None)

    cid = getattr(channel, "id", None)
    channel_tag = f" (<#{cid}>)" if cid else ""
    where = f"#{channel.name}{channel_tag}" if getattr(channel, "name", None) else "a DM"
    if guild:
        where += f" in {guild.name}"
    return "\n\n" + context.tag("ENV", where)
