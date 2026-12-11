"""
tools/discord_context.py — the live Discord handles a tool needs.

A tool call is a bare function call with model-supplied arguments — no
Discord object anywhere in it — so a tool that has to reach the bot client
itself (to list guilds) or read the channel it's running in (to search its
history) can't get either from its own parameters. `bind()` sets both for the
duration of one generation, the same way reminder_tools.origin binds who
asked and knowledge_tools.attribution binds who to credit: called once from
generation.run_managed_request, read by whichever tool needs it.

A ContextVar rather than a module global, because generations for different
channels run concurrently on the one engine and a tool run for one must not
see another's channel.
"""
from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import Any, Iterable, Iterator, Optional

import discord


@dataclass
class DiscordContext:
    bot: Optional[discord.Client]
    channel: Optional[discord.abc.Messageable]
    requester_id: int = 0
    requester_name: str = ""
    anchor_message_id: int = 0
    # Messages this request's own lookups (search, catch-up, read_message)
    # returned with attachments, by message id and by attachment id. The
    # attachment tools look here first, so a file found three channels away
    # or a thousand messages back can be opened by the id it was shown with.
    # Per request: what one requester was allowed to see never leaks into
    # another's lookups.
    seen: dict[int, Any] = field(default_factory=dict)

    @property
    def guild(self) -> Optional[discord.Guild]:
        return getattr(self.channel, "guild", None)


_NONE = DiscordContext(None, None, 0, "", 0)
_CONTEXT: ContextVar[DiscordContext] = ContextVar(
    "bananabot_discord_context", default=_NONE
)


@contextmanager
def bind(
    bot: Optional[discord.Client],
    channel: Optional[discord.abc.Messageable],
    requester_id: int = 0,
    requester_name: str = "",
    anchor_message_id: int = 0,
) -> Iterator[None]:
    token = _CONTEXT.set(
        DiscordContext(bot, channel, requester_id, requester_name, anchor_message_id)
    )
    try:
        yield
    finally:
        _CONTEXT.reset(token)


def current() -> DiscordContext:
    return _CONTEXT.get()


def note_messages(messages: Iterable[Any]) -> None:
    """Remember the messages a lookup showed, for find_attachment (see `seen`)."""
    ctx = _CONTEXT.get()
    if ctx is _NONE:
        return
    for message in messages:
        attachments = getattr(message, "attachments", None) or []
        if not attachments:
            continue
        ctx.seen[message.id] = message
        for att in attachments:
            if (att_id := getattr(att, "id", None)) is not None:
                ctx.seen[att_id] = message


def update_anchor_message_id(new_anchor_id: int) -> None:
    """Update anchor_message_id in current context (e.g. after paging history backwards)."""
    curr = _CONTEXT.get()
    if curr is not _NONE:
        # Tasks inherit the request object, not future ContextVar assignments.
        curr.anchor_message_id = new_anchor_id


def history_body(message) -> str:
    """Use the same artifact and markup rules as the ambient conversation."""
    from bananabot.context import _join_extras, clean_bot_message, neutralise_tags

    ctx = current()
    author = getattr(message, "author", None)
    bot_id = getattr(getattr(ctx.bot, "user", None), "id", None)
    text = getattr(message, "clean_content", None) or getattr(message, "content", "")
    own = bot_id is not None and getattr(author, "id", None) == bot_id
    if own or getattr(author, "bot", False) is True:
        text = clean_bot_message(text)
    return neutralise_tags(_join_extras(text, message, own=own))


async def requester_can_read(channel, *, history: bool = False) -> bool:
    """Fail closed when a guild requester's channel access cannot be verified."""
    ctx = current()
    guild = getattr(channel, "guild", None) or ctx.guild
    if guild is None:
        return channel is ctx.channel
    if not ctx.requester_id or guild is not ctx.guild:
        return False
    member = guild.get_member(ctx.requester_id)
    if member is None:
        try:
            member = await guild.fetch_member(ctx.requester_id)
        except discord.HTTPException:
            return False
    permissions = channel.permissions_for(member)
    if not permissions.view_channel or (history and not permissions.read_message_history):
        return False
    if isinstance(channel, discord.Thread) and channel.is_private() and not permissions.manage_threads:
        try:
            await channel.fetch_member(member.id)
        except discord.HTTPException:
            return False
    return True
