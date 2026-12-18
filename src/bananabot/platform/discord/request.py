"""
request.py — the Discord half of the per-request context.

`bind_discord` builds the neutral `RequestContext` (see `platform.request`)
and stashes the live SDK objects in `DiscordHandles` on `.native`. The helpers
here (`history_body`, `requester_can_read`, `note_messages`) operate on live
discord.py objects, so they live on this side of the boundary.

`current_discord()` returns a view with the attribute names the Discord tools
have always used (`bot`, `channel`, `guild`, `requester_id` as an int, ...)
so they migrate by changing an import, not their bodies.
"""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any, Iterable, Iterator, Optional

import discord

from bananabot.platform.discord import PLATFORM
from bananabot.platform.model import User, make_id
from bananabot.platform.request import (
    RequestContext,
    bind_request,
    current_request,
    is_bound,
    update_anchor,
)


@dataclass
class DiscordHandles:
    bot: Optional[discord.Client]
    channel: Optional[discord.abc.Messageable]
    requester_native_id: int = 0
    anchor_native_id: int = 0

    @property
    def guild(self) -> Optional[discord.Guild]:
        return getattr(self.channel, "guild", None)


_EMPTY_HANDLES = DiscordHandles(None, None, 0, 0)


def handles() -> DiscordHandles:
    """The live Discord objects for the current request (empty when unbound
    or when the request is bound to another platform)."""
    native = current_request().native
    return native if isinstance(native, DiscordHandles) else _EMPTY_HANDLES


@contextmanager
def bind_discord(
    bot: Optional[discord.Client],
    channel: Optional[discord.abc.Messageable],
    requester_id: int = 0,
    requester_name: str = "",
    anchor_message_id: int = 0,
) -> Iterator[RequestContext]:
    from bananabot.platform.discord.adapter import discord_adapter_for
    from bananabot.platform.discord.convert import to_conversation

    ctx = RequestContext(
        adapter=discord_adapter_for(bot) if bot is not None else None,
        conversation=to_conversation(channel) if channel is not None else None,
        requester=(
            User(make_id(PLATFORM, requester_id), requester_name) if requester_id else None
        ),
        anchor_message_id=make_id(PLATFORM, anchor_message_id) if anchor_message_id else None,
        native=DiscordHandles(bot, channel, requester_id, anchor_message_id),
    )
    # A name without an id (never produced today) would be dropped above;
    # keep it reachable rather than silently lose it.
    if ctx.requester is None and requester_name:
        ctx.requester = User(make_id(PLATFORM, 0), requester_name)
    with bind_request(ctx):
        yield ctx


class DiscordView:
    """Read-only view of the current request under the legacy attribute names.

    `requester_id`/`anchor_message_id` are native ints; setting
    `anchor_message_id` updates the neutral anchor and the native one together.
    """

    @property
    def bot(self) -> Optional[discord.Client]:
        return handles().bot

    @property
    def channel(self) -> Optional[discord.abc.Messageable]:
        return handles().channel

    @property
    def guild(self) -> Optional[discord.Guild]:
        return handles().guild

    @property
    def requester_id(self) -> int:
        return handles().requester_native_id

    @property
    def requester_name(self) -> str:
        req = current_request().requester
        return req.name if req is not None else ""

    @property
    def anchor_message_id(self) -> int:
        return handles().anchor_native_id

    @anchor_message_id.setter
    def anchor_message_id(self, value: int) -> None:
        update_anchor_message_id(value)

    @property
    def seen(self) -> dict[Any, Any]:
        return current_request().seen


_VIEW = DiscordView()


def current_discord() -> DiscordView:
    return _VIEW


def update_anchor_message_id(new_anchor_id: int) -> None:
    """Update the anchor in both forms (e.g. after paging history backwards)."""
    if not is_bound():
        return
    h = handles()
    if h is not _EMPTY_HANDLES:
        h.anchor_native_id = new_anchor_id
    update_anchor(make_id(PLATFORM, new_anchor_id) if new_anchor_id else "")


def note_messages(messages: Iterable[Any]) -> None:
    """Remember the messages a lookup showed, for find_attachment (see `seen`)."""
    if not is_bound():
        return
    seen = current_request().seen
    for message in messages:
        attachments = getattr(message, "attachments", None) or []
        if not attachments:
            continue
        seen[message.id] = message
        for att in attachments:
            if (att_id := getattr(att, "id", None)) is not None:
                seen[att_id] = message


def history_body(message) -> str:
    """Use the same artifact and markup rules as the ambient conversation."""
    from bananabot.context import _join_extras, clean_bot_message, neutralise_tags

    h = handles()
    author = getattr(message, "author", None)
    bot_id = getattr(getattr(h.bot, "user", None), "id", None)
    text = getattr(message, "clean_content", None) or getattr(message, "content", "")
    own = bot_id is not None and getattr(author, "id", None) == bot_id
    if own or getattr(author, "bot", False) is True:
        text = clean_bot_message(text)
    return neutralise_tags(_join_extras(text, message, own=own))


async def requester_can_read(channel, *, history: bool = False) -> bool:
    """Fail closed when a guild requester's channel access cannot be verified."""
    h = handles()
    guild = getattr(channel, "guild", None) or h.guild
    if guild is None:
        return channel is h.channel
    if not h.requester_native_id or guild is not h.guild:
        return False
    member = guild.get_member(h.requester_native_id)
    if member is None:
        try:
            member = await guild.fetch_member(h.requester_native_id)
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
