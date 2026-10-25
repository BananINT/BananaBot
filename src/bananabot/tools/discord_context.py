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
from typing import Iterator, NamedTuple, Optional

import discord


class DiscordContext(NamedTuple):
    bot: Optional[discord.Client]
    channel: Optional[discord.abc.Messageable]
    requester_id: int = 0
    requester_name: str = ""
    anchor_message_id: int = 0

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


def update_anchor_message_id(new_anchor_id: int) -> None:
    """Update anchor_message_id in current context (e.g. after paging history backwards)."""
    curr = _CONTEXT.get()
    _CONTEXT.set(
        DiscordContext(
            curr.bot,
            curr.channel,
            curr.requester_id,
            curr.requester_name,
            new_anchor_id,
        )
    )
