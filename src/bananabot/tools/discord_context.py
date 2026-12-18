"""
tools/discord_context.py — COMPATIBILITY SHIM; new code should not import it.

The per-request context moved to the platform layer: the neutral part lives
in `bananabot.platform.request` (who asked, which conversation, which
adapter) and the live Discord objects in `bananabot.platform.discord.request`
(`bind_discord`, `current_discord`, `history_body`, `requester_can_read`,
`note_messages`). This module keeps the old names working — same signatures,
same attribute names (`bot`, `channel`, `guild`, `requester_id` as an int,
`anchor_message_id` as an int, `seen`) — so existing callers and tests need no
change.
"""
from __future__ import annotations

from bananabot.platform.discord.request import (
    DiscordView as DiscordContext,
    bind_discord as bind,
    current_discord as current,
    history_body,
    note_messages,
    requester_can_read,
    update_anchor_message_id,
)

__all__ = [
    "DiscordContext",
    "bind",
    "current",
    "history_body",
    "note_messages",
    "requester_can_read",
    "update_anchor_message_id",
]
