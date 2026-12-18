"""
bot_chat_state.py — whether other bots can talk to BananaBot.

On, another bot that @mentions BananaBot (or DMs it) gets an answer, exactly
as a person would. Other bots' messages are always visible as channel
history either way; this only decides whether they can *trigger* a reply.
"""
from __future__ import annotations

from bananabot.persisted_state import create_persisted_flag

is_bot_replies_enabled, set_bot_replies_enabled = create_persisted_flag(
    "bot_replies_enabled", default=True, label="Replies to other bots"
)
