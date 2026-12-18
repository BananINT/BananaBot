"""
extras.py — the text of a Discord message that `content` leaves out.

Lives here, not in context.py, because the neutral conversion
(`convert.to_message`) has to compute it at conversion time: polls carry live
vote counts and embeds carry another bot's whole message, and neither survives
past the `discord.Message` they were read from.
"""
from __future__ import annotations

import discord

from bananabot.log import get_logger

log = get_logger(__name__)


def message_extras(message, *, own: bool) -> str:
    """The text of a message's poll and rich embeds, which `content` leaves out.

    Our own embeds are skipped: they carry the model/token footers that must
    not re-enter as context (clean_bot_message), and the reply text they hold
    was already in the conversation. Link previews (non-rich embeds) are
    skipped as noise — the URL is in the text.
    """
    parts: list[str] = []
    poll = getattr(message, "poll", None)
    if isinstance(poll, discord.Poll):
        try:
            closed = poll.is_finalised()
            answers = []
            for answer in poll.answers:
                votes = answer.vote_count
                answers.append(f"{answer.text} ({votes} vote{'s' if votes != 1 else ''})")
            head = f"[poll{' — closed' if closed else ''}{' — multiple choice' if poll.multiple else ''}] {poll.question}"
            if not closed and poll.expires_at is not None:
                head += f" (ends {poll.expires_at.strftime('%Y-%m-%d %H:%M UTC')})"
            parts.append(head + "\n" + "\n".join(f"- {a}" for a in answers))
        except Exception as exc:
            log.debug(f"Could not render a poll: {exc}")
    if not own:
        for embed in getattr(message, "embeds", None) or []:
            if not isinstance(embed, discord.Embed) or embed.type != "rich":
                continue
            lines = [
                str(value)
                for value in (getattr(embed.author, "name", None), embed.title, embed.description)
                if value
            ]
            lines += [f"{f.name}: {f.value}" for f in embed.fields if f.name or f.value]
            if lines:
                parts.append("[embed] " + "\n".join(lines))
    return "\n".join(parts)
