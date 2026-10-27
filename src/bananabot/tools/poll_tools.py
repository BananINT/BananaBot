"""
tools/poll_tools.py — native Discord Poll creation.

Allows the AI assistant to create interactive native Discord polls (discord.Poll)
with questions, answer choices, durations, and multi-select options.
"""
from __future__ import annotations

import datetime
import re
from typing import Literal, Optional

import discord

from bananabot.log import get_logger
from bananabot.tools.discord_context import current

log = get_logger(__name__)

# Valid durations allowed by Discord API (in hours)
_VALID_DURATIONS = [1, 4, 8, 24, 72, 168]

# Regex to detect a leading unicode or discord custom emoji (e.g. "🍕 Pizza" or "<:banana:123> Banana")
_EMOJI_PREFIX_RE = re.compile(
    r"^([\U00010000-\U0010ffff\u2600-\u27bf\u2300-\u23ff\u2b50\u2b55\u200d\ufe0f]+|<a?:[a-zA-Z0-9_]+:[0-9]+>)\s*(.*)$"
)


def _snap_duration(hours: int) -> int:
    """Snap requested duration hours to the nearest valid Discord duration."""
    try:
        h = int(hours)
    except (TypeError, ValueError):
        return 24
    return min(_VALID_DURATIONS, key=lambda d: abs(d - h))


def _parse_answer_emoji(answer_text: str) -> tuple[str, Optional[str]]:
    """Extract leading emoji if present, returning (cleaned_text, emoji_str)."""
    text = answer_text.strip()
    match = _EMOJI_PREFIX_RE.match(text)
    if match:
        emoji_candidate, rest = match.group(1).strip(), match.group(2).strip()
        if rest:
            return rest, emoji_candidate
    return text, None


PollDuration = Literal[1, 4, 8, 24, 72, 168]


async def create_poll(
    question: str,
    answers: list[str],
    duration_hours: PollDuration = 24,
    allow_multiselect: bool = False,
) -> str:
    """Create a native Discord poll in the current channel.

    Args:
        question: The poll question or topic (1-300 characters).
        answers: List of 2 to 10 answer choices (max 55 characters each). Options may include leading emojis (e.g. '🍕 Pizza').
        duration_hours: Poll duration in hours. Allowed standard values: 1, 4, 8, 24, 72, 168 (defaults to 24).
        allow_multiselect: Whether users can vote for multiple options (default False).
    """
    ctx = current()
    if ctx.channel is None:
        return "Error: No active Discord channel to create a poll in."

    clean_question = (question or "").strip()
    if not clean_question:
        return "Error: Poll question cannot be empty."
    if len(clean_question) > 300:
        clean_question = clean_question[:297] + "..."

    if not isinstance(answers, (list, tuple)):
        return "Error: Answers must be a list of 2 to 10 choices."

    clean_answers = [str(a).strip() for a in answers if str(a).strip()]
    if len(clean_answers) < 2:
        return "Error: A poll requires at least 2 distinct answer choices."
    if len(clean_answers) > 10:
        clean_answers = clean_answers[:10]

    effective_hours = _snap_duration(duration_hours)
    duration = datetime.timedelta(hours=effective_hours)

    try:
        poll = discord.Poll(
            question=clean_question,
            duration=duration,
            multiple=allow_multiselect,
        )

        for ans in clean_answers:
            text, emoji = _parse_answer_emoji(ans)
            if len(text) > 55:
                text = text[:52] + "..."
            if not text:
                text = ans[:55]
                emoji = None

            try:
                if emoji:
                    poll.add_answer(text=text, emoji=emoji)
                else:
                    poll.add_answer(text=text)
            except Exception:
                # Fallback to plain text if emoji fails parsing
                poll.add_answer(text=ans[:55])

    except Exception as exc:
        log.warning(f"Failed constructing discord.Poll: {exc}")
        return f"Error creating poll structure: {exc}"

    try:
        msg = await ctx.channel.send(poll=poll)
        log.info(
            f"📊 Created native poll '{clean_question}' in channel {getattr(ctx.channel, 'id', 'unknown')} (msg {msg.id})"
        )
        return (
            f"Poll created successfully: '{clean_question}' with {len(clean_answers)} options "
            f"(duration: {effective_hours}h, multiselect: {allow_multiselect})."
        )
    except discord.Forbidden:
        return "Error: BananaBot does not have permission to send polls in this channel."
    except Exception as exc:
        log.warning(f"Failed sending poll to Discord: {exc}")
        return f"Error posting poll to Discord: {exc}"
