"""
tools/poll_tools.py — native poll creation.

Allows the AI assistant to create an interactive native poll in the current
conversation, through the platform adapter's `Polls` capability.
"""
from __future__ import annotations

from bananabot.interfaces.capabilities import Polls
from bananabot.platform.capabilities import requires
from bananabot.log import get_logger
from bananabot.interfaces.request import current_request

log = get_logger(__name__)

# Most platforms take any whole number of hours up to 32 days; the
# 1/4/8/24/72/168 presets are only what Discord's poll composer offers.
_MAX_DURATION_HOURS = 32 * 24


def _snap_duration(hours: int) -> int:
    """Requested hours as a whole number platforms accept (1 to 768)."""
    try:
        h = round(float(hours))
    except (TypeError, ValueError):
        return 24
    return max(1, min(_MAX_DURATION_HOURS, h))


@requires("Polls")
async def create_poll(
    question: str,
    answers: list[str],
    duration_hours: int = 24,
    allow_multiselect: bool = False,
) -> str:
    """Create a native poll in the current conversation.

    Args:
        question: The poll question or topic (1-300 characters).
        answers: List of 2 to 10 answer choices (max 55 characters each). Options may include leading emojis (e.g. '🍕 Pizza').
        duration_hours: How long the poll stays open, in whole hours, 1 to 768 (32 days). Defaults to 24.
        allow_multiselect: Whether users can vote for multiple options (default False).
    """
    ctx = current_request()
    adapter = ctx.adapter
    if adapter is None or ctx.conversation is None:
        return "Error: No active conversation to create a poll in."
    if not isinstance(adapter, Polls):
        return "Error: This platform does not support polls."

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

    try:
        ref = await adapter.create_poll(
            ctx.conversation,
            clean_question,
            clean_answers,
            duration_hours=effective_hours,
            multiple=allow_multiselect,
        )
    except PermissionError:
        return "Error: BananaBot does not have permission to send polls in this conversation."
    except Exception as exc:
        log.warning(f"Failed creating poll: {exc}")
        return f"Error creating poll: {exc}"
    log.info(f"📊 Created native poll '{clean_question}' in {ctx.conversation.id} ({ref})")
    return (
        f"Poll created successfully: '{clean_question}' with {len(clean_answers)} options "
        f"(duration: {effective_hours}h, multiselect: {allow_multiselect})."
    )
