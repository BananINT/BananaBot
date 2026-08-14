"""
tools/reminder_tools.py — the model's one way to schedule its own future.

Every other tool answers the request it was called from. This one answers a
request that hasn't happened yet: it writes a row to the reminder queue
(bananabot.reminders) and returns, and when the due time arrives the poll loop
in cogs/reminders.py prompts the model afresh in the same channel with the
person who asked pinged on the reply. Nothing is remembered *in* the
conversation — the queue is the memory, and a restart in between changes
nothing.

Two decisions worth defending:

**A cycle is a second delay, not a calendar rule.** "Every day at nine" is a
first firing and 1440 minutes between the rest, which covers every schedule
anyone asks a Discord bot for without a cron expression the model would have
to be taught, and without this module having any opinion about what a month
is. What it can't say is "every last Friday", and that is a fair trade.

**A delay in minutes, not a date.** "Tomorrow at nine" needs to know what
today is either way, so an absolute-time parameter wouldn't spare the model a
`get_current_time` call — it would only add a string format to get wrong, and
a timezone to be wrong about silently. A number of minutes is the one form
that cannot be misparsed, and the arithmetic is the model's, out loud, where
it can be checked.

**Only one tool here.** Listing and cancelling live on `/reminders`, not on
the toolset, because a tool description is prompt on every request that offers
tools — the knowledge pair alone once cost 706 tokens — and a person who wants
to see their own pending reminders is better served by an ephemeral list than
by asking the bot to read one out.

Who asked and where is not the model's to pass: a tool call is a bare function
call with model-supplied arguments, and "remind <someone else> in <their
channel>" would otherwise be one hallucinated argument away. `origin()` binds
the real request's channel and requester for the duration of one generation
(generation.run_managed_request), exactly as knowledge_tools.attribution does
for the source on a stored entry.
"""
from __future__ import annotations

import time
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Iterator, NamedTuple

from bananabot import reminders
from bananabot.log import get_logger

log = get_logger(__name__)


class Origin(NamedTuple):
    channel_id: int
    user_id: int
    user_name: str


_NO_ORIGIN = Origin(0, 0, "")

# The channel and person this generation is for. A ContextVar rather than a
# module global: generations for different channels run concurrently on the
# one engine, and a reminder set in one must not be delivered to another.
_ORIGIN: ContextVar[Origin] = ContextVar("bananabot_reminder_origin", default=_NO_ORIGIN)


@contextmanager
def origin(channel_id: int, user_id: int, user_name: str) -> Iterator[None]:
    """Bind where a generation is happening and who it is for."""
    token = _ORIGIN.set(Origin(channel_id, user_id, user_name or ""))
    try:
        yield
    finally:
        _ORIGIN.reset(token)


def _describe_delay(seconds: float) -> str:
    """A delay as a person would say it, for the confirmation the model relays."""
    minutes = seconds / 60
    if minutes < 60:
        return f"{round(minutes)} min"
    hours = minutes / 60
    if hours < 48:
        return f"{hours:.1f}".rstrip("0").rstrip(".") + "h"
    return f"{hours / 24:.1f}".rstrip("0").rstrip(".") + " days"


def set_reminder(note: str, in_minutes: float, repeat_every_minutes: float = 0) -> str:
    """
    Remind someone about something later, once or on a cycle. You are prompted
    again in this channel each time it comes due and the person who asked is
    pinged for you, so agree to it and move on — never offer to remember
    something yourself.

    Args:
        note: What to remind them about, in their own words.
        in_minutes: How long from now the first one is, in minutes. For a clock
            time or a day, call get_current_time first and work out the
            difference.
        repeat_every_minutes: Minutes between repeats, 0 for a one-off. Daily
            is 1440, weekly 10080 — and "every day at 9" is the minutes until
            the next 9 o'clock, repeating every 1440.
    """
    channel_id, user_id, user_name = _ORIGIN.get()
    if not channel_id or not user_id:
        # Every path that generates binds an origin; one that didn't would
        # otherwise write a reminder addressed to user 0 in channel 0, which
        # fails at delivery time, hours later, where nobody is looking.
        log.warning("set_reminder was called outside a bound request; refusing it.")
        return (
            "Error: reminders can't be set from here. Say so, and don't "
            "promise one."
        )

    note = (note or "").strip()
    if not note:
        return "Error: no note given. Say what the reminder is about."

    try:
        delay = float(in_minutes) * 60
    except (TypeError, ValueError):
        return f"Error: '{in_minutes}' isn't a number of minutes."

    if delay < reminders.MIN_DELAY_SECONDS:
        return (
            f"Error: {in_minutes} minutes is too soon to be worth a reminder — "
            "just say it now."
        )
    if delay > reminders.MAX_DELAY_SECONDS:
        return "Error: that's more than a year away. Ask for a nearer date."

    try:
        cycle = float(repeat_every_minutes or 0) * 60
    except (TypeError, ValueError):
        return f"Error: '{repeat_every_minutes}' isn't a number of minutes."

    if cycle and cycle < reminders.MIN_REPEAT_SECONDS:
        # Stated as the floor rather than as a refusal, so the model can come
        # back with a rate that works instead of dropping the request.
        return (
            f"Error: nothing may repeat more often than every "
            f"{reminders.MIN_REPEAT_SECONDS // 60} minutes. Offer a slower one."
        )
    if cycle > reminders.MAX_DELAY_SECONDS:
        return "Error: that's a repeat of more than a year. Ask for a shorter cycle."

    try:
        reminder = reminders.schedule(
            channel_id=channel_id,
            user_id=user_id,
            user_name=user_name,
            note=note,
            due_at=time.time() + delay,
            repeat_minutes=(cycle / 60) if cycle else None,
        )
    except Exception as exc:
        log.warning(f"Could not store a reminder: {exc}")
        return f"Error setting the reminder: {exc}"

    every = f", repeating every {_describe_delay(cycle)}" if cycle else ""
    log.info(
        f"Reminder #{reminder.id} for {user_name or user_id} in "
        f"{_describe_delay(delay)}{every}: {note[:60]}"
    )
    # The timing is repeated back in the bot's own words so a unit the model
    # got wrong ("5" meaning hours) is visible in the reply, while the person
    # who asked is still reading — not when nothing arrives tonight. It matters
    # more for a repeat, which gets that wrong on a schedule.
    return (
        f"Reminder #{reminder.id} set for {_describe_delay(delay)} from now"
        f"{every}. Confirm it in one line, saying when it will arrive"
        f"{' and how often' if cycle else ''}."
    )
