"""
tools/reminder_tools.py — the model's one way to schedule its own future.

Every other tool answers the request it was called from. This one answers a
request that hasn't happened yet: it writes a row to the reminder queue
(bananabot.reminders.reminders) and returns, and when the due time arrives the poll loop
in platform/discord/cogs/reminders.py prompts the model afresh in the same channel with the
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

import math
import time
from datetime import datetime, timezone
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Iterator, NamedTuple

from bananabot.reminders import reminders
from bananabot.log import get_logger
from bananabot.interfaces.messages import ensure_id

log = get_logger(__name__)


class Origin(NamedTuple):
    channel_id: str  # namespaced ("discord:123"); "" when unbound
    user_id: str
    user_name: str
    conversation_kind: str | None = None


_NO_ORIGIN = Origin("", "", "")

# The channel and person this generation is for. A ContextVar rather than a
# module global: generations for different channels run concurrently on the
# one engine, and a reminder set in one must not be delivered to another.
_ORIGIN: ContextVar[Origin] = ContextVar("bananabot_reminder_origin", default=_NO_ORIGIN)


@contextmanager
def origin(
    channel_id: int | str,
    user_id: int | str,
    user_name: str,
    conversation_kind: str | None = None,
) -> Iterator[None]:
    """Bind where a generation is happening and who it is for. Ids may be
    native Discord ints or namespaced strings; they are stored namespaced, and
    a falsy one (0, "") stays unbound."""
    token = _ORIGIN.set(
        Origin(
            ensure_id(channel_id) if channel_id else "",
            ensure_id(user_id) if user_id else "",
            user_name or "",
            conversation_kind or None,
        )
    )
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


def _when(due_at: float) -> str:
    """A due time the requester's platform can show: Discord renders its own
    timestamp markup (the "discord" markdown dialect) in the reader's timezone; anywhere else, UTC text."""
    from bananabot.interfaces.request import current_request

    adapter = current_request().adapter
    if adapter is not None and adapter.limits.markdown == "discord":
        return f"<t:{int(due_at)}:f>"
    return datetime.fromtimestamp(due_at, timezone.utc).strftime("%Y-%m-%d %H:%M UTC")


def set_reminder(note: str, in_minutes: float, repeat_every_minutes: float = 0) -> str:
    """
    Schedule a reminder for a future time in this channel, once or on a repeating cycle.

    The requester is pinged here when it fires. Confirm the time and note to them.

    Args:
        note: What to remind the user about, preserving their specific details.
        in_minutes: Delay in minutes from right now until the reminder fires. Call get_current_time to calculate the difference for a specific clock time or date.
        repeat_every_minutes: Interval in minutes between recurring repeats, or 0 for a one-off reminder (e.g. 1440 for daily, 10080 for weekly).
    """
    channel_id, user_id, user_name, conversation_kind = _ORIGIN.get()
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

    if not math.isfinite(delay):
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

    if not math.isfinite(cycle):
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
            conversation_kind=conversation_kind,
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
    return f"[Reminder #{reminder.id} scheduled for {_describe_delay(delay)} from now{every}]"


def list_reminders() -> str:
    """
    List the requester's pending reminders, soonest first, with their ids.

    Use for "what reminders do I have?", and before cancel_reminder to find the right id.
    """
    _, user_id, _, _ = _ORIGIN.get()
    if not user_id:
        return "Error: reminders can't be listed from here."
    try:
        waiting = reminders.pending(user_id=user_id)
    except Exception as exc:
        log.warning(f"Could not list reminders: {exc}")
        return f"Error listing reminders: {exc}"
    if not waiting:
        return "The requester has no pending reminders."
    now = time.time()
    lines = []
    for r in waiting[:25]:
        line = f"#{r.id} in {_describe_delay(max(0.0, r.due_at - now))} ({_when(r.due_at)}): {r.note[:150]}"
        if r.repeats:
            line += f" — repeats every {_describe_delay(r.repeat_minutes * 60)}"
        lines.append(line)
    more = f"\n(and {len(waiting) - 25} more)" if len(waiting) > 25 else ""
    return "Pending reminders:\n" + "\n".join(lines) + more


def cancel_reminder(reminder_id: int) -> str:
    """
    Cancel one of the requester's pending reminders (one-off or repeating).

    Args:
        reminder_id: The reminder's number, from list_reminders or the confirmation when it was set.
    """
    _, user_id, _, _ = _ORIGIN.get()
    if not user_id:
        return "Error: reminders can't be cancelled from here."
    try:
        rid = int(str(reminder_id).lstrip("#"))
    except (TypeError, ValueError):
        return f"Error: '{reminder_id}' isn't a reminder number."
    # Scoped to the requester, like /reminders cancel: someone else's id and
    # a missing one get the same answer.
    if reminders.cancel(rid, user_id=user_id):
        log.info(f"Reminder #{rid} cancelled by its owner via the model.")
        return f"[Reminder #{rid} cancelled]"
    return f"The requester has no pending reminder #{rid}."
