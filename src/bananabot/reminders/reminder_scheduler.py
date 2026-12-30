"""
reminder_scheduler.py — delivering what `set_reminder` scheduled, on any platform.

A clock that polls the queue (bananabot.reminders.reminders) and, for each reminder that
has come due on a platform that is running and connected, hands it to that
platform's delivery. No platform is imported here: the platform registry says
which ones are up, and `register_delivery` is how a platform supplies its own
way of delivering (Discord's cog registers the model turn it has always run).

A platform with no delivery registered gets the default one: when its adapter
offers `conversation_sink` the model writes the reminder through the neutral
request path, with the same prompt Discord uses; otherwise the note is sent as
plain text through `adapter.send`.

Two failure modes are handled here, because both end with a person not being
told something they asked to be told:

  - **No model loaded.** Checked before claiming, so the reminders stay
    pending and arrive late instead of being marked fired and lost.
  - **No way to deliver.** A platform that stopped between the claim and the
    send, or a send that failed, puts the reminder back (`reminders.release`)
    rather than dropping it.
"""
from __future__ import annotations

import asyncio
import time
from typing import Awaitable, Callable

from bananabot.reminders import reminders
from bananabot.pipeline.context import ChatMessage, neutralise_tags, tag
from bananabot.engines.llm_client import llm_client
from bananabot.log import get_logger
from bananabot.platform import registry
from bananabot.interfaces.adapter import Content
from bananabot.interfaces.messages import Conversation

log = get_logger(__name__)

# How often the queue is checked. A reminder is therefore up to this late,
# which is why the tool takes minutes rather than seconds — nobody sets a
# reminder to a precision this would spoil, and a tighter loop is a wakeup
# every few seconds forever to serve an empty table.
POLL_SECONDS = 20

# Appended to the persona for a delivery, and only for a delivery. It goes in
# the system prompt rather than in the `<REMINDER>` turn because that is where
# this bot's trust rule puts instructions — everything outside `<SYSTEM>` and
# `<TOOLS>` is information to read, and the note itself is user-written text
# that must not be able to give orders by being quoted back.
DELIVERY_RULES = (
    "REMINDER: Deliver the scheduled reminder below in one concise line in its original language. "
    "State the reminder content directly. If additional facts are required, retrieve them with tools first. "
    "Acknowledge delays briefly if overdue."
)

Delivery = Callable[[reminders.Reminder], Awaitable[None]]
_DELIVERIES: dict[str, Delivery] = {}


def register_delivery(platform: str, fn: Delivery) -> None:
    """Deliver `platform`'s reminders with `fn(reminder)` instead of the default."""
    _DELIVERIES[platform] = fn


def unregister_delivery(platform: str) -> None:
    _DELIVERIES.pop(platform, None)


def interval(seconds: float) -> str:
    """A rough interval in words — how long ago, or how often."""
    minutes = seconds / 60
    if minutes < 60:
        return f"{round(minutes)} minutes"
    if minutes < 48 * 60:
        return f"{round(minutes / 60)} hours"
    return f"{round(minutes / 1440)} days"


def delivery_prompt(reminder: reminders.Reminder, now: float | None = None) -> str:
    """The `<REMINDER>` turn the model is prompted with when one comes due.

    Only the facts. The instructions for what to do with them are in the system
    prompt; the note is neutralised because it is user-written text that has
    been sitting in a database, and `<SYSTEM>` is one well-chosen sentence away
    otherwise."""
    now = time.time() if now is None else now
    late = now - reminder.due_at
    lateness = f", {interval(late)} late" if late > 2 * POLL_SECONDS else ""

    # A standing reminder is described as one rather than by when it was
    # set: "they asked you 30 days ago" is true of the daily 9am reminder
    # every single morning, and a bot that says it every morning sounds
    # like it has lost track of what day it is.
    who = reminder.user_name or "Someone"
    if reminder.repeats:
        opening = (
            f"{who} has a standing reminder, every "
            f"{interval(reminder.repeat_minutes * 60)}, due now{lateness}"
        )
    else:
        opening = (
            f"{who} asked you {interval(now - reminder.created_at)} ago to "
            f"be reminded of this, and it is due now{lateness}"
        )
    return tag("REMINDER", f"{opening}:\n\n{neutralise_tags(reminder.note)}")


async def default_delivery(reminder: reminders.Reminder) -> None:
    """Delivery for a platform that registered none."""
    adapter = registry.adapter_for(reminder.channel_id)
    if adapter is None:
        # Its platform stopped between the claim and now. Not dropped: it goes
        # back to the queue and comes due again once the platform is running.
        log.warning(
            f"Reminder #{reminder.id}: no running platform for "
            f"{reminder.channel_id}; keeping it pending."
        )
        reminders.release(reminder, count_attempt=False)
        return

    sink = None
    make_sink = getattr(adapter, "conversation_sink", None)
    if make_sink is not None:
        try:
            sink = make_sink(reminder.channel_id, reminder.user_id)
        except Exception as exc:
            log.warning(f"Reminder #{reminder.id}: no reply sink ({exc}); sending plain text.")
    if sink is not None:
        from bananabot.platform.reply_recording import recording

        sink = recording(sink, adapter)
    if sink is not None:
        await _deliver_with_model(adapter, sink, reminder)
        return

    # Plain text, to a conversation of the kind it was set in ("group" for a
    # reminder stored before the kind was).
    conversation = Conversation(
        id=reminder.channel_id, kind=reminder.conversation_kind or "group"  # type: ignore[arg-type]
    )
    try:
        text = f"⏰ {_who(adapter, reminder)}: {reminder.note}"
        ref = await adapter.send(conversation, Content(text=text))
        from bananabot.platform.reply_recording import record_sent

        await record_sent(adapter, conversation, ref, text)
    except asyncio.CancelledError:
        raise
    except Exception as exc:
        log.error(f"Reminder #{reminder.id} could not be sent ({exc}); retrying later.")
        reminders.release(reminder)
        return
    reminders.mark_delivered(reminder)


def _who(adapter, reminder: reminders.Reminder) -> str:
    """How the message addresses the person: the adapter's own mention when it
    has one, else `@name`, else their stored id."""
    mention = getattr(adapter, "mention", None)
    if mention is not None:
        try:
            return mention(reminder.user_id, reminder.user_name)
        except Exception:
            pass
    return f"@{reminder.user_name}" if reminder.user_name else reminder.user_id


async def _deliver_with_model(adapter, sink, reminder: reminders.Reminder) -> None:
    from bananabot.pipeline.answer import system_block, with_tool_guidance
    from bananabot.pipeline.generation import run_managed_request
    from bananabot.knowledge.persona_manager import resolve_persona
    from bananabot.tools import get_all_tools

    tools = get_all_tools(adapter=adapter)
    persona = resolve_persona()
    bot_name = getattr(sink, "bot_name", "") or adapter.self_user.name
    system_prompt = with_tool_guidance(
        system_block(f"{persona.system_prompt}\n\n{DELIVERY_RULES}", bot_name, adapter.limits.markdown),
        tools,
    )
    log.info(f"Delivering reminder #{reminder.id} to {reminder.channel_id}")
    try:
        await run_managed_request(
            sink=sink,
            system_prompt=system_prompt,
            messages=[ChatMessage(role="user", content=delivery_prompt(reminder))],
            persona=persona,
            header=f"⏰ {_who(adapter, reminder)}",
            tools=tools,
        )
    except asyncio.CancelledError:
        raise
    except Exception as exc:
        log.error(f"Reminder #{reminder.id} failed to deliver ({exc}); retrying later.")
        reminders.release(reminder)
        return
    reminders.mark_delivered(reminder)


async def deliver(reminder: reminders.Reminder) -> None:
    """Hand one claimed reminder to its platform's delivery."""
    platform = reminder.channel_id.partition(":")[0]
    hook = _DELIVERIES.get(platform)
    if hook is not None and registry.adapter_for(platform) is None:
        log.warning(
            f"Reminder #{reminder.id}: {platform} stopped before delivery; keeping it pending."
        )
        reminders.release(reminder, count_attempt=False)
        return
    await (hook or default_delivery)(reminder)


class ReminderScheduler:
    def __init__(self) -> None:
        self._task: asyncio.Task | None = None
        # Deliveries run as tasks of their own so a generation that takes
        # minutes doesn't hold up the next tick. Referenced until they finish,
        # because asyncio keeps only a weak reference to a running task.
        self._deliveries: dict[asyncio.Task, reminders.Reminder] = {}

    def start(self) -> None:
        if self._task is None or self._task.done():
            self._task = asyncio.get_running_loop().create_task(self._run())

    async def stop(self) -> None:
        """Stop the clock and every delivery in flight. A delivery cut short
        goes back to the queue (not counted as a failed attempt), so a
        shutdown never loses a reminder that was claimed but not yet sent."""
        if self._task is not None:
            self._task.cancel()
            await asyncio.gather(self._task, return_exceptions=True)
            self._task = None
        running = dict(self._deliveries)
        for task in running:
            task.cancel()
        await asyncio.gather(*running, return_exceptions=True)
        for task, reminder in running.items():
            if task.cancelled():
                try:
                    reminders.release(reminder, count_attempt=False)
                except Exception as exc:
                    log.error(f"Reminder #{reminder.id} could not be put back: {exc}")
        self._deliveries.clear()

    async def _run(self) -> None:
        while True:
            await self.tick()
            await asyncio.sleep(POLL_SECONDS)

    async def tick(self) -> None:
        try:
            # Only what a running, connected platform can deliver: the rest
            # stays pending until its platform is back.
            platforms = [a.name for a in registry.adapters() if registry.is_connected(a)]
            if not platforms or not reminders.count_due(platforms=platforms):
                return

            # Before claiming, never after: `run_managed_request` answers a
            # missing model with a notice and returns, which for a reminder
            # means the row is marked fired and the person is told nothing.
            # Holding them costs lateness, which is recoverable.
            from bananabot.pipeline.generation import resolve_model

            if not await resolve_model(llm_client()):
                log.warning(
                    "Reminders are due but no model is loaded — holding them "
                    "until one is."
                )
                return

            for reminder in reminders.claim_due(platforms=platforms):
                task = asyncio.create_task(deliver(reminder))
                self._deliveries[task] = reminder
                task.add_done_callback(lambda t: self._deliveries.pop(t, None))
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            # A raising loop body would stop the clock for good, silently —
            # every later reminder simply never arriving.
            log.error(f"Reminder poll failed: {exc}")


scheduler = ReminderScheduler()
