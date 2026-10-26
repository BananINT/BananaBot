"""
generation.py — Request orchestration, independent of which inference engine is active.

Responsibilities:
  - Queue/serialize requests (global + per-channel) via RequestManager
  - Own the ActiveOp registry so streams/tasks can be cancelled or inspected
  - Drive the Discord-facing lifecycle of a request (typing, live edits, footers)
  - Dispatch actual generation/model-listing to `bananabot.engines.engine`

No engine-specific code (LM Studio SDK calls, OpenAI SDK calls) lives here —
see engines.py for the abstraction, and openai_engine.py / lmstudio_engine.py
for the backends. The live rendering of a streaming reply (pagination,
code-block squeezing) lives in live_view.py, and everything about what the
model is *shown* — assembly, markup, budget — lives in context.py.
"""
from __future__ import annotations

import asyncio
import random
import time
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any, Awaitable, Callable, Optional

import discord

from bananabot.config import config
from bananabot.context import ChatMessage, environment_tag, fit_messages_to_context
from bananabot.log import get_logger

log = get_logger(__name__)

CANCELLED_MARKER = "🗑️ *Cancelled.*"

# The first thing a live reply says, before there is anything to show. It is
# on screen for about a second — but a Discord notification quotes a message
# as it was created and never re-reads it, so for anyone who sees this reply
# as a notification rather than in the channel, this line *is* the message.
# See LiveView._render.
#
# No markdown in it: a notification quotes the message source, and clients
# disagree about which markers they strip on the way to the lock screen. A
# stray asterisk is a poor first impression from a line whose entire job is
# to read well there.
OPENING_NOTICE = "🍌 {bot} is working on your request…"


# ── Concurrency & Queuing ─────────────────────────────────────────────────────

class RequestManager:
    def __init__(self) -> None:
        # Note: We use the value from config. In a more advanced version,
        # we could try to probe LM Studio's actual maxConcurrentPredictions.
        self._semaphore = asyncio.Semaphore(config.max_parallel_requests)
        self._channel_locks: dict[int, asyncio.Lock] = defaultdict(asyncio.Lock)
        self._waiting_count = 0

    def get_lock(self, channel_id: int) -> asyncio.Lock:
        return self._channel_locks[channel_id]

    @property
    def waiting_count(self) -> int:
        return self._waiting_count

    def get_context(self, channel_id: int):
        return RequestContext(self, channel_id)


class RequestContext:
    def __init__(self, manager: RequestManager, channel_id: int):
        self.manager = manager
        self.channel_id = channel_id
        self._channel_lock = manager.get_lock(channel_id)

    async def __aenter__(self):
        # We must acquire the channel lock first to ensure
        # requests in the same channel are processed sequentially.
        await self._channel_lock.acquire()

        # Then we acquire the global semaphore
        if self.manager._semaphore.locked():
            self.manager._waiting_count += 1
            log.debug(f"Request queued. Global queue depth: {self.manager._waiting_count}")

        await self.manager._semaphore.acquire()

        if self.manager._waiting_count > 0:
            self.manager._waiting_count -= 1

        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb):
        # Release in reverse order
        self.manager._semaphore.release()
        self._channel_lock.release()


# Global singleton
request_manager = RequestManager()


@dataclass
class ChannelTarget:
    """A request nobody sent: the bot addressing a channel on its own account.

    `run_managed_request` reads who asked and where to answer off the
    Interaction or Message that triggered it. A reminder has neither — it is
    fired by a clock, hours after the request that scheduled it, and that
    request may have been a slash command (no message to reply to) or a
    message since deleted. Carrying the same three facts by hand keeps every
    other part of the pipeline — the queue, the channel lock, /ftg, the live
    view, the context budget — exactly as it is for a request with a person
    behind it.

    The reply is a plain message rather than a reply-to-something, which is
    also the honest rendering: there is nothing in the channel it answers.
    """

    channel: discord.abc.Messageable
    requester_id: int
    requester_name: str

    @property
    def guild(self) -> discord.Guild | None:
        return getattr(self.channel, "guild", None)


async def _keep_typing(channel: discord.abc.Messageable) -> None:
    """Send typing indicator repeatedly until cancelled."""
    try:
        while True:
            await channel.typing()
            await asyncio.sleep(8)
    except asyncio.CancelledError:
        pass
    except Exception:
        pass


async def run_managed_request(
    *,
    bot: discord.Client,
    target: discord.Interaction | discord.Message | ChannelTarget,
    system_prompt: str,
    messages: list[ChatMessage],
    response_format: dict | None = None,
    extra_info: str = "",
    header: str = "",
    tools: list[Callable] | None = None,
    show_tools: bool | None = None,
    # None leaves the model's own reasoning behaviour alone; False asks the
    # backend to skip the reasoning pass, which is a real latency/token saving
    # where the model supports it. Distinct from show_thinking below, which
    # only decides whether the trace is *displayed* once produced.
    enable_thinking: bool | None = None,
    show_thinking: bool | None = None,
    show_artifacts: bool | None = None,
    # Who actually asked, for the cases where that isn't whoever `target`
    # belongs to. A reaction's target is the message being reacted to, not
    # the reactor — deriving "requester" from it the way every other trigger
    # does would attribute the request to a bystander, which is wrong for
    # rate limiting, cancellation DMs, and the lockdown admin bypass alike.
    requester_id: int | None = None,
    requester_name: str | None = None,
    continuation_from: str = "",
    persona: Any = None,
    # Hooks for customization
    on_update_callback: Optional[Callable[[str, str, str, Optional[discord.Message]], Awaitable[Optional[discord.Message]]]] = None,
    on_finalize_callback: Optional[Callable[[str, str, bool, int, float, str, Optional[discord.Message], Optional[list[dict]]], Awaitable[None]]] = None,
) -> None:
    """
    Centralized lifecycle for an LLM request.
    Handles ActiveOp registration, typing indicators, queuing, and streaming.
    """
    from bananabot.helpers import (
        get_message_footer,
        is_abort_error,
        lms_error_msg,
        send_cancellation_dms,
        send_private_error,
        split_message,
        format_tool_events,
        format_thinking_trace,
        thinking_status,
        pick_thinking_act,
        frame_index,
        seconds_to_next_frame,
    )
    from bananabot.engines import WRITING_UPDATE_INTERVAL
    from bananabot.diagrams import image_name, render_mermaid
    from bananabot.latex import render_latex
    from bananabot.tables import render_table
    from bananabot.live_view import CHUNK_LIMIT, MATH, TABLE, LiveView
    from bananabot.tools.image_tools import start_collecting, take_pending
    from bananabot.tools.music_tools import (
        start_collecting as start_collecting_tracks,
        take_pending as take_pending_tracks,
    )
    from bananabot.tools.history_tools import start_collecting as start_collecting_reloads
    from bananabot.tools.knowledge_tools import (
        DEFAULT_ATTRIBUTION,
        attribution,
        start_collecting as start_collecting_media,
        take_pending as take_pending_media,
    )
    from bananabot.tools.sandbox_tools import (
        start_collecting as start_collecting_sandbox_files,
        take_pending as take_pending_sandbox_files,
    )
    from bananabot.tools.speech_tools import (
        start_collecting as start_collecting_speech,
        take_pending as take_pending_speech,
    )
    from bananabot.tools.reminder_tools import origin as reminder_origin
    from bananabot.tools import discord_context

    is_interaction = isinstance(target, discord.Interaction)
    # Self-addressed: no message to reply to and no interaction to answer, so
    # every send is a plain one into the channel.
    is_self = isinstance(target, ChannelTarget)
    channel_id = target.channel_id if is_interaction else target.channel.id
    if requester_id is None:
        if is_interaction:
            requester_id, requester_name = target.user.id, target.user.display_name
        elif is_self:
            requester_id, requester_name = target.requester_id, target.requester_name
        else:
            requester_id, requester_name = target.author.id, target.author.display_name
    bot_name = bot.user.display_name if bot.user else DEFAULT_ATTRIBUTION
    channel = target.channel

    from bananabot.discussion_state import (
        is_show_artifacts_enabled,
        is_show_thinking_enabled,
        is_show_tools_enabled,
    )
    from bananabot.thinking_state import resolve_enable_thinking

    if show_artifacts is None:
        show_artifacts = is_show_artifacts_enabled()
    if show_tools is None:
        show_tools = is_show_tools_enabled()
    if show_thinking is None:
        show_thinking = is_show_thinking_enabled()
    enable_thinking = resolve_enable_thinking(enable_thinking)

    if persona is None:
        try:
            from bananabot.persona_manager import resolve_persona

            target_channel = getattr(target, "channel", target)
            channel_id = getattr(target, "channel_id", None) or getattr(target_channel, "id", None)
            persona = resolve_persona(channel_id=channel_id)
        except Exception as exc:
            log.debug(f"Could not auto-resolve persona for footer: {exc}")
            persona = None

    # Refused before anything else — the queue, a tool's start_collecting,
    # even resolve_model's own round trip — so a locked-down bot costs a
    # locked requester nothing but one ephemeral/DM line. The admin is the
    # one person who can still get through: they're the only one who can
    # lift the lock again, so a lockdown that also shut them out would need
    # a restart to undo.
    from bananabot.lockdown_state import is_locked
    from bananabot.permissions import is_admin

    if is_locked() and not is_admin(requester_id):
        lockdown_msg = "🔒 The bot is locked down by an admin. Try again later."
        if is_interaction:
            await target.followup.send(lockdown_msg, ephemeral=True)
        else:
            await send_private_error(
                bot, requester_id, lockdown_msg, fallback=channel if is_self else target
            )
        return

    # Fresh per request, and before any tool can run: generate_image drops
    # its bytes here and this function attaches them to the reply.
    start_collecting()
    start_collecting_tracks()
    start_collecting_reloads()
    start_collecting_media()
    start_collecting_sandbox_files()
    start_collecting_speech()

    # Checked here, before any of the streaming machinery is set up, so that
    # "nothing is loaded" is one ephemeral line rather than a failed
    # generation the channel watches happen.
    if not await resolve_model(bot.client):
        no_model_msg = (
            "⚠️ No model is loaded. Ask an admin to run `/admin load` — "
            "`/status` lists what the backend can serve."
        )
        if is_interaction:
            await target.followup.send(no_model_msg, ephemeral=True)
        else:
            await send_private_error(
                bot, requester_id, no_model_msg, fallback=channel if is_self else target
            )
        return

    # Inject environment context into the system prompt. A ChannelTarget is
    # not a thing environment_tag can read a channel off, so it is handed the
    # channel itself — the branch it already has for a bare Messageable.
    active_sys_prompt = system_prompt + environment_tag(channel if is_self else target)

    # Fit the conversation to the context window before it reaches any engine.
    messages = fit_messages_to_context(
        system_prompt=active_sys_prompt,
        messages=messages,
        tools=tools,
        context_length=config.context_length,
    )

    # 1. Setup typing management
    op: ActiveOp | None = None
    # For interactions, we rely on the native "thinking" bubble.
    # For messages (pings/reactions), we start typing immediately since there is no other feedback.
    typing_task: Optional[asyncio.Task] = None
    if not is_interaction:
        typing_task = asyncio.create_task(_keep_typing(channel))

    sent_message: discord.Message | None = None
    send_lock = asyncio.Lock()
    # Picked once and held fixed for the whole generation — see
    # thinking_status()'s docstring for why it shouldn't change mid-stream.
    thinking_act = pick_thinking_act()

    # What the live view is currently showing, and when it last changed. The
    # ticker below re-emits the same update to keep the indicator moving while
    # the generation itself has gone quiet, so "when it last changed" is the
    # only honest measure of progress — and the one the stall counter uses.
    anim_task: Optional[asyncio.Task] = None
    anim_done = False
    last_update: tuple[str, str, str] | None = None  # (partial, model, state)
    last_update_at = 0.0
    last_content_at = time.monotonic()

    def _stop_animating() -> None:
        """Freeze the waiting animation. Every way this request can end —
        finished, cancelled, failed — then writes final content, and a tick
        landing after that would put a live status line back on top of it.

        One-way: a cancelled request can still take an in-flight update from
        the engine while its own teardown is awaiting, and that update must
        not start the animation up again behind the cancellation marker."""
        nonlocal anim_task, anim_done
        anim_done = True
        if anim_task is not None:
            anim_task.cancel()
            anim_task = None

    async def _send_first(content: str, files: list[discord.File] | None = None) -> discord.Message:
        content = (content or "").strip() or ("\u200b" if files else "...")
        if is_interaction:
            kwargs: dict = {"content": content}
            if files:
                kwargs["attachments"] = files
            await target.edit_original_response(**kwargs)
            return await target.original_response()
        if is_self:
            return await channel.send(content, files=files or None, suppress_embeds=True)
        return await target.reply(content, files=files or None, suppress_embeds=True)

    async def _send_next(content: str, files: list[discord.File] | None = None) -> discord.Message:
        content = (content or "").strip() or ("\u200b" if files else "...")
        if is_interaction:
            kwargs: dict = {"content": content, "wait": True, "suppress_embeds": True}
            if files:
                kwargs["files"] = files
            return await target.followup.send(**kwargs)
        return await target.channel.send(content, files=files or None, suppress_embeds=True)

    op: ActiveOp | None = None

    # The plain-text default reply path renders through a LiveView; cogs that
    # pass their own on_update_callback (embed-based: tldr/translate/reactions)
    # do their own rendering and never build one.
    live: LiveView | None = None
    if on_update_callback is None:
        known_users: list[discord.abc.User] = []
        requester = target.user if is_interaction else getattr(target, "author", None)
        if requester:
            known_users.append(requester)
        if getattr(target, "mentions", None):
            known_users.extend(getattr(target, "mentions"))

        live = LiveView(
            send_first=_send_first,
            send_next=_send_next,
            status_line=lambda: (
                op.pause_status
                if (op and op.pause_status)
                else thinking_status(
                    thinking_act, time.monotonic() - last_content_at
                )
            ),
            squeeze_threshold=config.squeeze_code_chars,
            header=header,
            # What the first send says, and therefore what the push
            # notification says — an animation frame reads as nonsense there.
            # The bot's own name rather than a fixed one: it is whatever the
            # guild renamed it to, which is the name the person is expecting.
            opening_notice=OPENING_NOTICE.format(bot=bot_name),
            guild=getattr(channel, "guild", None) or getattr(target, "guild", None),
            extra_users=known_users,
        )

    async def _notify_cancelled() -> None:
        """Mark the cancellation at the end of what was generated, without
        costing an extra public message. Covers all three ways a live message
        gets tracked across the codebase: the default LiveView pages, a custom
        on_update_callback's own tracked message, and cogs like tldr/translate
        that track neither and only ever call edit_original_response() — those
        get an ephemeral notice, since only the requester needs to know."""
        _stop_animating()
        try:
            async with send_lock:
                if live is not None:
                    await live.mark_cancelled(CANCELLED_MARKER)
                elif sent_message is not None:
                    current = sent_message.content or ""
                    suffix = f"\n\n{CANCELLED_MARKER}" if current else CANCELLED_MARKER
                    if len(current) + len(suffix) > 2000:
                        current = current[: 2000 - len(suffix)]
                    await sent_message.edit(content=current + suffix)
                elif is_interaction:
                    await target.followup.send(CANCELLED_MARKER, ephemeral=True)
        except Exception:
            pass

    async def wrapped_on_update(partial: str, model: str, state: str) -> None:
        nonlocal sent_message, typing_task, anim_task, anim_done
        nonlocal last_update, last_update_at, last_content_at
        if anim_done:
            return
        if typing_task is None:
            typing_task = asyncio.create_task(_keep_typing(channel))

        now = time.monotonic()
        if last_update is None or (partial, state) != (last_update[0], last_update[2]):
            last_content_at = now
        last_update = (partial, model, state)
        last_update_at = now
        if anim_task is None and not anim_done:
            # Started here rather than at the top of the request: nothing is on
            # screen until the generation has produced something (the engine
            # gates its first push on that), and an animation ticking against a
            # message that doesn't exist yet would send one early.
            anim_task = asyncio.create_task(_keep_animating())

        # Nothing but the model's own output reaches a page. A tool call used
        # to be announced here as a "🔧 tool(args) — running…" line while it
        # ran; that line then came back as part of the reply the next time
        # the channel was read as history, and the model — unable to tell a
        # harness artifact from its own past words — began writing the same
        # lines as plain text and stalling until the idle timeout, having
        # "called" nothing. Tool calls are still recorded and still shown
        # after the fact (trace thread, or the inline block when show_tools
        # is set); the typing indicator covers the gap while they run.
        async with send_lock:
            if anim_done:
                return
            # Custom callbacks (embed-based cogs) receive `state` too and
            # render their own indicator. `partial` is the reasoning text
            # while state == "animation", and the reply so far otherwise.
            if on_update_callback:
                sent_message = await on_update_callback(partial, model, state, sent_message)
            elif live is not None:
                if state == "animation":
                    await live.animation()
                else:
                    await live.feed(partial)

    attached_filenames: set[str] = set()

    async def handle_tool_files(files: list[tuple[str, bytes]]) -> None:
        if live is not None:
            for filename, data in files:
                live.attach_tool_file(filename, data)
                attached_filenames.add(filename.lower())

    async def _keep_animating() -> None:
        """Keep the waiting animation moving while the generation is silent.

        Live updates are *pulled* by the engine as fragments arrive, so any
        stretch that produces no fragments — a tool round, a slow round trip
        between rounds, a stream that has gone away — leaves the indicator
        frozen mid-act, which looks exactly like a dead request. This re-emits
        the last update on the frame clock to cover those gaps.

        It deliberately stays out of the way while text is streaming: those
        edits are already going out at WRITING_UPDATE_INTERVAL and the
        indicator rides along on them, so the animation never spends the edit
        budget the reply itself needs. Waiting for two intervals of silence
        before taking over is what tells "between pushes" from "stopped".

        It ticks on the frame grid rather than every FRAME_SECONDS. A flat
        sleep measures the gap from the end of the last draw, so the edit's
        own round trip is added to every period and the phase creeps until a
        whole frame falls between two ticks — the act jumping two glyphs at
        once, which is the skip that actually shows. Sleeping to the next
        boundary re-aligns on every pass instead of accumulating, and the
        engine's own pusher (StreamAccumulator.push) reads the same grid, so
        the two drivers agree on which frame it is rather than each keeping
        its own drifting count.
        """
        idle_after = WRITING_UPDATE_INTERVAL * 2
        while True:
            await asyncio.sleep(seconds_to_next_frame())
            now = time.monotonic()
            if last_update is None:
                continue
            if now - last_content_at < idle_after:
                continue
            # Someone has already drawn this frame — the engine pushing, or a
            # slow edit of ours landing late. A second edit would carry the
            # same string, since the whole line is a function of the frame.
            if frame_index(last_update_at) == frame_index(now):
                continue
            try:
                await wrapped_on_update(*last_update)
            except Exception as exc:
                # Same reasoning as StreamAccumulator.emit(): a failed edit
                # (rate limit, deleted message) must not take down the request
                # it is only decorating.
                log.debug(f"Animation tick failed: {exc}")

    try:
        # 3. Process with Global Queue
        async with request_manager.get_context(channel_id):
            # 1. Register ActiveOp INSIDE the lock to prevent races
            op = ActiveOp(
                requester_id=requester_id,
                requester_name=requester_name,
                task=asyncio.current_task(),
            )
            active_ops[channel_id] = op

            # A tool call arrives as a bare function call with model-supplied
            # arguments — no Discord anywhere in it — so a tool that has to
            # credit someone (the knowledge store) or address someone later
            # (a reminder) reads who and where from here instead of trusting
            # the model to pass them.
            anchor_msg_id = 0
            if messages and getattr(messages[0], "window", None):
                win = messages[0].window
                if win.history and win.history[0].id:
                    anchor_msg_id = win.history[0].id
                elif getattr(win, "current", None) and win.current.id:
                    anchor_msg_id = win.current.id
            if not anchor_msg_id and isinstance(target, discord.Message):
                anchor_msg_id = target.id

            with (
                attribution(requester_name, bot_name),
                reminder_origin(channel_id, requester_id, requester_name),
                discord_context.bind(bot, channel, requester_id, requester_name, anchor_message_id=anchor_msg_id),
            ):
                result = await generate_response(
                    client=bot.client,
                    system_prompt=active_sys_prompt,
                    messages=messages,
                    username=requester_name,
                    bot_name=bot_name,
                    on_update=wrapped_on_update,
                    channel_id=channel_id,
                    response_format=response_format,
                    tools=tools,
                    enable_thinking=enable_thinking,
                    continuation_from=continuation_from,
                    show_artifacts=show_artifacts,
                    show_tools=show_tools,
                    show_thinking=show_thinking,
                    on_file_attachments=handle_tool_files,
                )
                reply, model, used_vision, tokens, tps, reasoning, tool_events = result[:7]

        _stop_animating()

        # 5. Finalize
        if on_finalize_callback:
            if live is not None:
                # A cog that supplied only a finalize hook still streamed
                # through the LiveView — settle its pages so the waiting
                # animation doesn't stay frozen on the last one.
                await live.close()
            await on_finalize_callback(reply, model, used_vision, tokens, tps, reasoning, sent_message, tool_events)
        else:
            guild = target.guild

            # Filter events based on show_thinking, show_tools, and show_artifacts.
            # Thinking artifacts do not trigger a thread to be created; only thinking traces
            # or tool executions trigger thread creation.
            has_thinking = any(e.get("type") == "thinking" for e in tool_events) and bool(show_thinking)
            has_tools = any(e.get("type") == "call" for e in tool_events) and bool(show_tools)
            should_thread = bool(guild) and (has_thinking or has_tools)

            # If a thread is created, thinking artifacts should appear in it in their right place
            # (interleaved chronologically with thinking and tool events).
            display_events = [
                e for e in tool_events
                if (e.get("type") == "thinking" and show_thinking)
                or (e.get("type") in ("call", "result") and show_tools)
                or (e.get("type") == "artifact" and (show_artifacts or should_thread))
            ]

            # Nothing was shown while the tools ran, so this inline block is
            # the whole record when a thread isn't possible: the calls and
            # their results both.
            extra_blocks: list[str] = []
            if show_tools and not should_thread:
                formatted_tools = format_tool_events(display_events)
                if formatted_tools.strip():
                    extra_blocks = split_message(formatted_tools.strip(), CHUNK_LIMIT)

            footer = get_message_footer(
                model, used_vision, extra_info, tokens, tps, reasoning, tool_events, persona=persona
            )
            finish_reason = getattr(result, "finish_reason", None)
            if finish_reason in ("length", "max_tokens"):
                footer += "\n-# ✂️ *Response reached token limit. React with ▶️ to continue.*"

            # Every ```mermaid block and `$$…$$` formula the reply wrote, as a
            # picture. Rendered here rather than as the block closed: a render
            # is a round trip to a server, and the reply is worth more than the
            # diagram decorating it — so the stream never waits on one. Each
            # PNG is placed beside the summary line standing where its source
            # was, on a page that ended there so it can't slide down the reply.
            if live:
                # Closed first, because a reply that ended mid-block — the
                # model stopped before its closing fence, or ran out of room —
                # only hands its diagram over when the fence is closed for it.
                # Taking them before that got the source attached and the
                # picture silently skipped. close() is idempotent; finalize()
                # calls it again below.
                await live.close()
                for block in live.take_renders():
                    try:
                        if block.kind == MATH:
                            from bananabot.render_state import is_math_rendering_enabled

                            image = await render_latex(block.source) if is_math_rendering_enabled() else None
                        elif block.kind == TABLE:
                            from bananabot.render_state import is_table_rendering_enabled

                            image = await render_table(block.source) if is_table_rendering_enabled() else None
                        else:
                            from bananabot.render_state import is_mermaid_rendering_enabled

                            image = await render_mermaid(block.source) if is_mermaid_rendering_enabled() else None
                        if image:
                            live.attach(
                                image_name(block.source_name, image),
                                image,
                                near=block.source_name,
                                page_index=block.page_index,
                            )
                    except Exception as render_err:
                        log.warning(f"Failed rendering attachment for {block.source_name}: {render_err}")

            # Anything generate_image produced during the tool rounds. Queued
            # rather than sent: finalize() is the one point where the reply
            # has stopped growing and a message can carry an attachment
            # without being edited again straight after.
            for image in take_pending():
                if image.filename.lower() not in attached_filenames:
                    attached_filenames.add(image.filename.lower())
                    if live:
                        live.attach(image.filename, image.data)
                    else:
                        log.warning(
                            f"Generated an image for '{image.prompt[:40]}' but this "
                            "request renders without a LiveView; it can't be attached."
                        )

            # Anything play_music sent during the tool rounds, the same way.
            for track in take_pending_tracks():
                if track.filename.lower() not in attached_filenames:
                    attached_filenames.add(track.filename.lower())
                    if live:
                        live.attach(track.filename, track.data)
                    else:
                        log.warning(
                            f"Sent the track '{track.title[:40]}' but this request "
                            "renders without a LiveView; it can't be attached."
                        )

            # Anything speak produced during the tool rounds, attached as audio.
            for speech in take_pending_speech():
                if speech.filename.lower() not in attached_filenames:
                    attached_filenames.add(speech.filename.lower())
                    if live:
                        live.attach(speech.filename, speech.data)
                    else:
                        log.warning(
                            f"Spoke aloud for '{speech.text[:40]}' but this request "
                            "renders without a LiveView; it can't be attached."
                        )

            # Anything recall pulled out of the knowledge base, the same way.
            for media in take_pending_media():
                if media.filename.lower() not in attached_filenames:
                    attached_filenames.add(media.filename.lower())
                    if live:
                        live.attach(media.filename, media.data)
                    else:
                        log.warning(
                            f"Recalled '{media.filename[:40]}' from the knowledge base "
                            "but this request renders without a LiveView; it can't be attached."
                        )

            # Anything sandbox_attach_file produced during the tool rounds, the same way.
            for sfile in take_pending_sandbox_files():
                if sfile.filename.lower() not in attached_filenames:
                    attached_filenames.add(sfile.filename.lower())
                    if live:
                        live.attach(sfile.filename, sfile.data)
                    else:
                        log.warning(
                            f"Attached sandbox file '{sfile.filename}' but this request "
                            "renders without a LiveView; it can't be attached."
                        )

            # Auto-attach safety net: if the model wrote `<FILE filename></FILE>` in reply text
            # instead of calling sandbox_attach_file, retrieve and attach it from sandbox.
            if live and reply:
                import re
                from pathlib import Path
                from bananabot.sandbox_client import sandbox_client

                for match in re.finditer(r"<FILE\s+([^>]+)>(?:.*?</FILE>)?", reply, re.IGNORECASE):
                    raw_name = match.group(1).strip().strip("\"'").strip("<>")
                    base_name = Path(raw_name).name
                    if base_name and base_name.lower() not in attached_filenames:
                        try:
                            data = await sandbox_client.download_file(path=raw_name)
                            if data:
                                target_page = next(
                                    (i for i, p in enumerate(live._pages) if match.group(0) in p.text or base_name in p.text),
                                    len(live._pages) - 1,
                                )
                                live.attach(base_name, data, page_index=target_page)
                                attached_filenames.add(base_name.lower())
                                log.info(f"Auto-attached referenced sandbox file '{base_name}' from reply text to page {target_page}.")
                        except Exception as exc:
                            log.debug(f"Could not auto-attach referenced sandbox file '{raw_name}': {exc}")

            async with send_lock:
                sent_messages = await live.finalize(footer=footer, extra_blocks=extra_blocks) if live else []

            main_sent = sent_messages[0] if sent_messages else None
            last_sent = sent_messages[-1] if sent_messages else None

            if finish_reason in ("length", "max_tokens") and last_sent:
                try:
                    await last_sent.add_reaction("▶️")
                    store_pending_continuation(
                        last_sent.id,
                        PendingContinuation(
                            kind="token_limit",
                            channel_id=channel_id,
                            requester_id=requester_id,
                            requester_name=requester_name,
                            target=target,
                            system_prompt=active_sys_prompt,
                            messages=messages,
                            response_format=response_format,
                            tools=tools,
                            enable_thinking=enable_thinking,
                            show_thinking=show_thinking,
                            show_tools=show_tools,
                            show_artifacts=show_artifacts,
                            continuation_from=result.reply,
                        ),
                    )
                except Exception as react_err:
                    log.warning(f"Failed to add token continuation reaction: {react_err}")

            # Create a thread with the reasoning + tool-call trace, in order
            if should_thread and main_sent:
                try:
                    if has_thinking:
                        thread_name = "💭 Thinking"
                    elif has_tools:
                        thread_name = "🔧 Tool Execution Logs"
                    else:
                        thread_name = "💭 Generation Trace"
                    thread = await main_sent.create_thread(
                        name=thread_name,
                        auto_archive_duration=60
                    )
                    logs = format_thinking_trace(display_events)
                    # Send logs in chunks if needed
                    for chunk in split_message(logs, 2000):
                        await thread.send(content=chunk)
                except Exception as e:
                    log.warning(f"Failed to create thinking/tool log thread: {e}")

    except asyncio.CancelledError:
        # asyncio.CancelledError is a BaseException, not an Exception, so it
        # never reaches the `except Exception` below — /ftg's `op.task.cancel()`
        # fallback (used whenever the engine doesn't expose a stream to cancel
        # directly: the openai engine entirely, and LM Studio's tool-calling
        # path) raises exactly this. Without this handler, cancelling one of
        # those requests sent no cancellation DM and left the live message(s)
        # frozen on their last animation/tool-call/partial-reply state forever.
        if op and op.aborted_by_id:
            await _notify_cancelled()
            await send_cancellation_dms(bot, op, channel)
        raise
    except Exception as err:
        from bananabot.engines import ProviderQuotaExceededError, classify_provider_error

        if is_abort_error(err) and op and op.aborted_by_id:
            await _notify_cancelled()
            await send_cancellation_dms(bot, op, channel)
        elif (
            isinstance(err, ProviderQuotaExceededError)
            or classify_provider_error(err).is_quota_exceeded
            or classify_provider_error(err).is_rate_limit
        ):
            classification = classify_provider_error(err)
            is_rl = classification.is_rate_limit and not (
                isinstance(err, ProviderQuotaExceededError) or classification.is_quota_exceeded
            )
            log.warning(f"Provider {'rate limit / cooldown' if is_rl else 'quota exhausted'}: {err}")
            _stop_animating()
            if live is not None:
                try:
                    async with send_lock:
                        await live.close()
                except Exception:
                    pass
            model_name = getattr(err, "model", "") or "current model"
            partial_reply = getattr(err, "partial_reply", "") or continuation_from
            if is_rl:
                wait_sec = int(classification.retry_after or 60)
                notice_text = (
                    f"⏳ **Model Cooldown / Rate Limit** for `{model_name}`.\n"
                    f"The provider requested a pause of ~{wait_sec}s.\n"
                    f"Click **Retry Request** below (or react with 🔄) to resume once the cooldown clears."
                )
            else:
                notice_text = (
                    f"⚠️ **Provider Quota Reached** for model `{model_name}`.\n"
                    f"Please ask an admin to load another model (e.g. `/admin load`) or switch router.\n"
                    f"Once ready, click **Retry Request** below (or react with 🔄) to continue your request."
                )
            try:
                continuation_id = random.randint(1_000_000_000, 9_999_999_999)
                retry_view = QuotaRetryView(
                    continuation_id=continuation_id,
                    requester_id=requester_id,
                    bot=bot,
                )
                continuation = PendingContinuation(
                    kind="cooldown" if is_rl else "quota",
                    channel_id=channel_id,
                    requester_id=requester_id,
                    requester_name=requester_name,
                    target=target,
                    system_prompt=active_sys_prompt,
                    messages=messages,
                    response_format=response_format,
                    tools=tools,
                    enable_thinking=enable_thinking,
                    show_thinking=show_thinking,
                    show_tools=show_tools,
                    show_artifacts=show_artifacts,
                    continuation_from=partial_reply,
                )
                store_pending_continuation(continuation_id, continuation)

                quota_msg = None
                if is_interaction:
                    quota_msg = await target.followup.send(
                        notice_text,
                        ephemeral=True,
                        view=retry_view,
                        wait=True,
                    )
                else:
                    quota_msg = await send_private_error(
                        bot,
                        requester_id,
                        notice_text,
                        fallback=channel if is_self else target,
                        view=retry_view,
                    )

                if quota_msg and hasattr(quota_msg, "id"):
                    store_pending_continuation(quota_msg.id, continuation)
                    if not is_interaction:
                        try:
                            await quota_msg.add_reaction("🔄")
                        except Exception:
                            pass
            except Exception as quota_post_err:
                log.warning(f"Failed to post quota notice: {quota_post_err}")
        else:
            log.error(f"Error in managed request: {err}")
            _stop_animating()
            if live is not None:
                # Leave whatever streamed successfully on screen as final
                # content with an interruption marker rather than frozen mid-animation.
                try:
                    async with send_lock:
                        if live.started:
                            err_brief = str(err).splitlines()[0] if str(err).splitlines() else "generation error"
                            await live.mark_cancelled(f"⚠️ *(Response interrupted: {err_brief})*")
                        else:
                            await live.close()
                except Exception:
                    pass
            error_text = lms_error_msg(err)
            try:
                if is_interaction:
                    if live is None or not live.started:
                        await target.edit_original_response(content=error_text)
                    else:
                        await target.followup.send(error_text, ephemeral=True)
                else:
                    await send_private_error(
                        bot, requester_id, error_text,
                        fallback=channel if is_self else target,
                    )
            except Exception:
                pass
    finally:
        # Only clear the registry if it still holds *our* op. Cancelling this
        # request releases the channel lock while its own teardown is still
        # awaiting (the cancellation notice, then the DMs), which is long
        # enough for the next queued request in this channel to start and
        # register itself — popping blindly here would deregister that one
        # instead, leaving /ftg reporting "no ongoing operation" for a
        # request that is very much running.
        if active_ops.get(channel_id) is op:
            active_ops.pop(channel_id, None)
        if typing_task:
            typing_task.cancel()
        _stop_animating()
        from bananabot.authorization import authorization_manager
        from bananabot.sandbox_client import sandbox_client

        authorization_manager.clear_request_authorizations()
        try:
            await authorization_manager.cancel_pending_authorizations(channel_id)
        except Exception:
            pass
        try:
            asyncio.create_task(sandbox_client.reset_session_hosts())
        except Exception:
            pass


async def resolve_model(client: Optional[Any] = None) -> Optional[str]:
    """The model a request goes to: whatever the chat slot resolves to.

    The bot does not choose. It used to — a configured default, the first
    model the backend listed, a substitution when the active model couldn't
    see an image — and all of it amounted to naming a model the backend had
    not been asked to serve. Loading is `/admin load`, and generation follows
    it; the one exception is an empty slot, which loads rather than leaving
    the channel unanswered (engines.ModelSlot.resolve, shared with images).

    Backends where nothing is ever "loaded" (a hosted API, a plain
    OpenAI-compatible server) report everything they serve as loaded, so
    nothing is ever loaded on their behalf.
    """
    from bananabot.engines import engine

    return await engine.slots["chat"].resolve(client)


def warn_if_blind(model_id: str) -> None:
    """Say so when images are going to a model not known to see them.

    Nothing is re-routed on the strength of this — the loaded model is the
    one that answers. But a model that silently ignores an attachment looks
    exactly like the bot losing the picture, and that is worth a line in the
    log to tell the two apart.
    """
    from bananabot.model_state import get_vision_capable_models

    vision_capable = get_vision_capable_models()
    if model_id in vision_capable:
        return

    log.warning(
        f"Sending images to '{model_id}', which is not known to be "
        "vision-capable. If it can't see them, load a model that can — or "
        "add it to VISION_MODELS if it can and the backend can't say so."
    )


# ── Active operations registry ────────────────────────────────────────────────
# Maps channel_id → ActiveOp

@dataclass
class ActiveOp:
    stream: Any = None  # engine-specific cancel handle (e.g. AsyncPredictionStream)
    task: "asyncio.Task | None" = None
    requester_id: int = 0
    requester_name: str = ""
    aborted_by_id: int | None = None
    aborted_by_name: str = ""
    start_time: float = field(default_factory=time.time)
    pause_status: str | None = None


# Global registry (module-level, single-process)
active_ops: dict[int, ActiveOp] = {}


# ── Pending Continuation Registry ─────────────────────────────────────────────

@dataclass
class PendingContinuation:
    kind: str  # "quota" | "token_limit"
    channel_id: int
    requester_id: int
    requester_name: str
    target: Any
    system_prompt: str
    messages: list[ChatMessage]
    response_format: dict | None = None
    tools: list[Callable] | None = None
    enable_thinking: bool | None = None
    show_thinking: bool = False
    show_tools: bool = False
    show_artifacts: bool = True
    continuation_from: str = ""
    created_at: float = field(default_factory=time.monotonic)
    registered_ids: list[int] = field(default_factory=list)


_pending_continuations: dict[int, PendingContinuation] = {}


def get_pending_continuation(message_id: int) -> PendingContinuation | None:
    now = time.monotonic()
    expired = [k for k, v in _pending_continuations.items() if now - v.created_at > 7200]
    for k in expired:
        _pending_continuations.pop(k, None)
    return _pending_continuations.get(message_id)


def store_pending_continuation(message_id: int, pending: PendingContinuation) -> None:
    if message_id not in pending.registered_ids:
        pending.registered_ids.append(message_id)
    _pending_continuations[message_id] = pending


def remove_pending_continuation(message_id: int) -> PendingContinuation | None:
    pending = _pending_continuations.pop(message_id, None)
    if pending is not None:
        for other_id in pending.registered_ids:
            _pending_continuations.pop(other_id, None)
    return pending


class QuotaRetryView(discord.ui.View):
    def __init__(self, continuation_id: int, requester_id: int, bot: discord.Client) -> None:
        super().__init__(timeout=7200)
        self.continuation_id = continuation_id
        self.requester_id = requester_id
        self.bot = bot

    @discord.ui.button(label="Retry Request", emoji="🔄", style=discord.ButtonStyle.primary)
    async def retry_button(self, interaction: discord.Interaction, button: discord.ui.Button) -> None:
        from bananabot.permissions import is_admin
        from bananabot.rate_limiter import check_rate_limit, rate_limit_message

        if interaction.user.id != self.requester_id and not is_admin(interaction.user.id):
            await interaction.response.send_message(
                "Only the original requester or an admin can retry this request.",
                ephemeral=True,
            )
            return

        allowed, retry_after = await check_rate_limit(interaction.user.id)
        if not allowed:
            await interaction.response.send_message(rate_limit_message(retry_after), ephemeral=True)
            return

        pending = remove_pending_continuation(self.continuation_id)
        if pending is None:
            await interaction.response.send_message(
                "This retry request has expired or was already continued.",
                ephemeral=True,
            )
            return

        button.disabled = True
        button.label = "Retrying…"
        try:
            await interaction.response.edit_message(
                content="🔄 *Retrying request with the currently loaded model…*",
                view=self,
            )
        except Exception:
            pass

        channel = (
            interaction.channel
            or self.bot.get_channel(pending.channel_id)
        )
        if channel is None:
            try:
                channel = await self.bot.fetch_channel(pending.channel_id)
            except Exception:
                pass
        if channel is None:
            channel = interaction.user

        target = ChannelTarget(
            channel=channel,
            requester_id=pending.requester_id,
            requester_name=pending.requester_name,
        )

        await run_managed_request(
            bot=self.bot,
            target=target,
            system_prompt=pending.system_prompt,
            messages=pending.messages,
            response_format=pending.response_format,
            tools=pending.tools,
            enable_thinking=pending.enable_thinking,
            show_thinking=pending.show_thinking,
            show_tools=pending.show_tools,
            show_artifacts=pending.show_artifacts,
            continuation_from=pending.continuation_from,
            requester_id=pending.requester_id,
            requester_name=pending.requester_name,
        )


# ── Model listing / capabilities / generation — delegated to the active engine ─

async def refresh_model_capabilities(client: Optional[Any] = None) -> None:
    from bananabot.engines import engine

    await engine.refresh_model_capabilities(client)


async def list_available_models(client: Optional[Any] = None) -> list[str]:
    from bananabot.engines import engine

    return await engine.list_available_models(client)


async def list_loaded_models(client: Optional[Any] = None) -> list[str]:
    from bananabot.engines import engine

    return await engine.list_loaded_models(client)


async def generate_response(
    *,
    client: Any,
    system_prompt: str,
    messages: list[ChatMessage],
    username: str,
    bot_name: str = "",
    on_update: Callable[[str, str, str], Awaitable[None]] | None = None,
    channel_id: int | None = None,
    response_format: dict | None = None,
    tools: list[Callable] | None = None,
    enable_thinking: bool | None = None,
    continuation_from: str = "",
    show_artifacts: bool = True,
    show_tools: bool = False,
    show_thinking: bool = False,
    on_file_attachments: Any = None,
) -> Any:
    """
    Stream a chat completion from the active inference engine.

    Returns a GenerationResult with:
    (reply_text, model_used, used_vision, token_count, tokens_per_second, reasoning, tool_events, finish_reason).
    `on_update(accumulated_text, model, state)` is called with state being
    'animation' or 'writing'.
    """
    from bananabot.engines import engine
    from bananabot.thinking_state import resolve_enable_thinking

    effective_enable_thinking = resolve_enable_thinking(enable_thinking)

    return await engine.generate_response(
        client=client,
        system_prompt=system_prompt,
        messages=messages,
        username=username,
        bot_name=bot_name,
        on_update=on_update,
        channel_id=channel_id,
        response_format=response_format,
        tools=tools,
        enable_thinking=effective_enable_thinking,
        continuation_from=continuation_from,
        show_artifacts=show_artifacts,
        show_tools=show_tools,
        show_thinking=show_thinking,
        on_file_attachments=on_file_attachments,
    )
