"""
generation.py — Request orchestration, independent of which inference engine is active.

Responsibilities:
  - Queue/serialize requests (global + per-channel) via RequestManager
  - Own the ActiveOp registry so streams/tasks can be cancelled or inspected
  - Drive the Discord-facing lifecycle of a request (typing, live edits, footers)
  - Dispatch actual generation/model-listing to `bananabot.engines.engine`

No engine-specific code (LM Studio SDK calls, OpenAI SDK calls) lives here —
see interfaces/engine.py for the abstraction, and openai_engine.py / lmstudio_engine.py
for the backends. The live rendering of a streaming reply (pagination,
code-block squeezing) lives in live_view.py, and everything about what the
model is *shown* — assembly, markup, budget — lives in context.py.
"""
from __future__ import annotations

import asyncio
import time
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any, Awaitable, Callable, Optional

from bananabot.pipeline import reply_details
from bananabot.settings import runtime_settings  # noqa: F401 — max_parallel_requests is read below, once
from bananabot.settings.config import config
from bananabot.pipeline.context import ChatMessage, fit_messages_to_context
from bananabot.engines.llm_client import llm_client
from bananabot.log import get_logger
from bananabot.interfaces.messages import ensure_id
from bananabot.interfaces.reply import ReplySink
from bananabot.tool_runtime.tool_offer import initial_tools
from bananabot.interfaces.engine import ReplyDetails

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
        self._semaphore = asyncio.Semaphore(config.max_parallel_requests)
        # Keyed by namespaced conversation id ("discord:123"), so two
        # platforms whose channels share a number don't queue behind each other.
        self._channel_locks: dict[str, asyncio.Lock] = defaultdict(asyncio.Lock)
        self._waiting_count = 0

    def get_lock(self, channel_id: int | str) -> asyncio.Lock:
        return self._channel_locks[ensure_id(channel_id)]

    def get_context(self, channel_id: int | str):
        return RequestContext(self, channel_id)


class RequestContext:
    def __init__(self, manager: RequestManager, channel_id: int | str):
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


async def _spoken_reply(reply: str) -> bytes | None:
    """The reply read aloud in the default voice; None when there's nothing
    sayable or synthesis fails — the text reply stands either way."""
    from bananabot.audio.audio import speakable
    from bananabot.rendering.helpers import FOOTER_DELIMITER
    from bananabot.tools.speech_tools import MAX_SPEECH_CHARS, synthesize_speech

    text = speakable(reply.split(FOOTER_DELIMITER, 1)[0], MAX_SPEECH_CHARS)
    if not text:
        return None
    try:
        return await synthesize_speech(text)
    except Exception as exc:
        log.warning(f"Could not speak the reply aloud: {exc}")
        return None


async def _save_details(message_ids: list[str], sink: ReplySink, details: Any) -> None:
    """Keep a reply's details under every message it went out as. The reply is
    already sent; nothing here may turn it into a failed request."""
    if details is None:
        return
    try:
        await reply_details.save(message_ids, sink.conversation.id, details)
    except Exception as exc:
        log.warning(f"Could not keep the reply's details: {exc}")


async def run_managed_request(
    *,
    # Where the reply goes, and who asked: built by the platform's adapter.
    sink: ReplySink,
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
    persona: Any = None,
    # Attach a spoken copy of the reply: set when the request was itself a
    # voice message, so a voice note is answered in kind.
    speak_reply: bool = False,
    # Hooks for customization
    on_update_callback: Optional[Callable[[str, str, str, Optional[Any]], Awaitable[Optional[Any]]]] = None,
    on_finalize_callback: Optional[Callable[[str, str, bool, int, float, str, Optional[Any], Optional[list[dict]]], Awaitable[None]]] = None,
) -> None:
    """
    Centralized lifecycle for an LLM request.
    Handles ActiveOp registration, typing indicators, queuing, and streaming.
    """
    from bananabot.rendering.helpers import (
        get_message_footer,
        is_abort_error,
        lms_error_msg,
        split_message,
        format_tool_events,
        format_thinking_trace,
        is_default_persona,
        thinking_status,
        pick_thinking_act,
        frame_index,
        seconds_to_next_frame,
    )
    from bananabot.engines.stream import WRITING_UPDATE_INTERVAL
    from bananabot.rendering.diagrams import image_name, render_mermaid
    from bananabot.rendering.latex import render_latex
    from bananabot.rendering.tables import render_table
    from bananabot.pipeline.live_view import MATH, TABLE, LiveView
    from bananabot.tools.file_collector import (
        drain_all_pending_files,
        start_all_collecting,
    )
    from bananabot.tools.knowledge_tools import (
        DEFAULT_ATTRIBUTION,
        attribution,
    )
    from bananabot.tools.reminder_tools import origin as reminder_origin

    received = time.monotonic()
    client = llm_client()
    channel_id = sink.channel_key
    requester_id = sink.requester_key
    requester_name = sink.requester.name if sink.requester is not None else ""
    bot_name = sink.bot_name or DEFAULT_ATTRIBUTION

    from bananabot.settings.flags import (
        is_show_artifacts_enabled,
        is_show_thinking_enabled,
        is_show_tools_enabled,
    )
    from bananabot.settings.thinking_state import resolve_enable_thinking

    if show_artifacts is None:
        show_artifacts = is_show_artifacts_enabled()
    if show_tools is None:
        show_tools = is_show_tools_enabled()
    if show_thinking is None:
        show_thinking = is_show_thinking_enabled()
    enable_thinking = resolve_enable_thinking(enable_thinking)

    # Refused before anything else — the queue, a tool's start_collecting,
    # even resolve_model's own round trip — so a locked-down bot costs a
    # locked requester nothing but one ephemeral/DM line. The admin is the
    # one person who can still get through: they're the only one who can
    # lift the lock again, so a lockdown that also shut them out would need
    # a restart to undo.
    from bananabot.settings.flags import is_locked
    from bananabot.access.account import is_admin

    async def refused_by_lockdown() -> bool:
        if not is_locked() or is_admin(requester_id):
            return False
        await sink.notice_private("🔒 The bot is locked down by an admin. Try again later.")
        return True

    if await refused_by_lockdown():
        return

    # Fresh per request, and before any tool can run: tool attachments drop
    # their bytes into collectors and this function attaches them to the reply.
    start_all_collecting()

    # Checked here, before any of the streaming machinery is set up, so that
    # "nothing is loaded" is one ephemeral line rather than a failed
    # generation the channel watches happen.
    if not await resolve_model(client):
        no_model_msg = (
            "⚠️ No model is loaded. Ask an admin to configure or load a model on the admin page or with `/admin load`."
        )
        await sink.notice_private(no_model_msg)
        return

    # Inject environment context into the system prompt.
    active_sys_prompt = system_prompt + sink.environment_note()

    # Fit the conversation to the context window before it reaches any engine.
    dropped: list[int] = []
    messages = fit_messages_to_context(
        system_prompt=active_sys_prompt,
        messages=messages,
        tools=initial_tools(tools),
        context_length=config.context_length,
        on_dropped=dropped.append,
    )

    # 1. Setup typing management
    op: ActiveOp | None = None
    # An interaction relies on the native "thinking" bubble, so its sink has no
    # typing loop; for messages (pings/reactions) we start typing immediately
    # since there is no other feedback.
    typing_task: Optional[asyncio.Task] = None
    if not sink.shows_progress:
        typing_task = asyncio.create_task(sink.typing_loop())

    sent_message: Any | None = None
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

    op: ActiveOp | None = None

    # The plain-text default reply path renders through a LiveView; cogs that
    # pass their own on_update_callback (embed-based: tldr/translate/reactions)
    # do their own rendering and never build one.
    live: LiveView | None = None
    if on_update_callback is None:
        live = LiveView(
            sink=sink,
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
                    if len(current) + len(suffix) > sink.hard_limit:
                        current = current[: sink.hard_limit - len(suffix)]
                    await sent_message.edit(content=current + suffix)
                else:
                    await sink.notice_ephemeral(CANCELLED_MARKER)
        except Exception:
            pass

    async def wrapped_on_update(partial: str, model: str, state: str) -> None:
        nonlocal sent_message, typing_task, anim_task, anim_done
        nonlocal last_update, last_update_at, last_content_at
        if anim_done:
            return
        if typing_task is None:
            typing_task = asyncio.create_task(sink.typing_loop())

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
        queued = time.monotonic()
        async with request_manager.get_context(channel_id):
            queue_seconds = time.monotonic() - queued
            # Again: the lock may have been engaged while this one was queued.
            if await refused_by_lockdown():
                return

            # 1. Register ActiveOp INSIDE the lock to prevent races
            op = ActiveOp(
                requester_id=requester_id,
                requester_name=requester_name,
                task=asyncio.current_task(),
            )
            active_ops[ensure_id(channel_id)] = op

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
            if not anchor_msg_id:
                anchor_msg_id = sink.anchor_native_id

            with (
                attribution(requester_name, bot_name),
                reminder_origin(
                    channel_id, requester_id, requester_name,
                    getattr(sink.conversation, "kind", None),
                ),
                sink.bind_request(anchor_message_id=anchor_msg_id),
            ):
                result = await generate_response(
                    client=client,
                    system_prompt=active_sys_prompt,
                    messages=messages,
                    username=requester_name,
                    bot_name=bot_name,
                    on_update=wrapped_on_update,
                    channel_id=channel_id,
                    response_format=response_format,
                    tools=tools,
                    enable_thinking=enable_thinking,
                    show_artifacts=show_artifacts,
                    show_tools=show_tools,
                    show_thinking=show_thinking,
                    on_file_attachments=handle_tool_files,
                )
                reply, model, used_vision, tokens, tps, reasoning, tool_events = result[:7]

        _stop_animating()

        details = None
        try:
            details = getattr(result, "details", None) or ReplyDetails(
                requested_model=model, output_tokens=tokens or None, used_vision=used_vision,
            )
            if persona:
                details.persona = getattr(persona, "display_label", None) or str(persona).strip()
                details.persona_is_default = is_default_persona(persona)
            details.note = extra_info or None
            details.queue_seconds = queue_seconds
            details.total_seconds = time.monotonic() - received
            if config.context_length:
                details.context_limit = config.context_length
            details.dropped_messages = sum(dropped)
        except Exception as exc:
            log.warning(f"Could not describe this reply: {exc}")

        # 5. Finalize
        if on_finalize_callback:
            if live is not None:
                # A cog that supplied only a finalize hook still streamed
                # through the LiveView — settle its pages so the waiting
                # animation doesn't stay frozen on the last one.
                await live.close()
            with reply_details.finalizing(details) as noted:
                await on_finalize_callback(reply, model, used_vision, tokens, tps, reasoning, sent_message, tool_events)
            # What the callback says it sent; else the message it streamed into.
            fallback = reply_details.message_id(sent_message)
            await _save_details(noted or ([fallback] if fallback else []), sink, details)
        else:
            # Filter events based on show_thinking, show_tools, and show_artifacts.
            # Thinking artifacts do not trigger a thread to be created; only thinking traces
            # or tool executions trigger thread creation.
            has_thinking = any(e.get("type") == "thinking" for e in tool_events) and bool(show_thinking)
            has_tools = any(e.get("type") == "call" for e in tool_events) and bool(show_tools)
            should_thread = sink.can_thread and (has_thinking or has_tools)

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
                    extra_blocks = split_message(formatted_tools.strip(), sink.chunk_limit)

            footer = get_message_footer(
                model, used_vision, extra_info, tokens, reasoning, tool_events,
                persona=persona, details=details,
            )
            finish_reason = getattr(result, "finish_reason", None)
            if finish_reason in ("length", "max_tokens"):
                footer += "\n-# ✂️ *Response reached output token limit.*"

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
                            from bananabot.settings.flags import is_math_rendering_enabled

                            image = await render_latex(block.source) if is_math_rendering_enabled() else None
                        elif block.kind == TABLE:
                            from bananabot.settings.flags import is_table_rendering_enabled

                            image = await render_table(block.source) if is_table_rendering_enabled() else None
                        else:
                            from bananabot.settings.flags import is_mermaid_rendering_enabled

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

            # Anything tools produced during the tool rounds. Queued
            # rather than sent: finalize() is the one point where the reply
            # has stopped growing and a message can carry an attachment
            # without being edited again straight after.
            for filename, data in drain_all_pending_files():
                if filename.lower() not in attached_filenames:
                    attached_filenames.add(filename.lower())
                    if live:
                        live.attach(filename, data)
                    else:
                        log.warning(
                            f"Generated attachment '{filename[:40]}' but this "
                            "request renders without a LiveView; it can't be attached."
                        )

            # A spoken copy, unless the model already spoke for itself.
            if speak_reply and live and reply and "speech.wav" not in attached_filenames:
                spoken = await _spoken_reply(reply)
                if spoken:
                    attached_filenames.add("reply.wav")
                    live.attach("reply.wav", spoken)

            # Auto-attach safety net: if the model wrote `<FILE filename></FILE>` in reply text
            # instead of calling attach_file, retrieve and attach it from sandbox.
            if live and reply:
                import re
                from pathlib import Path
                from bananabot.workers.sandbox_client import sandbox_client
                from bananabot.tools.sandbox_tools import current_workspace

                for match in re.finditer(r"<FILE\s+([^>]+)>(?:.*?</FILE>)?", reply, re.IGNORECASE):
                    raw_name = match.group(1).strip().strip("\"'").strip("<>")
                    base_name = Path(raw_name).name
                    if base_name and base_name.lower() not in attached_filenames:
                        try:
                            data = await sandbox_client.download_file(
                                path=raw_name, workspace=current_workspace(ensure_id(channel_id))
                            )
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
                if live:
                    await live.finalize(footer=footer, extra_blocks=extra_blocks)
                sent_messages = live.sent if live else []
            await _save_details([m.ref.id for m in sent_messages], sink, details)

            main_sent = sent_messages[0] if sent_messages else None
            # Create a thread with the reasoning + tool-call trace, in order
            if should_thread and main_sent:
                try:
                    if has_thinking:
                        thread_name = "💭 Thinking"
                    elif has_tools:
                        thread_name = "🔧 Tool Execution Logs"
                    else:
                        thread_name = "💭 Generation Trace"
                    await sink.post_trace(
                        main_sent, thread_name, format_thinking_trace(display_events)
                    )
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
            await sink.notify_cancelled(op)
        raise
    except Exception as err:
        if is_abort_error(err) and op and op.aborted_by_id:
            await _notify_cancelled()
            await sink.notify_cancelled(op)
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
                await sink.report_error(
                    error_text, started=live is not None and live.started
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
        if active_op_for(channel_id) is op:
            active_ops.pop(ensure_id(channel_id), None)
        if typing_task:
            typing_task.cancel()
        _stop_animating()
        from bananabot.access.authorization import authorization_manager

        if op is not None:  # one still queued must not end the running one's approvals
            authorization_manager.clear_request_authorizations(ensure_id(channel_id))
            try:
                await authorization_manager.cancel_pending_authorizations(channel_id)
            except Exception:
                pass


async def resolve_model(client: Optional[Any] = None) -> Optional[str]:
    """The model a request goes to: whatever the chat slot resolves to.

    The bot does not choose. It used to — a configured default, the first
    model the backend listed, a substitution when the active model couldn't
    see an image — and all of it amounted to naming a model the backend had
    not been asked to serve. Loading is `/admin load`, and generation follows
    it; the one exception is an empty slot, which loads rather than leaving
    the channel unanswered (model_targets.ModelTargets.resolve).

    Backends where nothing is ever "loaded" (a hosted API, a plain
    OpenAI-compatible server) report everything they serve as loaded, so
    nothing is ever loaded on their behalf.
    """
    from bananabot.models.model_targets import targets

    return await targets.resolve("chat", client)


def warn_if_blind(model_id: str) -> None:
    """Say so when images are going to a model not known to see them.

    Nothing is re-routed on the strength of this — the loaded model is the
    one that answers. But a model that silently ignores an attachment looks
    exactly like the bot losing the picture, and that is worth a line in the
    log to tell the two apart.
    """
    from bananabot.models.model_state import known_vision

    if known_vision(model_id):
        return

    log.warning(
        f"Sending images to '{model_id}', which the backend doesn't report as "
        "vision-capable. A refusal falls back to OCR text; a model that accepts "
        "the request but ignores the picture can't be detected."
    )


# ── Active operations registry ────────────────────────────────────────────────
# Maps channel_id → ActiveOp

@dataclass
class ActiveOp:
    stream: Any = None  # engine-specific cancel handle (e.g. AsyncPredictionStream)
    task: "asyncio.Task | None" = None
    requester_id: int | str = 0  # native Discord int, or a namespaced id
    requester_name: str = ""
    aborted_by_id: int | str | None = None
    aborted_by_name: str = ""
    start_time: float = field(default_factory=time.time)
    _pause_status: str | None = field(default=None, init=False)
    _paused_since: float = field(default=0.0, init=False)
    _paused_total: float = field(default=0.0, init=False)

    # Set while a human is being asked to approve something; the time spent so
    # is not the tool's (see paused_seconds).
    @property
    def pause_status(self) -> str | None:
        return self._pause_status

    @pause_status.setter
    def pause_status(self, value: str | None) -> None:
        now = time.monotonic()
        if value and not self._pause_status:
            self._paused_since = now
        elif self._pause_status and not value:
            self._paused_total += now - self._paused_since
        self._pause_status = value

    @property
    def paused_seconds(self) -> float:
        waiting = time.monotonic() - self._paused_since if self._pause_status else 0.0
        return self._paused_total + waiting


# Global registry (module-level, single-process), keyed by namespaced
# conversation id ("discord:123"). Read it through `active_op_for` rather than
# indexing it with a raw channel id.
active_ops: dict[str, ActiveOp] = {}


def active_op_for(channel_id: int | str | None) -> ActiveOp | None:
    """The operation running in a channel, whichever form its id is in."""
    if channel_id is None:
        return None
    return active_ops.get(ensure_id(channel_id))


async def cancel_active_op(
    channel_id: int | str | None, by_id: int | str, by_name: str
) -> bool:
    """Abort the operation running in a channel, recording who did it.

    Shared by the Discord `/ftg` command and the neutral `ftg` command so
    both cancel the same way (stream first, else the task). Returns False
    when nothing was running; the caller words the reply.
    """
    op = active_op_for(channel_id)
    if not op:
        return False
    op.aborted_by_id = by_id  # type: ignore[assignment]
    op.aborted_by_name = by_name
    if op.stream:
        try:
            await op.stream.cancel()
        except Exception:
            pass
    elif op.task:
        op.task.cancel()
    return True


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
    show_artifacts: bool = True,
    show_tools: bool = False,
    show_thinking: bool = False,
    on_file_attachments: Any = None,
    update_interval: float | None = None,
) -> Any:
    """
    Stream a chat completion from the active inference engine.

    Returns a GenerationResult with:
    (reply_text, model_used, used_vision, token_count, tokens_per_second, reasoning, tool_events, finish_reason).
    `on_update(accumulated_text, model, state)` is called with state being
    'animation' or 'writing'.
    """
    from bananabot.engines import engine
    from bananabot.settings.thinking_state import resolve_enable_thinking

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
        show_artifacts=show_artifacts,
        show_tools=show_tools,
        show_thinking=show_thinking,
        on_file_attachments=on_file_attachments,
        update_interval=update_interval,
    )
