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
code-block squeezing, tool call summaries) lives in live_view.py.
"""
from __future__ import annotations

import asyncio
import inspect
import json
import time
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any, Awaitable, Callable, Optional

import discord

from bananabot.config import config
from bananabot.log import get_logger

log = get_logger(__name__)

CANCELLED_MARKER = "🗑️ *Cancelled.*"

# Room left for the model to actually answer in, plus whatever tool calls and
# results get appended to the conversation during a multi-round generation.
RESPONSE_RESERVE_TOKENS = 2048

# What one image costs in the prompt, roughly. Counting its base64 length
# would overstate it by an order of magnitude — vision models encode an image
# as a few hundred tokens regardless of file size.
IMAGE_TOKENS = 800


# ── Context budgeting ─────────────────────────────────────────────────────────
#
# Engine-agnostic on purpose. Backends disagree about oversized prompts —
# some return a 400 the engine can recover from, others accept the request,
# process it, generate nothing and never write to the connection — so the
# only reliable place to respect the context window is before the request
# leaves. CONTEXT_LENGTH must therefore match what the backend actually
# serves; claiming more than it does is what produces the silent-hang case.

def estimate_tokens(text: str) -> int:
    """Rough token count: ~4 characters per token. Deliberately crude — it
    only has to be good enough to keep the prompt off the context ceiling,
    and it errs high on code and non-Latin scripts, which is the safe way to
    be wrong."""
    return len(text) // 4


def _estimate_tool_tokens(tools: list[Callable] | None) -> int:
    """Tool definitions are part of the prompt too, and with a dozen tools
    they're far from free."""
    if not tools:
        return 0

    total = 0
    for tool in tools:
        schema = getattr(tool, "__tool_json_schema__", None)
        if schema:
            total += estimate_tokens(json.dumps(schema))
        else:
            doc = inspect.getdoc(tool) or ""
            total += estimate_tokens(getattr(tool, "__name__", "") + doc)
            total += 60  # the parameter schema this gets rendered into
    return total


def _estimate_message_tokens(message: ChatMessage) -> int:
    return estimate_tokens(message.content) + IMAGE_TOKENS * len(message.images) + 4


def fit_messages_to_context(
    *,
    system_prompt: str,
    messages: list[ChatMessage],
    tools: list[Callable] | None,
    context_length: int,
    reserve: int = RESPONSE_RESERVE_TOKENS,
) -> list[ChatMessage]:
    """Drop the oldest context messages until the prompt fits the window.

    The system prompt, the tool definitions and the final message (the actual
    request being answered) are never dropped — if those alone don't fit,
    there's nothing useful left to trim and the request goes out as-is rather
    than being silently gutted.
    """
    if not messages:
        return messages

    overhead = estimate_tokens(system_prompt) + _estimate_tool_tokens(tools) + reserve
    budget = context_length - overhead

    # The newest message is the request itself; keep it whatever it costs.
    kept: list[ChatMessage] = [messages[-1]]
    used = _estimate_message_tokens(messages[-1])

    for message in reversed(messages[:-1]):
        cost = _estimate_message_tokens(message)
        if used + cost > budget:
            break
        kept.append(message)
        used += cost

    kept.reverse()

    if len(kept) < len(messages):
        log.info(
            f"Context budget: kept {len(kept)}/{len(messages)} messages "
            f"(~{used + overhead} of {context_length} tok est)"
        )
    return kept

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
    target: discord.Interaction | discord.Message,
    system_prompt: str,
    messages: list[ChatMessage],
    force_model: str | None = None,
    response_format: dict | None = None,
    extra_info: str = "",
    header: str = "",
    tools: list[Callable] | None = None,
    show_tools: bool = False,
    # None leaves the model's own reasoning behaviour alone; False asks the
    # backend to skip the reasoning pass, which is a real latency/token saving
    # where the model supports it. Distinct from show_thinking below, which
    # only decides whether the trace is *displayed* once produced.
    enable_thinking: bool | None = None,
    # Off unless a caller asks for it: a reasoning trace is an inspection
    # tool, and hanging a thread off every reply is noise for everyone who
    # didn't want to read how the answer was reached. /ask show_thinking:true
    # turns it on per request.
    show_thinking: bool = False,
    # Hooks for customization
    on_update_callback: Optional[Callable[[str, str, str, Optional[discord.Message]], Awaitable[Optional[discord.Message]]]] = None,
    on_finalize_callback: Optional[Callable[[str, str, bool, int, float, str, Optional[discord.Message], Optional[list[dict]]], Awaitable[None]]] = None,
) -> None:
    """
    Centralized lifecycle for an LLM request.
    Handles ActiveOp registration, typing indicators, queuing, and streaming.
    """
    from bananabot.helpers import (
        get_environment_context,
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
    )
    from bananabot.live_view import CHUNK_LIMIT, LiveView

    is_interaction = isinstance(target, discord.Interaction)
    channel_id = target.channel_id if is_interaction else target.channel.id
    requester_id = target.user.id if is_interaction else target.author.id
    requester_name = target.user.display_name if is_interaction else target.author.display_name
    channel = target.channel

    # Nothing is loaded on startup; the first request picks something rather
    # than making the channel wait on an admin.
    from bananabot.model_state import get_active_model, set_active_model
    effective_model = force_model or get_active_model()

    if not effective_model:
        # DEFAULT_MODEL wins when it's set: it's an explicit statement of what
        # to answer with before anyone has run /admin load, so it shouldn't
        # lose to whatever the backend happens to volunteer. Failing that, the
        # engine picks — which model is already resident, if it can tell, and
        # otherwise the first one it serves. Cache the result so we don't
        # re-query on every request.
        from bananabot.engines import engine
        effective_model = config.default_model or await engine.default_model(bot.client)
        if effective_model:
            set_active_model(effective_model)
            log.info(f"No active model tracked; adopted '{effective_model}'.")

    if not effective_model:
        # Only reachable when the backend serves nothing at all — every engine
        # names its first model otherwise.
        no_model_msg = (
            "⚠️ The inference backend isn't serving any models. Ask an admin to "
            "check it, or to run `/admin load`."
        )
        if is_interaction:
            await target.followup.send(no_model_msg, ephemeral=True)
        else:
            await send_private_error(bot, requester_id, no_model_msg, fallback=target)
        return
    force_model = effective_model

    # Inject environment context into the system prompt
    env_context = get_environment_context(target)
    active_sys_prompt = system_prompt + env_context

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

    async def _send_first(content: str, files: list[discord.File] | None = None) -> discord.Message:
        if is_interaction:
            kwargs: dict = {"content": content}
            if files:
                kwargs["attachments"] = files
            await target.edit_original_response(**kwargs)
            return await target.original_response()
        return await target.reply(content, files=files or None)

    async def _send_next(content: str, files: list[discord.File] | None = None) -> discord.Message:
        if is_interaction:
            kwargs: dict = {"content": content, "wait": True}
            if files:
                kwargs["files"] = files
            return await target.followup.send(**kwargs)
        return await target.channel.send(content, files=files or None)

    # The plain-text default reply path renders through a LiveView; cogs that
    # pass their own on_update_callback (embed-based: tldr/translate/reactions)
    # do their own rendering and never build one.
    live: LiveView | None = None
    if on_update_callback is None:
        live = LiveView(
            send_first=_send_first,
            send_next=_send_next,
            status_line=lambda: thinking_status(thinking_act),
            squeeze_threshold=config.squeeze_code_chars,
            header=header,
        )

    async def _notify_cancelled() -> None:
        """Mark the cancellation at the end of what was generated, without
        costing an extra public message. Covers all three ways a live message
        gets tracked across the codebase: the default LiveView pages, a custom
        on_update_callback's own tracked message, and cogs like tldr/translate
        that track neither and only ever call edit_original_response() — those
        get an ephemeral notice, since only the requester needs to know."""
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
        nonlocal sent_message, typing_task
        if typing_task is None:
            typing_task = asyncio.create_task(_keep_typing(channel))

        # A tool-call summary names the tool and the arguments it was called
        # with — inspection output, and show_tools is the switch for that.
        # Dropped rather than rendered as anything else: the typing indicator
        # started above covers the gap while a tool runs, so there's nothing
        # for a placeholder to save the user from. @mentions never set
        # show_tools, so a ping's reply stays free of tool chatter entirely.
        if state == "tool_call" and not show_tools:
            return

        async with send_lock:
            # Custom callbacks (embed-based cogs) get "animation"/"tool_call"
            # too, same as the plain-text default — they already receive
            # `state` and can render their own indicator. `partial` is the
            # reasoning text while state == "animation", and the one-line tool
            # call summary while state == "tool_call" — which, per the
            # downgrade above, only arrives when the caller asked for tools
            # to be shown.
            if on_update_callback:
                sent_message = await on_update_callback(partial, model, state, sent_message)
            elif live is not None:
                if state == "animation":
                    await live.animation()
                elif state == "tool_call":
                    await live.tool_call(partial)
                else:
                    await live.feed(partial)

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

            reply, model, used_vision, tokens, tps, reasoning, tool_events = await generate_response(
                client=bot.client,
                system_prompt=active_sys_prompt,
                messages=messages,
                username=requester_name,
                force_model=force_model,
                on_update=wrapped_on_update,
                channel_id=channel_id,
                response_format=response_format,
                tools=tools,
                enable_thinking=enable_thinking,
            )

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

            # Strip the reasoning trace out entirely when thinking display is
            # disabled — only tool calls/results remain in the trace.
            # Note this is display only: the model still *generated* those
            # tokens and still paid for them. See engines' reasoning controls
            # for suppressing the reasoning pass itself.
            display_events = tool_events if show_thinking else [
                e for e in tool_events if e.get("type") != "thinking"
            ]
            has_thinking = any(e.get("type") == "thinking" for e in display_events)

            # Thinking (when enabled) always goes to a thread, and any tool
            # calls join it there too so the trace reads in the order it
            # happened. Without a guild (e.g. DMs) threads aren't possible,
            # so tool calls fall back to inline display if show_tools was asked.
            should_thread = bool(guild) and bool(display_events) and (show_tools or has_thinking)

            # The live view already showed a one-line summary per tool call as
            # it fired; this inline block is the fallback that additionally
            # carries the tool *results* when they can't go to a thread.
            extra_blocks: list[str] = []
            if show_tools and not should_thread:
                formatted_tools = format_tool_events(display_events)
                if formatted_tools.strip():
                    extra_blocks = split_message(formatted_tools.strip(), CHUNK_LIMIT)

            footer = get_message_footer(model, used_vision, extra_info, tokens, tps, reasoning, tool_events)

            async with send_lock:
                sent_messages = await live.finalize(footer=footer, extra_blocks=extra_blocks) if live else []

            main_sent = sent_messages[0] if sent_messages else None

            # Create a thread with the reasoning + tool-call trace, in order
            if should_thread and main_sent:
                try:
                    thread_name = "💭 Thinking" if has_thinking else "🔧 Tool Execution Logs"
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
        if is_abort_error(err) and op and op.aborted_by_id:
            await _notify_cancelled()
            await send_cancellation_dms(bot, op, channel)
        else:
            log.error(f"Error in managed request: {err}")
            if live is not None:
                # Leave whatever streamed successfully on screen as final
                # content rather than frozen mid-animation.
                try:
                    async with send_lock:
                        await live.close()
                except Exception:
                    pass
            error_text = lms_error_msg(err)
            try:
                if is_interaction:
                    await target.followup.send(error_text, ephemeral=True)
                else:
                    await send_private_error(bot, requester_id, error_text, fallback=target)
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


def pick_model(prompt: str, has_images: bool = False) -> Optional[str]:
    """Return the currently admin-loaded model, or None if nothing is loaded.
    Falls back to another loaded vision model if the active one can't see."""
    from bananabot.model_state import get_active_model, get_vision_capable_models

    active = get_active_model()
    if not active:
        return None

    if not has_images:
        return active

    vision_capable_models = get_vision_capable_models()
    if active in vision_capable_models:
        return active

    if vision_capable_models:
        substitute = sorted(vision_capable_models)[0]
        log.info(f"'{active}' can't see images; using '{substitute}' for this request.")
        return substitute

    # Nothing is known to handle images. Send them to the active model anyway
    # — refusing would be worse, and plenty of backends simply can't report
    # the capability — but say so, because a model that silently ignores the
    # attachment looks like the bot losing the picture.
    log.warning(
        f"Sending images to '{active}', which is not known to be vision-capable. "
        "If it can't see them, add it to VISION_MODELS."
    )
    return active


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


# Global registry (module-level, single-process)
active_ops: dict[int, ActiveOp] = {}


# ── Message type ──────────────────────────────────────────────────────────────

@dataclass
class ChatMessage:
    role: str  # "user" | "assistant" | "system"
    content: str
    images: list[str] = field(default_factory=list)  # base64-encoded images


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
    force_model: str | None = None,
    on_update: Callable[[str, str, str], Awaitable[None]] | None = None,
    channel_id: int | None = None,
    response_format: dict | None = None,
    tools: list[Callable] | None = None,
    enable_thinking: bool | None = None,
) -> tuple[str, str, bool, int, float, str, list[dict]]:
    """
    Stream a chat completion from the active inference engine.

    Returns (reply_text, model_used, used_vision, token_count, tokens_per_second, reasoning, tool_events).
    `on_update(accumulated_text, model, state)` is called with state being
    'animation', 'tool_call' or 'writing'.
    """
    from bananabot.engines import engine

    return await engine.generate_response(
        client=client,
        system_prompt=system_prompt,
        messages=messages,
        username=username,
        force_model=force_model,
        on_update=on_update,
        channel_id=channel_id,
        response_format=response_format,
        tools=tools,
        enable_thinking=enable_thinking,
    )
