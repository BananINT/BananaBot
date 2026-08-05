"""
lms.py — Request orchestration, independent of which inference engine is active.

Responsibilities:
  - Queue/serialize requests (global + per-channel) via LmsRequestManager
  - Own the ActiveOp registry so streams/tasks can be cancelled or inspected
  - Drive the Discord-facing lifecycle of a request (typing, live edits, footers)
  - Dispatch actual generation/model-listing to `bananabot.engines.engine`

No engine-specific code (LM Studio SDK calls, OpenAI SDK calls) lives here —
see engines.py, lms_engine.py, and openai_client.py for that.
"""
from __future__ import annotations

import asyncio
import io
import time
from dataclasses import dataclass, field
from typing import Any, Awaitable, Callable, Optional

import discord

from bananabot.config import config
from bananabot.log import get_logger

from collections import defaultdict

log = get_logger(__name__)

# ── Concurrency & Queuing ─────────────────────────────────────────────────────

class LmsRequestManager:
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
        return LmsRequestContext(self, channel_id)


class LmsRequestContext:
    def __init__(self, manager: LmsRequestManager, channel_id: int):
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


# Global singleton inside the LMS module
lms_request_manager = LmsRequestManager()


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
    messages: list[LmsMessage],
    force_model: str | None = None,
    response_format: dict | None = None,
    extra_info: str = "",
    tools: list[Callable] | None = None,
    show_tools: bool = False,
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
        extract_oversized_code_blocks,
    )

    is_interaction = isinstance(target, discord.Interaction)
    channel_id = target.channel_id if is_interaction else target.channel.id
    requester_id = target.user.id if is_interaction else target.author.id
    requester_name = target.user.display_name if is_interaction else target.author.display_name
    channel = target.channel

    # No model is loaded automatically — refuse rather than silently trigger a JIT load.
    from bananabot.model_state import get_active_model, set_active_model
    effective_model = force_model or get_active_model()

    if not effective_model and config.inference_engine == "openai":
        # OpenAI-compatible backends (e.g. llama-server) don't have a real
        # "no model loaded" state — /v1/models reports whatever is already
        # loaded first, and if nothing is loaded, the first one listed is as
        # good a default as any. Cache it so we don't re-query every request.
        from bananabot.engines import engine
        available = await engine.list_available_models(bot.client)
        if available:
            effective_model = available[0]
            set_active_model(effective_model)
            log.info(f"No active model tracked; picked '{effective_model}' from the backend's model list.")

    if not effective_model:
        no_model_msg = "⚠️ No model is currently loaded. Ask an admin to run `/admin load`."
        if is_interaction:
            await target.followup.send(no_model_msg, ephemeral=True)
        else:
            await send_private_error(bot, requester_id, no_model_msg, fallback=target)
        return
    force_model = effective_model

    # Inject environment context into the system prompt
    env_context = get_environment_context(target)
    active_sys_prompt = system_prompt + env_context

    # 1. Setup typing management
    op: ActiveOp | None = None
    # For interactions, we rely on the native "thinking" bubble.
    # For messages (pings/reactions), we start typing immediately since there is no other feedback.
    typing_task: Optional[asyncio.Task] = None
    if not is_interaction:
        typing_task = asyncio.create_task(_keep_typing(channel))

    sent_message: discord.Message | None = None
    send_lock = asyncio.Lock()

    # Messages created for the plain-text default reply, in order. Once a
    # message's chunk is "full" (would exceed Discord's 2000-char cap), it's
    # locked in and a new message is appended instead of endlessly truncating
    # the same edit — otherwise a long generation just displays a frozen
    # first-N-chars prefix until the whole reply dumps out at finalize time.
    sent_messages: list[discord.Message] = []
    committed_len = 0
    CHUNK_LIMIT = 1900
    # Whether a ``` code fence is still open at `committed_len` — tracked
    # across pagination splits the same way split_message() tracks it
    # within a single call, but incrementally, since here each chunk is
    # locked in (sent to Discord) as soon as it's committed rather than
    # all being sliced from the final text at once.
    in_code_block = False

    async def _edit_or_create_last(text: str, files: list[discord.File] | None = None) -> None:
        nonlocal typing_task
        if typing_task is None:
            typing_task = asyncio.create_task(_keep_typing(channel))
        if not sent_messages:
            if is_interaction:
                kwargs: dict = {"content": text}
                if files:
                    kwargs["attachments"] = files
                await target.edit_original_response(**kwargs)
                sent_messages.append(await target.original_response())
            else:
                sent_messages.append(await target.reply(text, files=files or None))
        else:
            kwargs: dict = {"content": text}
            if files:
                # attachments defaults to a MISSING sentinel (leave unchanged);
                # only pass it explicitly when there's something to add, since
                # attachments=None/[] would clear whatever's already there.
                kwargs["attachments"] = files
            await sent_messages[-1].edit(**kwargs)

    async def _append_new_message(text: str, files: list[discord.File] | None = None) -> None:
        if is_interaction:
            kwargs: dict = {"content": text, "wait": True}
            if files:
                kwargs["files"] = files
            sent_messages.append(await target.followup.send(**kwargs))
        else:
            sent_messages.append(await target.channel.send(text, files=files or None))

    async def _mark_cancelled_message() -> None:
        """Replace the frozen thinking/acting/partial-reply status on the
        last live message with a visible cancellation marker, instead of
        leaving it stuck exactly where /ftg caught it (possibly one of
        several paginated messages). Covers all three ways a live message
        gets tracked across the codebase: the default plain-text pagination
        list (`sent_messages`), a custom on_update_callback's own tracked
        message (`sent_message` — e.g. cogs/reactions.py, which may be plain
        content or an embed), and cogs like tldr/translate that never track
        either and only ever call target.edit_original_response() directly."""
        marker = "🗑️ *Cancelled.*"
        try:
            async with send_lock:
                if sent_messages:
                    last = sent_messages[-1]
                    full_marker = f"\n\n{marker}"
                    current = last.content or ""
                    if len(current) + len(full_marker) > 2000:
                        current = current[: 2000 - len(full_marker)]
                    await last.edit(content=current + full_marker)
                elif sent_message is not None:
                    full_marker = f"\n\n{marker}"
                    current = sent_message.content or ""
                    if len(current) + len(full_marker) > 2000:
                        current = current[: 2000 - len(full_marker)]
                    await sent_message.edit(content=current + full_marker)
                elif is_interaction:
                    # Nothing tracked locally (tldr/translate): the only
                    # live handle is the interaction's own response, and its
                    # embed shape is cog-specific — adding plain `content`
                    # alongside it (embeds are left untouched when omitted)
                    # is the only generic way to surface this.
                    await target.edit_original_response(content=marker)
        except Exception:
            pass

    async def _commit_stream(stream_text: str, open_unit_start: int | None) -> None:
        """Shared pagination/fence-bookkeeping for the live "writing" view.
        `stream_text` is either the raw growing reply (below squeeze_trigger_chars)
        or a squeeze-mode preview built by build_preview_text — either way it's
        treated as monotonically growing except possibly at `open_unit_start`,
        the offset of the not-yet-closed unit's rendering (None outside squeeze
        mode, or once every unit has closed). The commit loop is clamped to
        never slice into that open span: its rendering (raw vs squeezed) isn't
        final yet, so locking part of it into an already-sent message before
        it's known final would desync `committed_len` from future recomputations
        of the preview text once the unit's size crosses the squeeze threshold."""
        nonlocal committed_len, in_code_block
        if not stream_text.strip():
            return
        remaining = stream_text[committed_len:]
        while True:
            limit = CHUNK_LIMIT
            if open_unit_start is not None:
                limit = min(CHUNK_LIMIT, open_unit_start - committed_len)
            if limit <= 0 or len(remaining) <= limit:
                break
            split_at = remaining.rfind("\n", 0, limit)
            if split_at <= 0:
                split_at = limit
            chunk = remaining[:split_at]
            # Reopen whatever fence was still open when the *previous*
            # chunk got locked in, and — if this chunk itself leaves
            # one open — close it visually so this message doesn't
            # bleed its code formatting into the rest of the reply.
            was_open = in_code_block
            if chunk.count("```") % 2 != 0:
                in_code_block = not in_code_block
            display = chunk
            if was_open:
                display = "```\n" + display
            if in_code_block:
                display = display + "\n```"
            await _edit_or_create_last(display)
            committed_len += split_at
            remaining = stream_text[committed_len:]
            await _append_new_message("...")
        from bananabot.helpers import thinking_status
        tail = f"```\n{remaining}" if in_code_block else remaining
        await _edit_or_create_last(f"{tail}\n\n{thinking_status()}")

    async def default_on_update(partial: str, model: str, state: str) -> None:
        from bananabot.helpers import thinking_status, build_preview_text

        async with send_lock:
            if state == "thinking":
                await _edit_or_create_last(thinking_status())
            elif state == "acting":
                await _edit_or_create_last("...")
            elif len(partial) <= config.squeeze_trigger_chars:
                await _commit_stream(partial, None)
            else:
                # Long reply — squeeze into a compact preview instead of
                # streaming raw growing text, to keep this from spamming
                # the channel across several paginated messages.
                preview_text, open_start = build_preview_text(partial, config.squeeze_unit_chars)
                await _commit_stream(preview_text, open_start)

    # Wrap the update callback to handle sent_message and typing
    async def wrapped_on_update(partial: str, model: str, state: str) -> None:
        nonlocal sent_message, typing_task
        if typing_task is None:
            typing_task = asyncio.create_task(_keep_typing(channel))

        # Custom callbacks (embed-based cogs) get "thinking"/"acting" too,
        # same as the plain-text default — they already receive `state` and
        # can render their own indicator. `partial` is `reasoning` (not the
        # reply-so-far) while state == "thinking", same as the default path.
        if on_update_callback:
            sent_message = await on_update_callback(partial, model, state, sent_message)
        else:
            await default_on_update(partial, model, state)

    try:
        # 3. Process with Global Queue
        async with lms_request_manager.get_context(channel_id):
            # 1. Register ActiveOp INSIDE the lock to prevent races
            op = ActiveOp(
                requester_id=requester_id,
                requester_name=requester_name,
                task=asyncio.current_task(),
            )
            active_ops[channel_id] = op

            # If we were in native thinking state, we can optionally update to "... thinking"
            # now or wait for the model to signal it. We'll wait for generate_response.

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
            )

        # 5. Finalize
        if on_finalize_callback:
            await on_finalize_callback(reply, model, used_vision, tokens, tps, reasoning, sent_message, tool_events)
        else:
            guild = target.guild if is_interaction else target.guild

            # Strip the reasoning trace out entirely when thinking display is
            # disabled — only tool calls/results remain in the trace.
            display_events = tool_events if config.show_thinking else [
                e for e in tool_events if e.get("type") != "thinking"
            ]
            has_thinking = any(e.get("type") == "thinking" for e in display_events)

            # Thinking (when enabled) always goes to a thread, and any tool
            # calls join it there too so the trace reads in the order it
            # happened. Without a guild (e.g. DMs) threads aren't possible,
            # so tool calls fall back to inline display if show_tools was asked.
            should_thread = bool(guild) and bool(display_events) and (show_tools or has_thinking)

            # Message body only (tools go to thread if should_thread)
            formatted_tools = ""
            if show_tools and not should_thread:
                formatted_tools = format_tool_events(display_events)

            footer = get_message_footer(model, used_vision, extra_info, tokens, tps, reasoning, tool_events)

            async with send_lock:
                if len(reply) <= config.squeeze_trigger_chars:
                    # Squeeze mode never engaged for this reply — existing
                    # tail-only path, unchanged. Only the tail that wasn't
                    # already committed to earlier messages during streaming
                    # needs to land in the (still-live) last message; anything
                    # before `committed_len` is already final on Discord.
                    remaining = reply[committed_len:]
                    if in_code_block:
                        # A fence was left open in an earlier committed chunk —
                        # reopen it here so this tail renders as code again;
                        # split_message() below will pick up on it (it just
                        # counts ``` occurrences) and close/reopen correctly
                        # across any further splits.
                        remaining = f"```\n{remaining}"
                    tail_text = remaining + footer
                    if formatted_tools:
                        # Ideally this leads the whole reply, but once streaming
                        # has already committed earlier chunks (committed_len > 0)
                        # there's no way to retroactively prepend it there — so
                        # it rides with the tail instead of being silently dropped.
                        tail_text = formatted_tools + tail_text

                    if len(tail_text) <= 2000:
                        await _edit_or_create_last(tail_text)
                    else:
                        chunks = split_message(tail_text, 1950)
                        await _edit_or_create_last(chunks[0])
                        for chunk in chunks[1:]:
                            await _append_new_message(chunk)
                else:
                    # Squeeze mode was active at some point — earlier
                    # committed messages may still show squeezed one-liners.
                    # Reveal everything in full now (except oversized code
                    # blocks, saved as file attachments), overwriting every
                    # live message rather than trusting committed_len/prior
                    # content as authoritative.
                    reply_with_refs, extracted_files = extract_oversized_code_blocks(
                        reply, config.squeeze_file_chars
                    )
                    # This branch rewrites every message anyway, so unlike
                    # the tail-only path above, formatted_tools can always
                    # lead the whole reply here.
                    full_text = formatted_tools + reply_with_refs + footer
                    chunks = split_message(full_text, 1950)

                    files_by_chunk: dict[int, list[discord.File]] = {}
                    for filename, content in extracted_files:
                        marker = f"`{filename}`"
                        for idx, chunk_text in enumerate(chunks):
                            if marker in chunk_text:
                                files_by_chunk.setdefault(idx, []).append(
                                    discord.File(io.BytesIO(content.encode("utf-8")), filename=filename)
                                )
                                break

                    original_count = len(sent_messages)
                    for idx, chunk_text in enumerate(chunks):
                        chunk_files = files_by_chunk.get(idx)
                        if idx < original_count:
                            kwargs: dict = {"content": chunk_text}
                            if chunk_files:
                                kwargs["attachments"] = chunk_files
                            await sent_messages[idx].edit(**kwargs)
                        else:
                            await _append_new_message(chunk_text, files=chunk_files)

                    # Full reveal needed fewer messages than were live during
                    # squeezing (uncommon, but possible with heavy file
                    # extraction) — placeholder the surplus rather than
                    # leaving stale squeezed text behind.
                    for idx in range(len(chunks), original_count):
                        try:
                            await sent_messages[idx].edit(content="*(content merged above)*")
                        except Exception:
                            pass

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
        # frozen on their last thinking/acting/partial-reply state forever.
        if op and op.aborted_by_id:
            await _mark_cancelled_message()
            await send_cancellation_dms(bot, op, channel)
        raise
    except Exception as err:
        if is_abort_error(err) and op and op.aborted_by_id:
            await _mark_cancelled_message()
            await send_cancellation_dms(bot, op, channel)
        else:
            log.error(f"Error in managed request: {err}")
            error_text = lms_error_msg(err)
            try:
                if is_interaction:
                    await target.followup.send(error_text, ephemeral=True)
                else:
                    await send_private_error(bot, requester_id, error_text, fallback=target)
            except Exception:
                pass
    finally:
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

    vision_capable_models = get_vision_capable_models()
    if has_images and active not in vision_capable_models and vision_capable_models:
        return sorted(vision_capable_models)[0]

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
class LmsMessage:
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
    messages: list[LmsMessage],
    username: str,
    force_model: str | None = None,
    on_update: Callable[[str, str, str], Awaitable[None]] | None = None,
    channel_id: int | None = None,
    response_format: dict | None = None,
    tools: list[Callable] | None = None,
) -> tuple[str, str, bool, int, float, str, list[dict]]:
    """
    Stream a chat completion from the active inference engine.

    Returns (reply_text, model_used, used_vision, token_count, tokens_per_second, reasoning, tool_events).
    `on_update(accumulated_text, model, state)` is called with state being 'thinking' or 'writing'.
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
    )
