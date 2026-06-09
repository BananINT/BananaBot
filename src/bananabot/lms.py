"""
lms.py — Async LM Studio client wrapper.

Responsibilities:
  - Connect to LM Studio via the official async SDK (lmstudio.AsyncClient)
  - Enumerate loaded models
  - Route requests to fast vs. smart model automatically
  - Stream responses with live chunk callbacks and timeout enforcement
  - Expose a cancel handle per-request via AsyncPredictionStream.cancel()
"""
from __future__ import annotations

import asyncio
import base64
import io
import re
import time
from dataclasses import dataclass, field
from typing import Awaitable, Callable, Optional

import discord
import lmstudio as lms
from lmstudio import Chat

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
        split_message,
        format_tool_events,
    )

    is_interaction = isinstance(target, discord.Interaction)
    channel_id = target.channel_id if is_interaction else target.channel.id
    requester_id = target.user.id if is_interaction else target.author.id
    requester_name = target.user.display_name if is_interaction else target.author.display_name
    channel = target.channel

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

    async def default_on_update(partial: str, model: str, state: str) -> None:
        nonlocal sent_message, typing_task
        if not partial.strip() or state == "thinking":
            return
        
        # Start typing if it hasn't started yet (e.g. for interactions)
        if typing_task is None:
            typing_task = asyncio.create_task(_keep_typing(channel))

        text = partial[:1950]

        async with send_lock:
            if is_interaction:
                await target.edit_original_response(content=text)
            else:
                if sent_message is None:
                    sent_message = await target.reply(text)
                else:
                    await sent_message.edit(content=text)

    # Wrap the update callback to handle sent_message and typing
    async def wrapped_on_update(partial: str, model: str, state: str) -> None:
        nonlocal sent_message, typing_task
        if state == "writing" and typing_task is None:
            typing_task = asyncio.create_task(_keep_typing(channel))

        if state == "thinking":
            return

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
                client=bot.lms_client,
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
            # If show_tools is True and we're in a guild, we put tools in a thread
            guild = target.guild if is_interaction else target.guild
            should_thread = show_tools and guild and tool_events
            
            # Message body only (tools go to thread if should_thread)
            formatted_tools = ""
            if show_tools and not should_thread:
                formatted_tools = format_tool_events(tool_events)
                
            full_reply = formatted_tools + reply + get_message_footer(model, used_vision, extra_info, tokens, tps)
            
            main_sent = None
            if is_interaction:
                if len(full_reply) <= 2000:
                    await target.edit_original_response(content=full_reply)
                    main_sent = await target.original_response()
                else:
                    chunks = split_message(formatted_tools + reply, 1950)
                    chunks[-1] += get_message_footer(model, used_vision, extra_info, tokens, tps)
                    await target.edit_original_response(content=chunks[0])
                    main_sent = await target.original_response()
                    for chunk in chunks[1:]:
                        await target.followup.send(content=chunk)
            else:
                if len(full_reply) <= 2000:
                    if sent_message:
                        await sent_message.edit(content=full_reply)
                        main_sent = sent_message
                    else:
                        main_sent = await target.reply(full_reply)
                else:
                    chunks = split_message(formatted_tools + reply, 1950)
                    chunks[-1] += get_message_footer(model, used_vision, extra_info, tokens, tps)
                    if sent_message:
                        await sent_message.edit(content=chunks[0])
                        main_sent = sent_message
                    else:
                        main_sent = await target.reply(chunks[0])
                    for chunk in chunks[1:]:
                        await target.channel.send(chunk)

            # Create thread for tool logs if requested
            if should_thread and main_sent:
                try:
                    thread = await main_sent.create_thread(
                        name="🔧 Tool Execution Logs",
                        auto_archive_duration=60
                    )
                    logs = format_tool_events(tool_events)
                    # Send logs in chunks if needed
                    for chunk in split_message(logs, 2000):
                        await thread.send(content=chunk)
                except Exception as e:
                    log.warning(f"Failed to create tool log thread: {e}")

    except Exception as err:
        if is_abort_error(err) and op and op.aborted_by_id:
            await send_cancellation_dms(bot, op, channel)
        else:
            log.error(f"Error in managed request: {err}")
            error_text = lms_error_msg(err)
            try:
                if is_interaction:
                    await target.followup.send(error_text, ephemeral=True)
                else:
                    await target.reply(error_text)
            except Exception:
                pass
    finally:
        active_ops.pop(channel_id, None)
        if typing_task:
            typing_task.cancel()


# Track loaded models capable of vision
vision_capable_models: set[str] = set()

# ── Complexity heuristics (Language Agnostic) ────────────────────────────────

def _is_complex(prompt: str, has_images: bool = False) -> bool:
    """
    Determine if a prompt is complex based on structural signals.
    Works across languages by looking for formatting and punctuation patterns.
    """
    # 0. Vision intent (if images exist in context, and user refers to them)
    if has_images and re.search(r"\b(look|see|describe|image|picture|photo|this|that|view|analyze|analyse|what is)\b", prompt, re.I):
        return True

    # 1. Code block detection (High signal for technical/coding queries)
    if "```" in prompt:
        return True

    # 2. List/Structure detection (Instructions or structured data)
    # Looks for lines starting with bullets or numbers
    if re.search(r"(?m)^\s*[-*•\d+[.)]]\s+", prompt):
        return True

    # 3. Multi-question detection (Interrogative depth)
    if prompt.count("?") >= 2:
        return True

    # 4. Verticality (Many lines usually mean structured input)
    if prompt.count("\n") >= 4:
        return True

    # 5. Symbol density (Technical/Math markers)
    # If more than 4% of the text is technical symbols, it's likely complex
    technical_symbols = re.findall(r"[{}<>=\[\]/+*^|]", prompt)
    if len(prompt) > 20 and (len(technical_symbols) / len(prompt)) > 0.04:
        return True

    # 6. Length and sentence count fallback
    if len(prompt) > 300:
        return True
    if len(re.findall(r"[.!?]\s", prompt)) > 3:
        return True

    return False


def pick_model(prompt: str, has_images: bool = False) -> str:
    """Return the model identifier best suited for this request."""
    if has_images:
        # 1. Check configured models first
        if config.smart_model in vision_capable_models:
            return config.smart_model
        if config.fast_model in vision_capable_models:
            return config.fast_model

        # 2. If configured models aren't vision-capable, find ANY available vision model
        if vision_capable_models:
            all_vision = sorted(list(vision_capable_models))
            return all_vision[0]

        return config.smart_model or config.fast_model or ""

    if not config.fast_model:
        return config.smart_model or ""
    if not config.smart_model:
        return config.fast_model

    if _is_complex(prompt, has_images):
        return config.smart_model

    return config.fast_model


# ── Active operations registry ────────────────────────────────────────────────
# Maps channel_id → ActiveOp

@dataclass
class ActiveOp:
    stream: "lms.async_api.AsyncPredictionStream | None" = None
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


# ── Utility: list loaded LLM model IDs ───────────────────────────────────────

async def refresh_model_capabilities(client: Optional[lms.AsyncClient] = None) -> None:
    """Query LM Studio to detect which models support vision."""
    global vision_capable_models
    try:
        if client:
            models = await client.llm.list_downloaded()
        else:
            async with lms.AsyncClient(api_host=config.lms_host) as c:
                models = await c.llm.list_downloaded()
        
        new_vision_capable = set()
        for m in models:
            if getattr(m, "vision", False):
                # Prioritize identifier (model_key) for SDK inference calls
                mid = getattr(m, "identifier", getattr(m, "model_key", getattr(m, "path", "")))
                if mid:
                    new_vision_capable.add(mid)
        vision_capable_models = new_vision_capable
        log.info(f"Refreshed vision models. Vision capable: {list(vision_capable_models)}")
    except Exception as exc:
        log.warning(f"Could not refresh model capabilities: {exc}")


async def list_available_models(client: Optional[lms.AsyncClient] = None) -> list[str]:
    """Return identifiers of all LLM models downloaded in LM Studio."""
    try:
        if client:
            models = await client.llm.list_downloaded()
        else:
            async with lms.AsyncClient(api_host=config.lms_host) as c:
                models = await c.llm.list_downloaded()
        
        identifiers = []
        new_vision_capable = set()
        for m in models:
            # Prioritize identifier (model_key) for SDK inference calls
            mid = getattr(m, "identifier", getattr(m, "model_key", getattr(m, "path", "")))
            if mid:
                identifiers.append(mid)
                if getattr(m, "vision", False):
                    new_vision_capable.add(mid)
        
        global vision_capable_models
        vision_capable_models = new_vision_capable
        return identifiers
    except Exception as exc:
        log.error(f"Could not list available models: {exc}")
        return []


async def list_loaded_models(client: Optional[lms.AsyncClient] = None) -> list[str]:
    """Return identifiers of LLM models currently loaded in LM Studio."""
    try:
        if client:
            models = await client.llm.list_loaded()
        else:
            async with lms.AsyncClient(api_host=config.lms_host) as c:
                models = await c.llm.list_loaded()
        return [m.identifier for m in models]
    except Exception as exc:
        log.error(f"Could not list loaded models: {exc}")
        return []


# ── Core generation function ──────────────────────────────────────────────────

async def generate_response(
    *,
    client: lms.AsyncClient,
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
    Stream a chat completion from LM Studio.

    Returns (reply_text, model_used, used_vision, token_count, tokens_per_second, reasoning, tool_events).
    `on_update(accumulated_text, model, state)` is called with state being 'thinking' or 'writing'.
    """
    # Determine prompt text for routing
    prompt_text = next(
        (m.content for m in reversed(messages) if m.role == "user"),
        "",
    )
    has_images = any(m.images for m in messages)

    model_id = force_model or pick_model(prompt_text, has_images)

    max_attempts = 3
    backoff = 1.0

    for attempt in range(1, max_attempts + 1):
        reply = ""
        reasoning = ""
        start_time = time.monotonic()
        last_update_time = time.monotonic()
        used_vision = False
        tool_events = [] # List of { "type": "call"|"result", "id": str, ... }

        try:
            # Merge consecutive messages of the same role
            merged_messages: list[LmsMessage] = []
            for m in messages:
                if merged_messages and merged_messages[-1].role == m.role:
                    merged_messages[-1].content += f"\n\n{m.content}"
                    merged_messages[-1].images.extend(m.images)
                else:
                    merged_messages.append(m)

            # Build a Chat object for the SDK
            chat = Chat(system_prompt)

            for m in merged_messages:
                if m.role == "user":
                    if m.images:
                        file_handles = []
                        for b64 in m.images:
                            img_bytes = base64.b64decode(b64)
                            file_handle = await client.prepare_image(io.BytesIO(img_bytes))
                            file_handles.append(file_handle)
                        chat.add_user_message(m.content, images=file_handles)
                        used_vision = True
                    else:
                        chat.add_user_message(m.content)
                elif m.role == "assistant":
                    chat.add_assistant_response(m.content)

            model_handle = await client.llm.model(model_id)

            token_count = 0
            state = "writing"
            reply = ""
            reasoning = ""
            start_time = time.monotonic()
            last_update_time = time.monotonic()

            if tools:
                # Use act() with a queue to bridge callbacks to our streaming loop
                queue = asyncio.Queue()

                def on_fragment(fragment, round_idx):
                    queue.put_nowait(fragment)
                
                def on_msg(msg):
                    # Capture tool calls and results
                    try:
                        role = getattr(msg, "role", None)
                        if role == "assistant":
                            # Look for tool call requests in assistant responses
                            for item in getattr(msg, "content", []):
                                if getattr(item, "type", None) == "toolCallRequest":
                                    call = getattr(item, "tool_call_request", None)
                                    if call:
                                        tool_events.append({
                                            "type": "call",
                                            "id": getattr(call, "id", "unknown"),
                                            "name": getattr(call, "name", "unknown"),
                                            "args": getattr(call, "arguments", {})
                                        })
                        elif role == "tool":
                            # Look for tool results
                            for result in getattr(msg, "content", []):
                                tool_events.append({
                                    "type": "result",
                                    "id": getattr(result, "tool_call_id", "unknown"),
                                    "content": getattr(result, "content", "")
                                })
                    except Exception as e:
                        log.debug(f"Error in on_msg tool tracking: {e}")

                # Start act() in a separate task
                act_task = asyncio.current_task() # Placeholder for correct task creation below
                act_task = asyncio.create_task(
                    model_handle.act(
                        chat,
                        tools=tools,
                        config={"contextLength": config.fast_ctx if model_id == config.fast_model else config.smart_ctx},
                        on_prediction_fragment=on_fragment,
                        on_message=on_msg,
                    )
                )

                try:
                    while not act_task.done() or not queue.empty():
                        try:
                            # Wait for a fragment with a small timeout to check act_task status
                            fragment = await asyncio.wait_for(queue.get(), timeout=0.1)
                        except asyncio.TimeoutError:
                            continue

                        if time.monotonic() - start_time > config.response_timeout_seconds:
                            reply += f"\n\n⚠️ *(Response cut short: {config.response_timeout_minutes}m limit reached)*"
                            act_task.cancel()
                            break

                        # Handle reasoning fragments (some models might still use these in act)
                        if fragment.reasoning_type in ("reasoning", "reasoningStartTag"):
                            reasoning += fragment.content
                            state = "thinking"
                        elif fragment.reasoning_type == "reasoningEndTag":
                            state = "writing"
                        else:
                            if fragment.content:
                                reply += fragment.content
                                if reply.strip():
                                    state = "writing"
                        
                        token_count += 1

                        # Throttled live updates
                        if on_update and time.monotonic() - last_update_time >= 1.5:
                            last_update_time = time.monotonic()
                            current_text = reasoning if state == "thinking" else reply
                            if current_text.strip():
                                try:
                                    await on_update(current_text, model_id, state)
                                except Exception:
                                    pass

                    # Ensure we re-raise any exceptions from the act task
                    if act_task.done() and not act_task.cancelled():
                        await act_task

                except asyncio.CancelledError:
                    act_task.cancel()
                    raise
                except Exception as e:
                    log.error(f"Error in act loop: {e}")
                    raise

            else:
                # Standard respond_stream for non-tool requests
                prediction_stream = await model_handle.respond_stream(
                    chat,
                    response_format=response_format,
                    config={"contextLength": config.fast_ctx if model_id == config.fast_model else config.smart_ctx},
                )

                if channel_id is not None and channel_id in active_ops:
                    active_ops[channel_id].stream = prediction_stream

                async for fragment in prediction_stream:
                    if time.monotonic() - start_time > config.response_timeout_seconds:
                        reply += f"\n\n⚠️ *(Response cut short: {config.response_timeout_minutes}m limit reached)*"
                        await prediction_stream.cancel()
                        break

                    if fragment.reasoning_type in ("reasoning", "reasoningStartTag"):
                        reasoning += fragment.content
                        state = "thinking"
                    elif fragment.reasoning_type == "reasoningEndTag":
                        state = "writing"
                    else:
                        if fragment.content:
                            reply += fragment.content
                            if reply.strip():
                                state = "writing"
                    
                    token_count += 1

                    if on_update and time.monotonic() - last_update_time >= 1.5:
                        last_update_time = time.monotonic()
                        current_text = reasoning if state == "thinking" else reply
                        if current_text.strip():
                            try:
                                await on_update(current_text, model_id, state)
                            except Exception:
                                pass

            duration = time.monotonic() - start_time
            tps = token_count / duration if duration > 0 else 0

            if not reply.strip() and not reasoning.strip():
                log.warning(f"Model {model_id} returned an empty response.")

            break # Exit retry loop on success

        except asyncio.CancelledError:
            log.debug("Generation cancelled.")
            if channel_id is not None and channel_id in active_ops:
                active_ops[channel_id].stream = None
            raise
        except Exception as exc:
            if attempt == max_attempts:
                log.error(f"Generation failed after {max_attempts} attempts: {exc}")
                raise
            log.warning(f"Attempt {attempt} failed: {exc}. Retrying...")
            await asyncio.sleep(backoff)
            backoff *= 2.0

    # Fallback reasoning detection using regex from config
    if not reasoning and re.search(config.reasoning_regex, reply):
        match = re.search(config.reasoning_regex, reply)
        # reasoning_regex has multiple groups for different delimiters
        reasoning = (match.group(1) or match.group(2) or "").strip()
        # Remove reasoning from reply
        reply = re.sub(config.reasoning_regex, "", reply).strip()

    if on_update:
        try:
            await on_update(reply, model_id, "writing")
        except Exception:
            pass

    if channel_id is not None and channel_id in active_ops:
        active_ops[channel_id].stream = None

    tag = "⚡" if model_id == config.fast_model else "🧠"
    log.info(f'{tag} [{username}] → {model_id} ({token_count} tokens, {tps:.1f} tps)')

    return reply, model_id, used_vision, token_count, tps, reasoning, tool_events
