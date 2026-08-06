"""
lms_engine.py — LM Studio-specific streaming generation.

This is the LM Studio half of the `InferenceEngine` protocol (see engines.py).
It knows about the `lmstudio` SDK's Chat/act/respond_stream API; nothing
outside this module and engines.py needs to.
"""
from __future__ import annotations

import asyncio
import base64
import io
import re
import time
from typing import Any, Awaitable, Callable

import lmstudio as lms
from lmstudio import Chat

from bananabot.config import config
from bananabot.log import get_logger

log = get_logger(__name__)


async def generate_lms_response(
    *,
    client: lms.AsyncClient,
    system_prompt: str,
    messages: list[Any],  # ChatMessage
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
    `on_update(accumulated_text, model, state)` is called with state being
    'animation', 'tool_call' or 'writing'.
    """
    from bananabot.generation import active_ops, pick_model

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
        tool_events = []  # List of { "type": "thinking"|"call"|"result", ... }
        reasoning_flushed_len = 0

        try:
            # Merge consecutive messages of the same role
            merged_messages: list[Any] = []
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
            # Silence, not total elapsed time, is what ends a generation
            # early — see config.stream_idle_timeout_seconds.
            idle_timeout = float(config.stream_idle_timeout_seconds)
            last_fragment_time = time.monotonic()
            timed_out = False

            if tools:
                # Use act() with a queue to bridge callbacks to our streaming loop
                queue: asyncio.Queue = asyncio.Queue()
                # Calls collected from the round that just finished streaming,
                # announced together right before they run.
                pending_calls: list[tuple[str, Any]] = []

                def on_fragment(fragment, round_idx):
                    queue.put_nowait(fragment)

                def on_msg(msg):
                    # Capture tool calls and results
                    nonlocal reasoning_flushed_len
                    try:
                        role = getattr(msg, "role", None)
                        if role == "assistant":
                            # Look for tool call requests in assistant responses
                            for item in getattr(msg, "content", []):
                                if getattr(item, "type", None) == "toolCallRequest":
                                    call = getattr(item, "tool_call_request", None)
                                    if call:
                                        # Record the reasoning that led up to this
                                        # call before the call itself, so the
                                        # trace reads in order.
                                        new_reasoning = reasoning[reasoning_flushed_len:]
                                        if new_reasoning.strip():
                                            tool_events.append({"type": "thinking", "content": new_reasoning})
                                            reasoning_flushed_len = len(reasoning)
                                        name = getattr(call, "name", "unknown")
                                        args = getattr(call, "arguments", {})
                                        tool_events.append({
                                            "type": "call",
                                            "id": getattr(call, "id", "unknown"),
                                            "name": name,
                                            "args": args,
                                        })
                                        pending_calls.append((name, args))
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
                act_task = asyncio.create_task(
                    model_handle.act(
                        chat,
                        tools=tools,
                        config={"contextLength": config.context_length},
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
                            fragment = None

                        if pending_calls and on_update:
                            from bananabot.helpers import format_tool_call_summary

                            summary = format_tool_call_summary(pending_calls)
                            pending_calls.clear()
                            try:
                                await on_update(summary, model_id, "tool_call")
                            except Exception:
                                pass

                        if fragment is None:
                            # The 0.1s poll above is also the stall detector:
                            # it ticks whether or not the model is producing,
                            # so silence is measured even when nothing arrives.
                            if time.monotonic() - last_fragment_time > idle_timeout:
                                log.warning(
                                    f"{model_id} produced nothing for {idle_timeout:.0f}s "
                                    f"after {token_count} tokens; abandoning the act loop."
                                )
                                timed_out = True
                                act_task.cancel()
                                break
                            continue

                        last_fragment_time = time.monotonic()

                        # Handle reasoning fragments (some models might still use these in act)
                        if fragment.reasoning_type in ("reasoning", "reasoningStartTag"):
                            reasoning += fragment.content
                            state = "animation"
                        elif fragment.reasoning_type == "reasoningEndTag":
                            state = "writing"
                        else:
                            if fragment.content:
                                reply += fragment.content
                                if reply.strip():
                                    state = "writing"

                        token_count += 1

                        # Throttled live updates
                        min_interval = 3.0 if state == "animation" else 1.5
                        if on_update and time.monotonic() - last_update_time >= min_interval:
                            last_update_time = time.monotonic()
                            current_text = reasoning if state == "animation" else reply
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
                # Standard respond_stream for non-tool requests.
                # `response_format` arrives as the engine-agnostic
                # {"name": ..., "schema": ...} shape; translate it to the
                # lmstudio SDK's own {"type": "json", "jsonSchema": ...} form.
                lms_response_format = None
                if response_format:
                    lms_response_format = {
                        "type": "json",
                        "jsonSchema": response_format.get("schema", response_format),
                    }

                prediction_stream = await model_handle.respond_stream(
                    chat,
                    response_format=lms_response_format,
                    config={"contextLength": config.context_length},
                )

                if channel_id is not None and channel_id in active_ops:
                    active_ops[channel_id].stream = prediction_stream

                # Iterated by hand rather than with `async for` so each
                # fragment can carry its own idle deadline — a stalled stream
                # never reaches the loop body at all, so a check inside it
                # could only ever fire once the model resumed.
                stream_iter = prediction_stream.__aiter__()
                while True:
                    try:
                        fragment = await asyncio.wait_for(
                            stream_iter.__anext__(), timeout=idle_timeout
                        )
                    except asyncio.TimeoutError:
                        log.warning(
                            f"{model_id} produced nothing for {idle_timeout:.0f}s "
                            f"after {token_count} tokens; cancelling the prediction."
                        )
                        timed_out = True
                        await prediction_stream.cancel()
                        break
                    except StopAsyncIteration:
                        break

                    if fragment.reasoning_type in ("reasoning", "reasoningStartTag"):
                        reasoning += fragment.content
                        state = "animation"
                    elif fragment.reasoning_type == "reasoningEndTag":
                        state = "writing"
                    else:
                        if fragment.content:
                            reply += fragment.content
                            if reply.strip():
                                state = "writing"

                    token_count += 1

                    min_interval = 3.0 if state == "animation" else 1.5
                    if on_update and time.monotonic() - last_update_time >= min_interval:
                        last_update_time = time.monotonic()
                        current_text = reasoning if state == "animation" else reply
                        if current_text.strip():
                            try:
                                await on_update(current_text, model_id, state)
                            except Exception:
                                pass

            if timed_out:
                reply += f"\n\n⚠️ *(Response cut short: no output for {config.stream_idle_timeout_seconds}s)*"

            # Flush any reasoning that wasn't already recorded ahead of a tool
            # call (e.g. the final stretch, or no tool calls at all).
            trailing_reasoning = reasoning[reasoning_flushed_len:]
            if trailing_reasoning.strip():
                tool_events.append({"type": "thinking", "content": trailing_reasoning})
                reasoning_flushed_len = len(reasoning)

            duration = time.monotonic() - start_time
            tps = token_count / duration if duration > 0 else 0

            if not reply.strip() and not reasoning.strip():
                log.warning(f"Model {model_id} returned an empty response.")

            break  # Exit retry loop on success

        except asyncio.CancelledError:
            log.debug("Generation cancelled.")
            if channel_id is not None and channel_id in active_ops:
                active_ops[channel_id].stream = None
            raise
        except Exception as exc:
            # Once any content has already been streamed to the user (via
            # on_update, which live_view.py has used to commit live Discord
            # message edits — possibly across several paginated messages),
            # silently restarting the attempt would reset `reply`/`reasoning`
            # to "" here while the LiveView's ingest offset (a position in the
            # *old* attempt's text) stays put, desyncing the two and leaving
            # stale committed messages on screen. Only retry transparently while
            # nothing has been shown yet; otherwise surface the failure.
            already_streamed = bool(reply.strip() or reasoning.strip() or tool_events)
            if attempt == max_attempts or already_streamed:
                log.error(f"Generation failed after {attempt} attempt(s): {exc}")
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
        if reasoning:
            tool_events.append({"type": "thinking", "content": reasoning})

    if on_update:
        try:
            await on_update(reply, model_id, "writing")
        except Exception:
            pass

    if channel_id is not None and channel_id in active_ops:
        active_ops[channel_id].stream = None

    from bananabot.helpers import capability_badges
    tag = capability_badges(used_vision, reasoning, tool_events)
    log.info(f'{tag} [{username}] → {model_id} ({token_count} tokens, {tps:.1f} tps)')

    return reply, model_id, used_vision, token_count, tps, reasoning, tool_events
