"""
openai_client.py — OpenAI API compatible client implementation.
Provides streaming generation, tool calling, and model listing for OpenAI-compatible endpoints.
"""
from __future__ import annotations

import asyncio
import inspect
import json
import time
from typing import Any, Awaitable, Callable, Optional

from openai import AsyncOpenAI, BadRequestError

from bananabot.config import config
from bananabot.log import get_logger

log = get_logger(__name__)


def _tools_unsupported(exc: BadRequestError) -> bool:
    """True if the backend rejected the request specifically because the
    loaded model/chat-template doesn't support tool calling."""
    body = getattr(exc, "body", None) or {}
    error = body.get("error", {}) if isinstance(body, dict) else {}
    if error.get("param") == "tools":
        return True
    msg = str(exc).lower()
    return "tool" in msg and ("template" in msg or "unsupported" in msg)


def _context_length_exceeded(exc: BadRequestError) -> bool:
    """True if the backend rejected the request because the prompt doesn't
    fit the model's context window."""
    body = getattr(exc, "body", None) or {}
    error = body.get("error", {}) if isinstance(body, dict) else {}
    if error.get("code") == "context_length_exceeded":
        return True
    msg = str(exc).lower()
    return "context" in msg and ("exceed" in msg or "too long" in msg or "too many tokens" in msg)


def func_to_openai_tool(func: Callable) -> dict[str, Any]:
    """Convert a Python function into an OpenAI function tool definition."""
    name = getattr(func, "__name__", "tool")
    description = inspect.getdoc(func) or f"Tool: {name}"

    # Check if signature was attached (e.g. for MCP tools or custom wrapped tools)
    sig = getattr(func, "__signature__", None)
    if sig is None:
        try:
            sig = inspect.signature(func)
        except Exception:
            sig = None

    properties: dict[str, Any] = {}
    required: list[str] = []

    if sig:
        for param_name, param in sig.parameters.items():
            if param_name in ("self", "cls"):
                continue

            param_type = "string"
            if param.annotation is int:
                param_type = "integer"
            elif param.annotation is float:
                param_type = "number"
            elif param.annotation is bool:
                param_type = "boolean"
            elif param.annotation is list:
                param_type = "array"
            elif param.annotation is dict:
                param_type = "object"

            properties[param_name] = {
                "type": param_type,
                "description": f"Parameter {param_name}",
            }

            if param.default == inspect.Parameter.empty:
                required.append(param_name)

    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {
                "type": "object",
                "properties": properties,
                "required": required,
            },
        },
    }


async def list_openai_models(client: Optional[AsyncOpenAI] = None) -> list[str]:
    """Fetch list of available models from OpenAI API endpoint."""
    try:
        close_client = False
        if not client:
            client = AsyncOpenAI(
                api_key=config.inference_api_key,
                base_url=config.inference_base_url,
                timeout=30.0,
            )
            close_client = True

        response = await client.models.list()
        model_ids = [m.id for m in response.data]

        if close_client:
            await client.close()

        return model_ids
    except Exception as exc:
        log.error(f"Could not list OpenAI models: {exc}")
        return []


async def generate_openai_response(
    *,
    client: AsyncOpenAI,
    system_prompt: str,
    messages: list[Any],  # LmsMessage
    username: str,
    force_model: str | None = None,
    on_update: Callable[[str, str, str], Awaitable[None]] | None = None,
    channel_id: int | None = None,
    response_format: dict | None = None,
    tools: list[Callable] | None = None,
) -> tuple[str, str, bool, int, float, str, list[dict]]:
    """
    Stream a response from an OpenAI-compatible endpoint.
    Returns (reply_text, model_used, used_vision, token_count, tokens_per_second, reasoning, tool_events).
    """
    from bananabot.lms import pick_model

    prompt_text = next(
        (m.content for m in reversed(messages) if getattr(m, "role", "") == "user"),
        "",
    )
    has_images = any(getattr(m, "images", None) for m in messages)
    used_vision = has_images

    model_id = force_model or pick_model(prompt_text, has_images)

    # Format initial messages for OpenAI payload
    formatted_messages: list[dict[str, Any]] = [{"role": "system", "content": system_prompt}]

    for m in messages:
        role = getattr(m, "role", "user")
        content = getattr(m, "content", "")
        images = getattr(m, "images", [])

        if role == "user" and images:
            content_array: list[dict[str, Any]] = [{"type": "text", "text": content}]
            for b64 in images:
                content_array.append(
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:image/jpeg;base64,{b64}"},
                    }
                )
            formatted_messages.append({"role": role, "content": content_array})
        else:
            formatted_messages.append({"role": role, "content": content})

    tool_map: dict[str, Callable] = {}
    openai_tools: list[dict[str, Any]] | None = None

    if tools:
        openai_tools = []
        for t in tools:
            name = getattr(t, "__name__", "tool")
            tool_map[name] = t
            openai_tools.append(func_to_openai_tool(t))

    tool_events: list[dict] = []
    reply = ""
    reasoning = ""
    token_count = 0
    start_time = time.monotonic()
    last_update_time = time.monotonic()
    state = "writing"

    max_rounds = 5
    round_count = 0
    tools_supported = True

    while round_count < max_rounds:
        round_count += 1
        kwargs: dict[str, Any] = {
            "model": model_id,
            "messages": formatted_messages,
            "stream": True,
        }
        if openai_tools and tools_supported:
            kwargs["tools"] = openai_tools
        if response_format:
            kwargs["response_format"] = response_format

        stream = None
        while stream is None:
            try:
                stream = await client.chat.completions.create(**kwargs)
            except BadRequestError as exc:
                if "tools" in kwargs and _tools_unsupported(exc):
                    log.warning(f"Model {model_id} doesn't support tool calling; retrying without tools.")
                    tools_supported = False
                    kwargs.pop("tools")
                    continue
                # Keep the system prompt (index 0) and the most recent message
                # (the actual request); drop the oldest context message first.
                if _context_length_exceeded(exc) and len(formatted_messages) > 2:
                    dropped = formatted_messages.pop(1)
                    log.warning(
                        f"Context too long for {model_id}; dropped oldest message "
                        f"({dropped.get('role')}) and retrying with {len(formatted_messages)} messages left."
                    )
                    continue
                raise

        current_tool_calls: dict[int, dict[str, Any]] = {}
        assistant_content = ""
        stream_iter = stream.__aiter__()

        while True:
            remaining = config.response_timeout_seconds - (time.monotonic() - start_time)
            if remaining <= 0:
                reply += f"\n\n⚠️ *(Response cut short: {config.response_timeout_minutes}m limit reached)*"
                break

            try:
                chunk = await asyncio.wait_for(stream_iter.__anext__(), timeout=remaining)
            except asyncio.TimeoutError:
                reply += f"\n\n⚠️ *(Response cut short: {config.response_timeout_minutes}m limit reached)*"
                break
            except StopAsyncIteration:
                break

            delta = chunk.choices[0].delta if chunk.choices else None
            if not delta:
                continue

            # Capture reasoning / thinking content if supported by API (e.g. DeepSeek / Ollama)
            reasoning_delta = getattr(delta, "reasoning_content", None) or getattr(delta, "reasoning", None)
            if reasoning_delta:
                reasoning += reasoning_delta
                state = "thinking"

            # Capture content delta
            if delta.content:
                assistant_content += delta.content
                reply += delta.content
                state = "writing"
                token_count += 1

            # Capture tool calls delta
            if delta.tool_calls:
                for tc in delta.tool_calls:
                    idx = tc.index
                    if idx not in current_tool_calls:
                        current_tool_calls[idx] = {
                            "id": tc.id or "",
                            "name": tc.function.name if tc.function and tc.function.name else "",
                            "arguments": "",
                        }
                    if tc.id:
                        current_tool_calls[idx]["id"] = tc.id
                    if tc.function:
                        if tc.function.name:
                            current_tool_calls[idx]["name"] = tc.function.name
                        if tc.function.arguments:
                            current_tool_calls[idx]["arguments"] += tc.function.arguments

            # Throttled live update callback
            if on_update and time.monotonic() - last_update_time >= 1.5:
                last_update_time = time.monotonic()
                current_text = reasoning if state == "thinking" else reply
                if current_text.strip():
                    try:
                        await on_update(current_text, model_id, state)
                    except Exception:
                        pass

        # If model called tools, execute them and continue to next round
        if current_tool_calls:
            assistant_msg: dict[str, Any] = {
                "role": "assistant",
                "content": assistant_content or None,
                "tool_calls": [],
            }
            for tc_data in current_tool_calls.values():
                assistant_msg["tool_calls"].append(
                    {
                        "id": tc_data["id"],
                        "type": "function",
                        "function": {
                            "name": tc_data["name"],
                            "arguments": tc_data["arguments"],
                        },
                    }
                )
            formatted_messages.append(assistant_msg)

            for tc_data in current_tool_calls.values():
                tool_id = tc_data["id"]
                fn_name = tc_data["name"]
                raw_args = tc_data["arguments"]

                try:
                    args = json.loads(raw_args) if raw_args else {}
                except Exception:
                    args = {}

                tool_events.append(
                    {
                        "type": "call",
                        "id": tool_id,
                        "name": fn_name,
                        "args": args,
                    }
                )

                tool_fn = tool_map.get(fn_name)
                if tool_fn:
                    try:
                        if asyncio.iscoroutinefunction(tool_fn):
                            result_str = str(await tool_fn(**args))
                        else:
                            result_str = str(tool_fn(**args))
                    except Exception as e:
                        result_str = f"Error executing tool {fn_name}: {e}"
                else:
                    result_str = f"Tool {fn_name} not found."

                tool_events.append(
                    {
                        "type": "result",
                        "id": tool_id,
                        "content": result_str,
                    }
                )

                formatted_messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tool_id,
                        "content": result_str,
                    }
                )

            # Continue round loop to stream the model response following tool outputs
            continue
        else:
            # No tool calls; completed generation
            break

    duration = time.monotonic() - start_time
    tps = token_count / duration if duration > 0 else 0

    if on_update and reply.strip():
        try:
            await on_update(reply, model_id, "writing")
        except Exception:
            pass

    from bananabot.helpers import capability_badges
    tag = capability_badges(used_vision, reasoning, tool_events)
    log.info(f"{tag} [{username}] → {model_id} ({token_count} tokens, {tps:.1f} tps)")

    return reply, model_id, used_vision, token_count, tps, reasoning, tool_events
