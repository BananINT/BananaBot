"""
openai_client.py — OpenAI API compatible client implementation.
Provides streaming generation, tool calling, and model listing for OpenAI-compatible endpoints.
"""
from __future__ import annotations

import asyncio
import inspect
import json
import time
from typing import Annotated, Any, Awaitable, Callable, Optional, get_args, get_origin, get_type_hints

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


def _response_format_unsupported(exc: BadRequestError) -> bool:
    """True if the backend rejected the request because of the
    response_format field itself (e.g. an older llama.cpp server that only
    accepts "text"/"json_object" and not "json_schema")."""
    body = getattr(exc, "body", None) or {}
    error = body.get("error", {}) if isinstance(body, dict) else {}
    if error.get("param") == "response_format":
        return True
    msg = str(exc).lower()
    return "response_format" in msg


def _estimate_tokens(chars: int) -> int:
    """Rough token count for logging only — ~4 characters per token is close
    enough to tell "well inside the window" from "over it"."""
    return chars // 4


def _log_prompt_size(
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]] | None,
    model_id: str,
) -> None:
    """Record how big a prompt we're about to send.

    Worth a line per request: a prompt that overruns the model's context
    window is not reliably reported back as an error — some backends answer
    200, process the prompt, generate nothing and then simply never write to
    the connection, which is indistinguishable from a hung server unless you
    know what you sent. `images` are counted as their base64 length, which
    overstates them, so the estimate is a ceiling for vision requests.
    """
    text_chars = 0
    image_count = 0
    for m in messages:
        content = m.get("content")
        if isinstance(content, str):
            text_chars += len(content)
        elif isinstance(content, list):
            for part in content:
                if part.get("type") == "text":
                    text_chars += len(part.get("text", ""))
                else:
                    image_count += 1
                    text_chars += len(str(part.get("image_url", {}).get("url", "")))

    tool_chars = len(json.dumps(tools)) if tools else 0
    estimate = _estimate_tokens(text_chars + tool_chars)

    detail = (
        f"prompt: {len(messages)} msgs, ~{estimate} tok est "
        f"({len(tools) if tools else 0} tools, {image_count} images)"
    )
    if estimate > config.context_length:
        log.warning(
            f"{detail} — exceeds CONTEXT_LENGTH ({config.context_length}) for {model_id}. "
            "Backends that don't reject an oversized prompt outright may accept the "
            "request, generate nothing, and never close the stream."
        )
    else:
        log.info(detail)


async def _abort_stream(stream: Any) -> None:
    """Hang up on an in-flight streamed completion.

    Closing the HTTP response is what actually stops generation on the
    provider side: OpenAI-compatible chat completions have no cancel
    endpoint, so the client disconnect *is* the cancel signal (llama.cpp,
    vLLM and friends drop a request whose client went away). Letting the
    stream fall out of scope for the GC instead leaves the backend
    generating tokens nobody will ever read — that's what left a timed-out
    or cancelled request tying up the server afterwards.

    The close is shielded because this also runs while the surrounding task
    is itself being cancelled (/ftg), where a bare `await` would be
    cancelled before the connection ever got closed.
    """
    if stream is None:
        return

    async def _close() -> None:
        try:
            await stream.close()
        except Exception as exc:
            log.debug(f"Error closing stream: {exc}")

    closer = asyncio.ensure_future(_close())
    closer.add_done_callback(lambda t: t.cancelled() or t.exception())
    await asyncio.shield(closer)


def _safe_args(raw: str) -> dict[str, Any]:
    """Parse a streamed tool-call argument blob, tolerating malformed JSON."""
    try:
        return json.loads(raw) if raw else {}
    except Exception:
        return {}


def _image_data_url(b64: str) -> str:
    """Build a data: URL for a base64-encoded image, re-encoded to a format
    every OpenAI-compatible backend can decode. Many local servers (e.g.
    llama-server's stb_image-based loader) can't handle WebP, animated GIF,
    CMYK JPEG, or 16-bit PNG, so passing the original bytes through
    (correctly labeled or not) can still fail to load. Re-encoding to PNG
    (when alpha is needed) or JPEG sidesteps all of that."""
    try:
        import base64
        import io

        from PIL import Image

        img = Image.open(io.BytesIO(base64.b64decode(b64)))
        img.load()

        buf = io.BytesIO()
        if img.mode in ("RGBA", "LA") or (img.mode == "P" and "transparency" in img.info):
            img.convert("RGBA").save(buf, format="PNG")
            mime = "image/png"
        else:
            img.convert("RGB").save(buf, format="JPEG", quality=92)
            mime = "image/jpeg"
        b64 = base64.b64encode(buf.getvalue()).decode("utf-8")
        return f"data:{mime};base64,{b64}"
    except Exception as exc:
        log.warning(f"Failed to re-encode image for openai engine; sending as-is: {exc}")
        return f"data:image/jpeg;base64,{b64}"


def _openai_response_format(schema: dict | None, level: int) -> dict | None:
    """Build the OpenAI-shaped response_format for a given degrade level.

    `schema` is the engine-agnostic {"name": ..., "schema": ...} shape used
    across the codebase (see cogs/tldr.py). Level 2 asks for a fully
    constrained json_schema, level 1 falls back to a plain json_object (no
    schema — some OpenAI-compatible servers, e.g. older llama.cpp builds,
    reject the "json_schema" type), and level 0 disables structured output
    entirely.
    """
    if not schema or level <= 0:
        return None
    if level == 1:
        return {"type": "json_object"}
    return {
        "type": "json_schema",
        "json_schema": {
            "name": schema.get("name", "response"),
            "schema": schema.get("schema", schema),
            "strict": False,
        },
    }


_TYPE_TO_JSON_TYPE = {
    int: "integer",
    float: "number",
    bool: "boolean",
    str: "string",
    list: "array",
    dict: "object",
}


def _json_schema_for_annotation(annotation: Any) -> dict[str, Any]:
    """Best-effort mapping from a Python type annotation to a JSON Schema
    fragment. Handles bare types plus simple generics like list[str], and
    always fills "items" for arrays — some backends reject an "array" schema
    that's missing it."""
    origin = get_origin(annotation)
    base = origin if origin in (list, dict) else annotation

    json_type = _TYPE_TO_JSON_TYPE.get(base, "string")
    schema: dict[str, Any] = {"type": json_type}

    if json_type == "array":
        args = get_args(annotation)
        schema["items"] = _json_schema_for_annotation(args[0]) if args else {"type": "string"}

    return schema


def _parse_docstring_args(doc: str) -> dict[str, str]:
    """Best-effort extraction of per-parameter descriptions from a
    Google-style "Args:" docstring section — the convention used across
    bananabot/tools/*.py. `inspect.getdoc` dedents the docstring first, so
    "Args:"/"Returns:" sit at column 0 and each parameter line is indented
    one level under it."""
    descriptions: dict[str, str] = {}
    in_args = False
    current: str | None = None
    for line in doc.splitlines():
        if not in_args:
            if line.strip() == "Args:":
                in_args = True
            continue
        if not line.strip():
            continue
        if not line[:1].isspace():
            break  # left the Args: section (e.g. hit "Returns:")
        stripped = line.strip()
        indent = len(line) - len(line.lstrip())
        if indent <= 4 and ":" in stripped:
            param_name, _, text = stripped.partition(":")
            param_name = param_name.strip()
            if param_name.isidentifier():
                current = param_name
                descriptions[current] = text.strip()
                continue
        if current:
            descriptions[current] = f"{descriptions[current]} {stripped}".strip()
    return descriptions


def func_to_openai_tool(func: Callable) -> dict[str, Any]:
    """Convert a Python function into an OpenAI function tool definition."""
    # MCP tools carry their original JSON Schema (see mcp_client.wrap_mcp_tool)
    # — use it directly rather than re-deriving one from the reconstructed
    # Python signature below, which can't represent "items"/"enum" precisely.
    raw_schema = getattr(func, "__tool_json_schema__", None)
    if raw_schema:
        return {
            "type": "function",
            "function": {
                "name": raw_schema.get("name", getattr(func, "__name__", "tool")),
                "description": raw_schema.get("description", ""),
                "parameters": raw_schema.get("parameters") or {"type": "object", "properties": {}},
            },
        }

    name = getattr(func, "__name__", "tool")
    doc = inspect.getdoc(func) or ""
    description = doc or f"Tool: {name}"
    arg_descriptions = _parse_docstring_args(doc)

    # Check if signature was attached (e.g. for MCP tools or custom wrapped tools)
    sig = getattr(func, "__signature__", None)
    if sig is None:
        try:
            sig = inspect.signature(func)
        except Exception:
            sig = None

    try:
        type_hints = get_type_hints(func, include_extras=True)
    except Exception:
        type_hints = {}

    properties: dict[str, Any] = {}
    required: list[str] = []

    if sig:
        for param_name, param in sig.parameters.items():
            if param_name in ("self", "cls"):
                continue

            annotation = type_hints.get(param_name, param.annotation)
            annotated_desc = None
            if get_origin(annotation) is Annotated:
                args = get_args(annotation)
                annotation = args[0]
                annotated_desc = next((m for m in args[1:] if isinstance(m, str)), None)

            prop = _json_schema_for_annotation(annotation)
            prop["description"] = (
                annotated_desc
                or arg_descriptions.get(param_name)
                or f"Parameter {param_name}"
            )
            properties[param_name] = prop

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
    messages: list[Any],  # ChatMessage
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
    from bananabot.generation import pick_model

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
                        "image_url": {"url": _image_data_url(b64)},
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

    _log_prompt_size(formatted_messages, openai_tools, model_id)

    tool_events: list[dict] = []
    reply = ""
    reasoning = ""
    reasoning_flushed_len = 0
    token_count = 0
    start_time = time.monotonic()
    last_update_time = time.monotonic()
    state = "writing"

    # One clock, and it measures silence rather than total time: every await
    # that should produce something — opening the request, and each chunk of
    # each round's stream — gets the same idle budget. A generation that
    # keeps emitting tokens runs as long as it likes; one that goes quiet is
    # abandoned promptly, because it holds this channel's lock (and a slot of
    # generation.py's MAX_PARALLEL_REQUESTS semaphore) until it lets go.
    idle_timeout = float(config.stream_idle_timeout_seconds)
    timed_out = False

    max_rounds = 5
    round_count = 0
    tools_supported = True
    format_level = 2 if response_format else 0

    while round_count < max_rounds:
        round_count += 1
        kwargs: dict[str, Any] = {
            "model": model_id,
            "messages": formatted_messages,
            "stream": True,
        }
        if openai_tools and tools_supported:
            kwargs["tools"] = openai_tools
        request_format = _openai_response_format(response_format, format_level)
        if request_format:
            kwargs["response_format"] = request_format

        stream = None
        while stream is None:
            try:
                stream = await asyncio.wait_for(
                    client.chat.completions.create(**kwargs), timeout=idle_timeout
                )
            except asyncio.TimeoutError:
                log.warning(
                    f"{model_id} did not start responding within {idle_timeout:.0f}s; giving up."
                )
                timed_out = True
                break
            except BadRequestError as exc:
                if "tools" in kwargs and _tools_unsupported(exc):
                    log.warning(f"Model {model_id} doesn't support tool calling; retrying without tools.")
                    tools_supported = False
                    kwargs.pop("tools")
                    continue
                if "response_format" in kwargs and _response_format_unsupported(exc):
                    format_level -= 1
                    log.warning(
                        f"Model {model_id} rejected response_format {kwargs['response_format']!r}; "
                        f"downgrading to level {format_level}."
                    )
                    downgraded = _openai_response_format(response_format, format_level)
                    if downgraded:
                        kwargs["response_format"] = downgraded
                    else:
                        kwargs.pop("response_format")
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

        if stream is None:
            # Ran out of budget waiting for the server to even start
            # responding (e.g. queued indefinitely behind a slow/stuck model
            # load) — finalize with whatever we have.
            break

        current_tool_calls: dict[int, dict[str, Any]] = {}
        assistant_content = ""
        stream_iter = stream.__aiter__()

        try:
            while True:
                try:
                    chunk = await asyncio.wait_for(stream_iter.__anext__(), timeout=idle_timeout)
                except asyncio.TimeoutError:
                    log.warning(
                        f"{model_id} stopped producing output for {idle_timeout:.0f}s "
                        f"after {token_count} tokens; abandoning the stream."
                    )
                    timed_out = True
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
                    state = "animation"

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

                # Throttled live update callback — the thinking indicator (word +
                # spinner frame) changes each call, so it gets a slower cadence
                # than the normal reply-streaming updates.
                min_interval = 3.0 if state == "animation" else 1.5
                if on_update and time.monotonic() - last_update_time >= min_interval:
                    last_update_time = time.monotonic()
                    current_text = reasoning if state == "animation" else reply
                    if current_text.strip():
                        try:
                            await on_update(current_text, model_id, state)
                        except Exception:
                            pass
        finally:
            # Cancel the request with the provider regardless of how the read
            # loop ended (clean finish, timeout, or a cancelled task from
            # /ftg) — an abandoned stream leaves the backend still generating
            # against a client that's already gone, which makes the *next*
            # request look stuck too.
            await _abort_stream(stream)

        if timed_out:
            break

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

            # Record the reasoning that led up to this round's tool calls
            # before the calls themselves, so the trace reads in order.
            new_reasoning = reasoning[reasoning_flushed_len:]
            if new_reasoning.strip():
                tool_events.append({"type": "thinking", "content": new_reasoning})
                reasoning_flushed_len = len(reasoning)

            # Announced once per round, after this round's stream has fully
            # closed and before the collected calls actually run.
            if on_update:
                from bananabot.helpers import format_tool_call_summary

                summary = format_tool_call_summary(
                    [(tc["name"], _safe_args(tc["arguments"])) for tc in current_tool_calls.values()]
                )
                try:
                    await on_update(summary, model_id, "tool_call")
                except Exception:
                    pass

            for tc_data in current_tool_calls.values():
                tool_id = tc_data["id"]
                fn_name = tc_data["name"]
                args = _safe_args(tc_data["arguments"])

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

    if timed_out:
        reply += f"\n\n⚠️ *(Response cut short: no output for {config.stream_idle_timeout_seconds}s)*"

    # Flush any reasoning that wasn't already recorded ahead of a tool call
    # (e.g. the final round, or a request with no tool calls at all).
    trailing_reasoning = reasoning[reasoning_flushed_len:]
    if trailing_reasoning.strip():
        tool_events.append({"type": "thinking", "content": trailing_reasoning})
        reasoning_flushed_len = len(reasoning)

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
