"""
anthropic_engine.py — Claude, via the Anthropic Messages API.

The first backend here that isn't OpenAI-shaped, so it subclasses
`InferenceEngine` directly rather than `OpenAIEngine`. What differs is the
whole wire format, not a few fields:

  - **System prompt** is a top-level `system` parameter, not a message.
  - **Tools** are `{name, description, input_schema}` — no `function` wrapper.
  - **Tool calls** come back as `tool_use` content blocks on the assistant
    turn, and results go back as `tool_result` blocks inside a *user* turn,
    rather than as messages with a dedicated `tool` role.
  - **Streaming** is a typed event sequence (`content_block_start` →
    `content_block_delta`* → `content_block_stop`) rather than a flat list of
    choice deltas: reply text, reasoning and tool arguments are distinguished
    by the block they belong to, so a delta is only meaningful in the context
    of the block it's inside.
  - **`max_tokens` is required**, and it bounds thinking plus reply together.

Everything above that — accumulating the reply, throttling live updates,
ordering the tool trace, the idle-stall detector, retries, token accounting —
is inherited from `engines.StreamAccumulator` unchanged, which is the point
of the base class carrying it.

Configured like every other backend, through INFERENCE_HOST / INFERENCE_API_KEY
— there's no engine-specific default host, so both have to be set explicitly:
`INFERENCE_HOST=https://api.anthropic.com` and the real `sk-ant-…` key for the
real API, or any other Anthropic-shaped endpoint (Unsloth Studio serves one at
`/v1/messages`).
"""
from __future__ import annotations

import asyncio
import collections
from typing import Any, Callable, Optional

import anthropic
from anthropic import AsyncAnthropic

from bananabot.config import config
from bananabot.context import ImageSegment
from bananabot.engines.payloads import describe_tool, prepare_image
from bananabot.engines import GenerationRequest, InferenceEngine, StreamAccumulator
from bananabot.log import get_logger
from bananabot.tool_runner import is_tool_failure, run_tool

log = get_logger(__name__)

# Required by the API, and it bounds thinking + reply together. Generous
# enough for a long answer; replies are paginated on the Discord side anyway.
DEFAULT_MAX_TOKENS = 16000

# Claude ships no model-listing filter for vision, but every current model
# accepts images, so listing them all is accurate rather than a guess.
_TEXT_ONLY_MODELS: frozenset[str] = frozenset()


def func_to_anthropic_tool(func: Callable) -> dict[str, Any]:
    """Wrap a tool's shared schema in Anthropic's tool envelope."""
    tool = describe_tool(func)
    return {
        "name": tool.name,
        "description": tool.description,
        "input_schema": tool.parameters,
    }


def _rejected_thinking(exc: anthropic.BadRequestError) -> bool:
    """The model doesn't accept the thinking configuration we asked for.

    Thinking config is the most model-dependent part of the request — older
    models want `{"type": "enabled", "budget_tokens": N}`, current ones want
    adaptive, and Fable rejects an explicit disable outright — so rather than
    keeping a model-to-config table in sync, ask for the modern shape and
    drop it if the model says no.
    """
    message = str(exc).lower()
    return "thinking" in message or "budget_tokens" in message


def _new_client() -> AsyncAnthropic:
    """An SDK client aimed at the configured backend.

    `base_url` is always passed — config.py has no engine-specific default
    host, so INFERENCE_HOST has to be set to reach the real API at all, and
    this is what makes it (or a self-hosted Anthropic-shaped endpoint) take
    effect. The key is only passed when set, so an unset INFERENCE_API_KEY
    leaves the SDK to its own resolution (it reads ANTHROPIC_API_KEY from the
    environment) instead of authenticating with an empty string.
    """
    kwargs: dict[str, Any] = {
        # The SDK's own timeout is the outer bound; the accumulator's idle
        # budget is what actually decides when a quiet stream is over.
        "timeout": float(config.stream_idle_timeout_seconds) + 30.0,
        # Retries are handled by the engine base class, which knows
        # whether anything has been shown to the user yet.
        "max_retries": 0,
        "base_url": config.chat.root_url,
    }
    if config.chat.api_key:
        kwargs["api_key"] = config.chat.api_key
    return AsyncAnthropic(**kwargs)


class AnthropicEngine(InferenceEngine):
    """Anthropic's Messages API."""

    # ── Lifecycle ─────────────────────────────────────────────────────────

    async def create_client(self) -> Any:
        return _new_client()

    async def close_client(self, client: Any) -> None:
        await client.close()

    async def is_reachable(self, client: Any) -> bool:
        try:
            await (client or _new_client()).models.list(limit=1)
            return True
        except Exception:
            return False

    # ── Models ────────────────────────────────────────────────────────────

    async def _models(self, client: Any) -> list[str]:
        own = client is None
        client = client or _new_client()
        try:
            # The SDK auto-paginates when the page object is iterated.
            return [m.id async for m in client.models.list()]
        except Exception as exc:
            log.error(f"Could not list Anthropic models: {exc}")
            return []
        finally:
            if own:
                try:
                    await client.close()
                except Exception:
                    pass

    async def list_available_models(self, client: Any) -> list[str]:
        return await self._models(client)

    async def list_loaded_models(self, client: Any) -> list[str]:
        # Nothing is "loaded" on a hosted API — every listed model is
        # available on demand, so the two lists are the same.
        return await self._models(client)

    # models.list is ordered newest first, so with nothing loaded by an
    # admin, resolve_model lands on the newest Claude.

    async def discover_vision_models(self, client: Any) -> set[str]:
        return {m for m in await self._models(client) if m not in _TEXT_ONLY_MODELS}

    async def load_model(self, client: Any, model: str) -> None:
        # No loading to do — just confirm the id is real, so /admin load
        # reports a typo instead of silently accepting it.
        await client.messages.create(
            model=model,
            max_tokens=1,
            messages=[{"role": "user", "content": "hi"}],
        )

    async def unload_model(self, client: Any, model: str) -> Optional[str]:
        return (
            f"Cleared `{model}` as the active model. Anthropic models are hosted, so "
            "there was never anything loaded locally to free."
        )

    # ── Presentation ──────────────────────────────────────────────────────

    def connection_error_hint(self) -> str:
        return (
            f"⚠️ Can't reach Anthropic at `{config.chat.host}`. Check your "
            "network and that `INFERENCE_API_KEY` holds a valid API key."
        )

    def describe(self) -> str:
        return f"Anthropic ({config.chat.root_url})"

    # ── Generation ────────────────────────────────────────────────────────

    def _thinking_config(self, enable_thinking: bool | None) -> dict[str, Any] | None:
        """Ask for summarized reasoning unless thinking was turned off.

        `display: "summarized"` matters here: current models default to
        `"omitted"`, which streams thinking blocks whose text is empty — the
        bot's thinking trace would be blank and the user would see a long
        pause with no explanation for it.
        """
        if enable_thinking is False:
            return {"type": "disabled"}
        return {"type": "adaptive", "display": "summarized"}

    async def _generate(
        self, request: GenerationRequest, acc: StreamAccumulator
    ) -> None:
        from bananabot.tools.history_tools import take_pending as take_reloaded_images

        acc.used_vision = request.has_images

        messages = [_format_message(m) for m in request.messages]
        if request.continuation_from:
            snippet = request.continuation_from
            if len(snippet) > 4000:
                tail = snippet[-4000:]
                nl = tail.find("\n")
                if nl != -1 and nl < 200:
                    tail = tail[nl + 1 :]
                snippet = f"[...earlier text omitted for context...]\n\n{tail}"
            messages.append({"role": "assistant", "content": snippet})

        tools = [func_to_anthropic_tool(t) for t in (request.tools or [])]
        tool_map = {
            getattr(t, "__name__", "tool"): t for t in (request.tools or [])
        }

        system = request.system_prompt
        if request.response_format:
            # The Messages API has structured outputs, but not on every model
            # this engine might be pointed at. Asking in the system prompt
            # works everywhere and degrades to "mostly JSON" rather than a 400.
            import json as _json

            schema = request.response_format.get("schema", request.response_format)
            system += (
                "\n\nRespond with a single JSON object and nothing else — no prose, "
                "no markdown fence. It must match this JSON Schema:\n"
                f"{_json.dumps(schema)}"
            )

        state = _RequestState(
            client=request.client,
            thinking=self._thinking_config(request.enable_thinking),
            tools=tools,
        )

        # Uncapped, like the other engines: Claude calls tools until it stops
        # asking. The idle timeout, the per-tool timeout and /ftg are what end
        # a runaway — note that on a metered API those are the only things
        # that do, so a loop that keeps calling tools keeps costing.
        round_index = 0
        consecutive_tool_failures: dict[str, int] = collections.defaultdict(int)
        disabled_tools: set[str] = set()

        while True:
            round_index += 1
            calls = await self._run_round(acc, messages, system, state)
            if acc.timed_out or not calls:
                break

            acc.record_calls(calls)
            await acc.push(force=True)

            results = []
            for call in calls:
                tool_name = call["name"]
                if tool_name in disabled_tools:
                    output = (
                        f"[System Notice: Tool '{tool_name}' has failed repeatedly and is disabled for this turn. "
                        f"Do NOT call it again. Formulate your final response now using the information already provided.]"
                    )
                    acc.record_result(call["id"], output)
                    results.append(
                        {
                            "type": "tool_result",
                            "tool_use_id": call["id"],
                            "content": output,
                        }
                    )
                    continue

                tool_fn = tool_map.get(tool_name)
                if tool_fn is None and tool_name in ("reload_image", "read_file", "reload_file", "read_attachment"):
                    tool_fn = tool_map.get("recall_attachment")
                output = await run_tool(
                    tool_fn, tool_name, call["args"]
                )

                from bananabot.tools.file_collector import drain_all_pending_files

                tool_files = drain_all_pending_files()
                if tool_files:
                    await acc.record_tool_files(tool_files)

                is_failure = is_tool_failure(tool_name, output)
                if is_failure:
                    consecutive_tool_failures[tool_name] += 1
                    if consecutive_tool_failures[tool_name] >= 2:
                        disabled_tools.add(tool_name)
                        if state.tools:
                            state.tools = [
                                t
                                for t in state.tools
                                if (t.get("name") if isinstance(t, dict) else getattr(t, "name", None)) != tool_name
                            ]
                            if not state.tools:
                                state.tools = None
                        output += (
                            f"\n[System Notice: Tool '{tool_name}' has failed {consecutive_tool_failures[tool_name]} times "
                            "and has been disabled for the remainder of this request. Formulate your final answer now.]"
                        )
                else:
                    consecutive_tool_failures[tool_name] = 0

                acc.record_result(call["id"], output)
                results.append(
                    {
                        "type": "tool_result",
                        "tool_use_id": call["id"],
                        "content": output,
                    }
                )
            # reload_image dropped bytes here rather than in its own string
            # result (see tools/history_tools.py). They join the corresponding
            # tool_result block's content array (as in Claude Code), keeping the
            # outer user turn strictly composed of tool_result blocks.
            reloaded = take_reloaded_images()
            image_blocks = []
            for image in reloaded:
                if (prepared := prepare_image(image.data)) is not None:
                    image_blocks.append(
                        {
                            "type": "image",
                            "source": {
                                "type": "base64",
                                "media_type": prepared.media_type,
                                "data": prepared.data,
                            },
                        }
                    )
            if image_blocks:
                acc.used_vision = True
                target_result = None
                for res, call in zip(results, calls):
                    if call.get("name") in (
                        "recall_attachment",
                        "reload_image",
                        "read_file",
                        "reload_file",
                        "read_attachment",
                    ):
                        target_result = res
                        break
                if target_result is None and results:
                    target_result = results[-1]

                if target_result is not None:
                    text_content = target_result["content"]
                    target_result["content"] = [
                        {
                            "type": "text",
                            "text": text_content
                            if isinstance(text_content, str)
                            else str(text_content),
                        },
                        *image_blocks,
                    ]

            # Every tool_result for a turn goes back in one user message —
            # splitting them across messages is what trains the model out of
            # calling tools in parallel.
            messages.append(
                {
                    "role": "user",
                    "content": results if results else image_blocks,
                }
            )

    async def _run_round(
        self,
        acc: StreamAccumulator,
        messages: list[dict[str, Any]],
        system: str,
        state: "_RequestState",
    ) -> list[dict]:
        """Open one streamed request and read it to the end.

        Returns the tool calls Claude asked for (empty if it just answered).
        """
        stream = await self._open_stream(acc, messages, system, state)
        if stream is None:
            return []

        blocks = _BlockTracker()
        stream_iter = stream.__aiter__()

        try:
            while True:
                # Iterated by hand so each event carries its own idle
                # deadline — a stalled stream never reaches the loop body, so
                # a check inside it could only fire once Claude resumed.
                try:
                    event = await asyncio.wait_for(
                        stream_iter.__anext__(), timeout=acc.idle_timeout
                    )
                except asyncio.TimeoutError:
                    log.warning(
                        f"{acc.model_id} stopped producing output for "
                        f"{acc.idle_timeout:.0f}s after {acc.token_count} tokens; "
                        "abandoning the stream."
                    )
                    acc.timed_out = True
                    break
                except StopAsyncIteration:
                    break

                await _consume_event(event, acc, blocks)
        finally:
            # Closing the response is the cancel signal — Anthropic stops
            # generating for a client that has gone away, and an abandoned
            # stream would otherwise keep billing.
            await _abort_stream(stream)

        if acc.timed_out:
            return []

        assistant_content = blocks.assistant_content()
        if assistant_content:
            messages.append({"role": "assistant", "content": assistant_content})
        return blocks.tool_calls()

    async def _open_stream(
        self,
        acc: StreamAccumulator,
        messages: list[dict[str, Any]],
        system: str,
        state: "_RequestState",
    ) -> Any | None:
        """Create the streamed request, degrading it on rejection."""
        while True:
            kwargs: dict[str, Any] = {
                "model": acc.model_id,
                "max_tokens": DEFAULT_MAX_TOKENS,
                "system": system,
                "messages": messages,
                "stream": True,
            }
            if state.tools:
                kwargs["tools"] = state.tools
            if state.thinking:
                kwargs["thinking"] = state.thinking

            try:
                return await asyncio.wait_for(
                    state.client.messages.create(**kwargs), timeout=acc.idle_timeout
                )
            except asyncio.TimeoutError:
                log.warning(
                    f"{acc.model_id} did not start responding within "
                    f"{acc.idle_timeout:.0f}s; giving up."
                )
                acc.timed_out = True
                return None
            except anthropic.BadRequestError as exc:
                if state.thinking and _rejected_thinking(exc):
                    log.warning(
                        f"{acc.model_id} rejected the thinking config "
                        f"{state.thinking!r}; retrying with the model's default."
                    )
                    state.thinking = None
                    continue
                raise


class _RequestState:
    """Per-request bits that survive across tool rounds.

    Per-request rather than engine state: the engine is a singleton, so a
    concurrent generation would otherwise share (and clobber) the degrade
    decisions and the tool list.
    """

    def __init__(
        self, client: Any, thinking: dict[str, Any] | None, tools: list[dict]
    ) -> None:
        self.client = client
        self.thinking = thinking
        self.tools = tools


class _BlockTracker:
    """Reassembles a turn from its streamed content blocks.

    Anthropic streams *blocks*, not a flat delta list: a `content_block_start`
    announces what kind of thing is coming, deltas fill it in, and
    `content_block_stop` closes it. Tool arguments in particular arrive as
    `input_json_delta` fragments that are only valid JSON once concatenated,
    so nothing can be parsed until its block ends.
    """

    def __init__(self) -> None:
        self._blocks: dict[int, dict[str, Any]] = {}

    def start(self, index: int, block: Any) -> None:
        kind = getattr(block, "type", "")
        self._blocks[index] = {
            "type": kind,
            "text": "",
            "json": "",
            "id": getattr(block, "id", "") or "",
            "name": getattr(block, "name", "") or "",
        }

    def add_text(self, index: int, text: str) -> None:
        if index in self._blocks:
            self._blocks[index]["text"] += text

    def add_json(self, index: int, fragment: str) -> None:
        if index in self._blocks:
            self._blocks[index]["json"] += fragment

    def kind(self, index: int) -> str:
        return self._blocks.get(index, {}).get("type", "")

    def assistant_content(self) -> list[dict[str, Any]]:
        """The turn, in the shape it has to be echoed back as.

        Thinking blocks are deliberately dropped: their text is a summary
        rather than the real chain of thought, and replaying a summary as if
        it were the original is rejected. Text and tool_use blocks replay
        as-is, which is what the tool round-trip needs.
        """
        content: list[dict[str, Any]] = []
        for _, block in sorted(self._blocks.items()):
            if block["type"] == "text" and block["text"]:
                content.append({"type": "text", "text": block["text"]})
            elif block["type"] == "tool_use":
                content.append(
                    {
                        "type": "tool_use",
                        "id": block["id"],
                        "name": block["name"],
                        "input": _safe_json(block["json"]),
                    }
                )
        return content

    def tool_calls(self) -> list[dict]:
        return [
            {
                "id": block["id"],
                "name": block["name"] or "unknown",
                "args": _safe_json(block["json"]),
            }
            for _, block in sorted(self._blocks.items())
            if block["type"] == "tool_use"
        ]


def _safe_json(raw: str) -> dict[str, Any]:
    """Parse a streamed tool input, tolerating a truncated blob.

    A tool called with `{}` reports its own missing-argument error back to
    the model, which it can react to; a raised JSONDecodeError just kills the
    generation.
    """
    import json

    if not raw:
        return {}
    try:
        parsed = json.loads(raw)
    except Exception:
        return {}
    return parsed if isinstance(parsed, dict) else {}


async def _consume_event(event: Any, acc: StreamAccumulator, blocks: "_BlockTracker") -> None:
    """Route one stream event into the accumulator."""
    kind = getattr(event, "type", "")

    if kind == "content_block_start":
        blocks.start(event.index, event.content_block)
        if getattr(event.content_block, "type", "") == "thinking":
            acc.begin_reasoning()

    elif kind == "content_block_delta":
        delta = event.delta
        delta_type = getattr(delta, "type", "")
        if delta_type == "text_delta":
            blocks.add_text(event.index, delta.text)
            acc.add_reply(delta.text)
        elif delta_type == "thinking_delta":
            blocks.add_text(event.index, delta.thinking)
            acc.add_reasoning(delta.thinking)
        elif delta_type == "input_json_delta":
            blocks.add_json(event.index, delta.partial_json)
        await acc.push()

    elif kind == "content_block_stop":
        if blocks.kind(event.index) == "thinking":
            acc.end_reasoning()

    elif kind == "message_delta":
        # Carries the authoritative output token count for the turn.
        usage = getattr(event, "usage", None)
        if usage is not None:
            acc.report_tokens(getattr(usage, "output_tokens", 0) or 0)
        stop_reason = getattr(getattr(event, "delta", None), "stop_reason", None)
        if stop_reason == "max_tokens":
            acc.finish_reason = "length"
        elif stop_reason:
            acc.finish_reason = stop_reason

        if stop_reason == "refusal":
            log.warning(f"{acc.model_id} declined the request (stop_reason=refusal).")
            acc.add_reply(
                "\n\n⚠️ *(Claude declined to answer this one.)*"
                if not acc.reply.strip()
                else ""
            )


async def _abort_stream(stream: Any) -> None:
    """Close an in-flight stream, shielded so it survives task cancellation."""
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


def _format_message(message: Any) -> dict[str, Any]:
    """Render one ChatMessage as an Anthropic message object.

    Segment order is preserved exactly: `content` is an ordered array of
    blocks and nothing requires the text to be contiguous, so a picture goes
    where its `<IMAGE name>` tags are — inside the `<M>` that carries it.

    This used to put every image first and the whole turn's text after them,
    on the grounds that Claude attends better to a question following the
    thing it asks about. That reasoning holds for one image and one question;
    it has nothing to say about two pictures in a channel, which is what the
    positional rendering is for.
    """
    role = getattr(message, "role", "user")
    segments = getattr(message, "segments", None) or []
    images = getattr(message, "images", None) or []

    # There is no system role in `messages` — the system prompt is a
    # top-level parameter, so a stray system message becomes a user turn.
    if role not in ("user", "assistant"):
        role = "user"

    if role != "user" or not images:
        return {"role": role, "content": getattr(message, "content", "") or ""}

    parts: list[dict[str, Any]] = []
    for segment in segments:
        if isinstance(segment, ImageSegment):
            # None for an image nothing can decode: leave it out rather than
            # have the API reject the whole turn over it (see prepare_image).
            if (image := prepare_image(segment.data)) is not None:
                parts.append(
                    {
                        "type": "image",
                        "source": {
                            "type": "base64",
                            "media_type": image.media_type,
                            "data": image.data,
                        },
                    }
                )
        elif segment.text:
            parts.append({"type": "text", "text": segment.text})

    # No picture survived, so this is a text turn — and Anthropic rejects a
    # message whose content array is empty, which is what a turn that was
    # nothing but a dropped image would be.
    if not any(part["type"] == "image" for part in parts):
        return {"role": role, "content": getattr(message, "content", "") or ""}

    return {"role": role, "content": parts}
