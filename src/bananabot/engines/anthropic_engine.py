"""
anthropic_engine.py — Claude, via the Anthropic Messages API.

The first backend here that isn't OpenAI-shaped, so it subclasses
`BaseEngine` directly rather than `OpenAIEngine`. What differs is the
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
ordering the tool trace, the idle-stall detector, token accounting —
is inherited from `engines.stream.StreamAccumulator` unchanged, which is the point
of the base class carrying it.

Configured like every other backend, as a provider on the dashboard: the
built-in Anthropic one, or any other Anthropic-shaped endpoint (Unsloth Studio
serves one at `/v1/messages`).
"""
from __future__ import annotations

import asyncio
from typing import Any, Callable, Optional

from anthropic import AsyncAnthropic

from bananabot.settings.config import config
from bananabot.pipeline.context import ImageSegment
from bananabot.engines.payloads import describe_tool, prepare_image
from bananabot.interfaces.engine import GenerationRequest
from bananabot.engines.stream import StreamAccumulator, retry_empty_round
from bananabot.log import get_logger
from bananabot.engines.tool_history import shorten_old_results
from bananabot.tool_runtime.tool_calls import parse_arguments, resolve_call
from bananabot.tool_runtime.tool_guard import ToolGuard
from bananabot.tool_runtime.tool_offer import ToolOffer
from bananabot.tool_runtime.tool_runner import is_tool_failure, run_tool
from bananabot.engines.base import BaseEngine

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


def _new_client() -> AsyncAnthropic:
    """An SDK client aimed at the configured backend.

    `base_url` is always passed: it is what makes a self-hosted
    Anthropic-shaped endpoint take effect. The key is only passed when set, so
    a provider without one leaves the SDK to its own resolution (it reads ANTHROPIC_API_KEY from the
    environment) instead of authenticating with an empty string.
    """
    kwargs: dict[str, Any] = {
        # The SDK's own timeout is the outer bound; the accumulator's idle
        # budget is what actually decides when a quiet stream is over.
        "timeout": float(config.stream_idle_timeout_seconds) + 30.0,
        # Each provider request is attempted once.
        "max_retries": 0,
        "base_url": config.chat.root_url,
    }
    if config.chat.api_key:
        kwargs["api_key"] = config.chat.api_key
    return AsyncAnthropic(**kwargs)


class AnthropicEngine(BaseEngine):
    """Anthropic's Messages API."""

    display_name = "Anthropic"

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

    # Every current Claude model takes images, including any the list misses.
    vision_when_unknown = True

    async def discover_model_vision(self, client: Any) -> dict[str, bool]:
        return {m: m not in _TEXT_ONLY_MODELS for m in await self._models(client)}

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
            f"Can't reach Anthropic at {config.chat.host}. Check your "
            "network and verify the provider API key in the dashboard under Models."
        )

    def describe(self) -> str:
        return f"Anthropic ({config.chat.root_url})"

    def shows_tool_images(self) -> bool:
        return True  # spliced into the tool_result block, see _generate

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
        from bananabot.tools.history_tools import (
            IMAGE_SPLICING_TOOLS,
            take_pending as take_reloaded_images,
        )

        acc.used_vision = request.has_images

        messages = [_format_message(m) for m in request.messages]
        tool_offer = ToolOffer(request.tools)
        tools = [func_to_anthropic_tool(t) for t in tool_offer.initial]
        tool_map = tool_offer.tools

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

        # Each tool has a circuit breaker, and the whole chain a budget
        # (config.max_tool_calls) so rotating between tools still ends.
        round_index = 0
        guard = ToolGuard()
        budget_notified = False

        while True:
            round_index += 1
            calls = await self._run_round(acc, messages, system, state)
            if acc.timed_out or not calls:
                break
            if budget_notified:
                # Told the budget was spent, and still asking for tools.
                log.info(f"Tool budget of {guard.max_calls} calls used up; ending the tool chain.")
                break
            # This round's calls each get the "reply now" notice; one more
            # round is allowed for the model to read them and answer.
            budget_notified = guard.exhausted

            acc.record_calls(calls)
            await acc.push(force=True)

            results = []
            for call in calls:
                tool_fn, args = resolve_call(tool_map, call["name"], call["args"])
                # The tool's own name from here on, so the results teach it.
                tool_name = getattr(tool_fn, "__name__", call["name"])
                if (output := guard.refuse(tool_name)) is not None:
                    acc.record_result(call["id"], output, name=tool_name, failed=True)
                    results.append(
                        {
                            "type": "tool_result",
                            "tool_use_id": call["id"],
                            "content": output,
                        }
                    )
                    continue

                state.offer(tool_fn)
                started = acc.tool_clock()
                output = await run_tool(tool_fn, tool_name, args, offered=tool_map)
                seconds = acc.tool_clock() - started
                failed = tool_fn is None or is_tool_failure(tool_name, output)
                state.offer(*tool_offer.take_loaded())

                from bananabot.tools.file_collector import drain_all_pending_files

                tool_files = drain_all_pending_files()
                if tool_files:
                    await acc.record_tool_files(tool_files)

                output = guard.observe(tool_name, args, output, tool_fn)
                if guard.notice(tool_name) is not None and state.tools:
                    state.tools = [
                        t for t in state.tools
                        if (t.get("name") if isinstance(t, dict) else getattr(t, "name", "")) != tool_name
                    ] or None

                acc.record_result(call["id"], output, name=tool_name, seconds=seconds, failed=failed)
                results.append(
                    {
                        "type": "tool_result",
                        "tool_use_id": call["id"],
                        "content": output,
                    }
                )
            # recall_attachment dropped bytes here rather than in its own string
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
                    asked, _ = resolve_call(tool_map, call["name"], call["args"])
                    if getattr(asked, "__name__", "") in IMAGE_SPLICING_TOOLS:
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
            shorten_old_results([
                block
                for m in messages if isinstance(m["content"], list)
                for block in m["content"]
                if isinstance(block, dict) and block.get("type") == "tool_result"
            ])

    async def _run_round(
        self,
        acc: StreamAccumulator,
        messages: list[dict[str, Any]],
        system: str,
        state: "_RequestState",
    ) -> list[dict]:
        """Open one streamed request and read it to the end.

        Returns the tool calls Claude asked for (empty if it just answered).
        A round that fails before producing anything is re-sent
        (engines.retry_empty_round).
        """
        acc.begin_round()
        try:
            return await retry_empty_round(
                acc, lambda: self._run_round_once(acc, messages, system, state)
            )
        finally:
            acc.end_round()

    async def _run_round_once(
        self,
        acc: StreamAccumulator,
        messages: list[dict[str, Any]],
        system: str,
        state: "_RequestState",
    ) -> list[dict]:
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
                    async with asyncio.timeout(acc.idle_timeout):
                        event = await stream_iter.__anext__()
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
                if acc.looping:
                    break
        finally:
            # Closing the response is the cancel signal — Anthropic stops
            # generating for a client that has gone away, and an abandoned
            # stream would otherwise keep billing.
            await _abort_stream(stream)

        if acc.timed_out or acc.looping:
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
        """Open one streamed request without resubmitting provider errors."""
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
            async with asyncio.timeout(acc.idle_timeout):
                return await state.client.messages.create(**kwargs)
        except asyncio.TimeoutError:
            log.warning(
                f"{acc.model_id} did not start responding within "
                f"{acc.idle_timeout:.0f}s; giving up."
            )
            acc.timed_out = True
            return None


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

    def offer(self, *tools: Callable | None) -> None:
        """Add tools the model turned on, or called without having been shown them."""
        shown = {t.get("name") for t in self.tools or []}
        for tool in tools:
            if tool is not None and getattr(tool, "__name__", "tool") not in shown:
                self.tools = [*(self.tools or []), func_to_anthropic_tool(tool)]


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
                        "input": parse_arguments(block["json"]),
                    }
                )
        return content

    def tool_calls(self) -> list[dict]:
        return [
            {
                "id": block["id"],
                "name": block["name"] or "unknown",
                "args": parse_arguments(block["json"]),
            }
            for _, block in sorted(self._blocks.items())
            if block["type"] == "tool_use"
        ]


async def _consume_event(event: Any, acc: StreamAccumulator, blocks: "_BlockTracker") -> None:
    """Route one stream event into the accumulator."""
    kind = getattr(event, "type", "")

    if kind == "message_start":
        message = getattr(event, "message", None)
        served = getattr(message, "model", None)
        if isinstance(served, str) and served:
            acc.served_model = served
        # input_tokens leaves out what was read from or written to the cache.
        usage = getattr(message, "usage", None)
        fresh, read, written = (
            getattr(usage, name, None)
            for name in ("input_tokens", "cache_read_input_tokens", "cache_creation_input_tokens")
        )
        if isinstance(fresh, int):
            acc.report_usage(input_tokens=fresh + (read or 0) + (written or 0), cached_tokens=read)

    elif kind == "content_block_start":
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
            acc.add_arguments(delta.partial_json)
        await acc.push()

    elif kind == "content_block_stop":
        if blocks.kind(event.index) == "thinking":
            acc.end_reasoning()

    elif kind == "message_delta":
        # Carries the authoritative output token count for the turn (a
        # running total, so the last one is the count).
        usage = getattr(event, "usage", None)
        if usage is not None:
            acc.report_usage(output_tokens=getattr(usage, "output_tokens", None))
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
