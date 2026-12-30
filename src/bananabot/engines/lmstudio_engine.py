"""
lmstudio_engine.py — the native LM Studio backend, via the `lmstudio` SDK.

Uses the async API (https://lmstudio.ai/docs/python), which buys things the
OpenAI-compatible port can't offer: real model load/unload, a downloaded-model
list that says which models can see images, per-fragment token counts, and a
prediction handle that can be cancelled server-side.

Two prediction paths, because the SDK draws the line there:
  - no tools → `AsyncLLM.respond_stream(...)`, iterated by hand so a stalled
    stream can be detected and cancelled.
  - tools → `AsyncLLM.act(...)`, which owns the multi-round loop itself and
    reports progress through callbacks. Those callbacks are synchronous and
    fire on the SDK's own task, so everything they observe is funnelled
    through one queue and replayed in order on our side (`_ActBridge`).

Config shapes are easy to get wrong here and the SDK fails silently when you
do — unknown keys are dropped, not rejected. Specifically: `contextLength` is
a *load* config field (`LlmLoadModelConfig`), so passing it to
`respond_stream`/`act`, whose `config` is a `LlmPredictionConfig`, does
nothing at all. Context length is therefore set where it belongs, in
`load_model`. Structured output likewise has two spellings: `response_format=`
on `respond_stream`, and `config={"structured": …}` for `act`, which has no
`response_format` parameter. Both need the camelCase `jsonSchema` key — the
snake_case spelling is silently discarded, leaving an unconstrained request.
"""
from __future__ import annotations

import asyncio
import base64
import hashlib
import inspect
import io
import json
from typing import Any, Callable, Optional, get_type_hints

import lmstudio as lms
from lmstudio import Chat

from bananabot.settings.config import config
from bananabot.interfaces.engine import GenerationRequest
from bananabot.engines.stream import StreamAccumulator
from bananabot.log import get_logger
from bananabot.tool_runtime.tool_guard import ToolGuard
from bananabot.tool_runtime.tool_runner import is_tool_failure, run_tool
from bananabot.engines.base import BaseEngine

log = get_logger(__name__)

# Pushed into the fragment queue by the act task's done-callback, so the
# reader stops on completion instead of polling for it.
_DONE = object()


def _structured_setting(response_format: dict | None) -> dict | None:
    """Translate the codebase's engine-agnostic {"name", "schema"} shape into
    the SDK's structured-prediction setting.

    The `jsonSchema` key must be camelCase: the SDK's msgspec structs decode
    by API name, and a `json_schema` key is dropped without complaint,
    yielding a request that asks for "some JSON" with no schema attached.
    """
    if not response_format:
        return None
    return {
        "type": "json",
        "jsonSchema": response_format.get("schema", response_format),
    }


def _image_name(b64: str) -> str:
    """A stable filename for an image, derived from its bytes.

    The SDK caches uploaded files by (name, content hash), and an unnamed
    BytesIO gets a fresh uuid4 on every call — so the same picture would be
    re-uploaded on each request. Hashing the content makes the cache actually
    hit, and the extension gives the server a format hint.
    """
    return f"image-{hashlib.sha256(b64.encode('utf-8')).hexdigest()[:16]}.png"


def _merge_messages(messages: list[Any]) -> list[dict[str, Any]]:
    """Collapse consecutive same-role messages into one entry each.

    Returns plain dicts rather than mutating the ChatMessage objects it was
    given: those belong to the caller and may be reused, so
    appending to their `content`/`images` in place corrupts the conversation
    (and re-merges it again on the next request).

    This is the backend that cannot interleave: `chat.add_user_message(text,
    images=[…])` puts the pictures at one end of the turn whatever order they
    were in. So the flat `content`/`images` views are read here on purpose,
    and the `<IMAGE name>` tags stay in the text where the picture belongs —
    the model is told *where* each one sits even when the transport can't put
    it there, which is more than the old rendering managed anywhere.
    """
    merged: list[dict[str, Any]] = []
    for m in messages:
        role = getattr(m, "role", "user")
        content = getattr(m, "content", "") or ""
        images = list(getattr(m, "images", None) or [])

        if merged and merged[-1]["role"] == role:
            previous = merged[-1]
            previous["content"] = f"{previous['content']}\n\n{content}".strip()
            previous["images"].extend(images)
        else:
            merged.append({"role": role, "content": content, "images": images})
    return merged


def _sampling() -> dict[str, Any]:
    return {} if config.temperature is None else {"temperature": config.temperature}


def _wrap_tool(
    tool: Callable, acc: Any = None, guard: ToolGuard | None = None,
) -> Callable | None:
    """Re-expose a tool as an async callable that routes through `run_tool`.

    `act()` executes tools itself, which would otherwise be the one place in
    the bot where a tool call escapes `tool_runner`: no per-call
    `TOOL_TIMEOUT_SECONDS` budget (so one hung tool holds the channel lock
    for as long as it likes), and failures raised into the SDK instead of
    handed back to the model as text it can react to. The wrapper keeps the
    SDK's schema derivation working — it reads `__name__`, `__doc__`,
    `__annotations__` and `__signature__`, all copied across — while the body
    goes through the same path as every other engine.

    Returns None if the SDK can't describe the tool, so one unusable tool is
    dropped with a warning rather than failing the whole generation.
    """
    name = getattr(tool, "__name__", "tool")

    def outcome(result: str, seconds: float | None, failed: bool) -> str:
        if hasattr(acc, "tool_outcomes"):
            acc.tool_outcomes.append((result, {"name": name, "seconds": seconds, "failed": failed}))
        return result

    async def invoke(**kwargs: Any) -> str:
        if guard is not None and (notice := guard.refuse(name)) is not None:
            return outcome(notice, None, True)
        clock = getattr(acc, "tool_clock", None)
        started = clock() if clock else 0.0
        res = await run_tool(tool, name, kwargs)
        seconds = clock() - started if clock else None
        failed = is_tool_failure(name, res)
        from bananabot.tools.file_collector import drain_all_pending_files

        tool_files = drain_all_pending_files()
        if tool_files and acc is not None and hasattr(acc, "record_tool_files"):
            await acc.record_tool_files(tool_files)
        if guard is not None:
            res = guard.observe(name, kwargs, res, tool)
        return outcome(res, seconds, failed)

    invoke.__name__ = name
    # from_callable() raises on a tool with no docstring; every tool having
    # one is a convention, not something enforced, so guarantee it here.
    invoke.__doc__ = inspect.getdoc(tool) or f"Tool: {name}"

    try:
        # Resolve to real type objects rather than copying possibly-stringized
        # annotations — the SDK would otherwise try to resolve them against
        # this module's globals, where the tool's own imports don't exist.
        hints = get_type_hints(tool, include_extras=True)
    except Exception:
        hints = dict(getattr(tool, "__annotations__", {}) or {})
    hints.pop("return", None)

    signature = getattr(tool, "__signature__", None)
    if signature is None:
        try:
            signature = inspect.signature(tool)
        except Exception:
            signature = None

    if signature is not None:
        invoke.__signature__ = signature
        # The SDK builds its parameter struct from the annotations alone, so
        # an unannotated parameter would simply vanish from the schema and
        # the model would never know to pass it. Defaulting it to `str`
        # matches what the openai engine does with the same tool.
        for param_name, param in signature.parameters.items():
            if param_name in ("self", "cls") or param_name in hints:
                continue
            if param.kind in (param.VAR_POSITIONAL, param.VAR_KEYWORD):
                continue
            hints[param_name] = str

    invoke.__annotations__ = {**hints, "return": str}

    try:
        from lmstudio.json_api import ToolFunctionDef

        # Run the same conversion act() performs internally, including the
        # JSON-schema generation — that is where an unrepresentable parameter
        # type is actually rejected, and doing it here turns "the whole
        # generation dies" into "this one tool isn't offered".
        ToolFunctionDef.from_callable(invoke)._to_llm_tool_def()
    except Exception as exc:
        log.warning(f"Skipping tool {name!r}: LM Studio can't describe it ({exc}).")
        return None

    return invoke


class _ActBridge:
    """Serializes act()'s synchronous callbacks into one ordered queue.

    The SDK calls `on_prediction_fragment`, `on_message` and
    `on_prediction_completed` from its own task, and none of them may await —
    but tool calls have to be announced to Discord, and the reasoning/tool
    trace only reads correctly if reply text, calls and results are recorded
    in the order they actually happened. Routing every callback through a
    single queue gives both: the reader is the only thing that touches the
    accumulator, and it sees events in sequence.

    The queue doubles as the stall detector. Any event resets the idle clock,
    which matters while tools are running: no fragments arrive then, and the
    tool-result event is what stops a slow-but-working tool from looking like
    a dead stream.
    """

    def __init__(self) -> None:
        self.queue: asyncio.Queue[Any] = asyncio.Queue()
        self._loop = asyncio.get_running_loop()

    def _put(self, item: Any) -> None:
        # Callbacks may land on an SDK worker thread; hop back to the loop.
        try:
            self._loop.call_soon_threadsafe(self.queue.put_nowait, item)
        except RuntimeError:
            # Loop already closed — the generation is being torn down anyway.
            pass

    def on_fragment(self, fragment: Any, round_index: int) -> None:
        self._put(("fragment", fragment))

    def on_message(self, message: Any) -> None:
        """Capture tool call requests and their results.

        `role` and `type` are ClassVars on the SDK's msgspec structs, so
        reading them off an instance is well-defined.
        """
        try:
            role = getattr(message, "role", None)
            if role == "assistant":
                calls = []
                for item in getattr(message, "content", None) or []:
                    if getattr(item, "type", None) != "toolCallRequest":
                        continue
                    request = getattr(item, "tool_call_request", None)
                    if request is None:
                        continue
                    calls.append(
                        {
                            "id": getattr(request, "id", None) or "unknown",
                            "name": getattr(request, "name", None) or "unknown",
                            "args": getattr(request, "arguments", None) or {},
                        }
                    )
                if calls:
                    self._put(("calls", calls))
            elif role == "tool":
                for item in getattr(message, "content", None) or []:
                    self._put(
                        (
                            "result",
                            getattr(item, "tool_call_id", None) or "unknown",
                            getattr(item, "content", "") or "",
                        )
                    )
        except Exception as exc:
            log.debug(f"Could not read an act() message: {exc}")

    def on_round_start(self, round_index: int) -> None:
        self._put(("round",))

    def on_round_completed(self, result: Any) -> None:
        self._put(("completed", result))

    def done(self) -> None:
        self._put(_DONE)


class LMStudioEngine(BaseEngine):
    """Native LM Studio backend via the `lmstudio` async SDK."""

    display_name = "LM Studio"

    def reports_loaded_status(self) -> bool:
        return True

    # ── Lifecycle ─────────────────────────────────────────────────────────

    def configure(self) -> None:
        lms.configure_default_client(config.chat.host)

    async def create_client(self) -> Any:
        client = lms.AsyncClient(api_host=config.chat.host)
        await client.__aenter__()
        return client

    async def close_client(self, client: Any) -> None:
        await client.__aexit__(None, None, None)

    async def is_reachable(self, client: Any) -> bool:
        try:
            return await lms.AsyncClient.is_valid_api_host(config.chat.host)
        except Exception:
            return False

    async def _session(self, client: Any):
        """Yield an LLM session, opening a throwaway client if needed.

        /admin panel and autocomplete call the listing methods without a
        client, so those paths get their own short-lived connection.
        """
        if client is not None:
            return client, None
        owned = lms.AsyncClient(api_host=config.chat.host)
        await owned.__aenter__()
        return owned, owned

    # ── Models ────────────────────────────────────────────────────────────

    @staticmethod
    def _model_id(model: Any) -> str:
        return getattr(
            model, "identifier", getattr(model, "model_key", getattr(model, "path", ""))
        )

    async def _downloaded(self, client: Any) -> list[Any]:
        active, owned = await self._session(client)
        try:
            return list(await active.llm.list_downloaded())
        finally:
            if owned is not None:
                await owned.__aexit__(None, None, None)

    async def list_available_models(self, client: Any) -> list[str]:
        try:
            models = await self._downloaded(client)
        except Exception as exc:
            log.error(f"Could not list available models: {exc}")
            return []

        return [mid for m in models if (mid := self._model_id(m))]

    async def list_loaded_models(self, client: Any) -> list[str]:
        active, owned = await self._session(client)
        try:
            models = await active.llm.list_loaded()
            return [m.identifier for m in models]
        except Exception as exc:
            log.error(f"Could not list loaded models: {exc}")
            return []
        finally:
            if owned is not None:
                await owned.__aexit__(None, None, None)

    @staticmethod
    def _model_vision(models: list[Any]) -> dict[str, bool]:
        # The SDK reports this per downloaded model, both ways, so nothing is
        # left unknown here.
        return {
            mid: bool(getattr(m, "vision", False))
            for m in models
            if (mid := LMStudioEngine._model_id(m))
        }

    async def discover_model_vision(self, client: Any) -> dict[str, bool]:
        return self._model_vision(await self._downloaded(client))

    # No `default_model` override: `list_loaded_models` already reports what
    # LM Studio has resident, which is all generation.resolve_model wants.
    # This used to pre-load the first downloaded model when nothing was in
    # memory, so that `context_length` applied instead of LM Studio's JIT
    # defaults. Loading is /admin load's job now, and that path sets the
    # context length properly.

    async def load_model(self, client: Any, model: str) -> None:
        # contextLength belongs to the *load* config — this is the only place
        # it has any effect (see the module docstring).
        load_cfg: dict[str, Any] = {}
        if (length := config.context_length) is not None:
            load_cfg["contextLength"] = length
        await client.llm.model(model, config=load_cfg)

    async def unload_model(self, client: Any, model: str) -> Optional[str]:
        handle = await client.llm.model(model)
        await handle.unload()
        return None

    # ── Presentation ──────────────────────────────────────────────────────

    def connection_error_hint(self) -> str:
        return (
            f"Can't reach LM Studio at {config.chat.host}. "
            "Is it running with the local server enabled?"
        )

    def describe(self) -> str:
        return f"LM Studio ({config.chat.host})"

    # ── Generation ────────────────────────────────────────────────────────

    async def _build_chat(
        self, request: GenerationRequest, acc: StreamAccumulator
    ) -> Chat:
        chat = Chat(request.system_prompt)

        for message in _merge_messages(request.messages):
            role, content, images = (
                message["role"],
                message["content"],
                message["images"],
            )
            if role == "assistant":
                chat.add_assistant_response(content)
            elif role == "system":
                chat.add_system_prompt(content)
            elif images:
                handles = [
                    await request.client.prepare_image(
                        io.BytesIO(base64.b64decode(b64)), _image_name(b64)
                    )
                    for b64 in images
                ]
                chat.add_user_message(content, images=handles)
                acc.used_vision = True
            else:
                chat.add_user_message(content)

        return chat

    async def _generate(
        self, request: GenerationRequest, acc: StreamAccumulator
    ) -> None:
        if request.enable_thinking is False:
            # No generation-side switch exists in the SDK. LlmPredictionConfig
            # only has `reasoningParsing` (enabled/startString/endString),
            # which decides whether the SDK *splits* the reasoning out of the
            # reply — the model produces it either way. Say so once rather
            # than silently pretending the request was honoured.
            log.debug(
                "LM Studio has no enable_thinking equivalent; the model will "
                "reason as its template dictates."
            )

        acc.temperature = config.temperature
        chat = await self._build_chat(request, acc)
        model = await request.client.llm.model(request.model_id)

        guard = ToolGuard()
        tools = [
            wrapped
            for tool in (request.tools or [])
            if (wrapped := _wrap_tool(tool, acc, guard)) is not None
        ]

        if tools:
            await self._generate_with_tools(request, acc, model, chat, tools)
        else:
            await self._generate_plain(request, acc, model, chat)

    async def _generate_plain(
        self,
        request: GenerationRequest,
        acc: StreamAccumulator,
        model: Any,
        chat: Chat,
    ) -> None:
        """Single-turn prediction with no tools."""
        acc.begin_round()
        stream = await model.respond_stream(
            chat, response_format=_structured_setting(request.response_format),
            config=_sampling() or None,
        )

        # Publishing the handle lets /ftg cancel server-side instead of just
        # cancelling this task, so the model actually stops generating.
        self._set_cancel_handle(request.channel_id, stream)

        # Iterated by hand rather than with `async for` so each fragment
        # carries its own idle deadline — a stalled stream never reaches the
        # loop body at all, so a check inside it could only fire once the
        # model resumed, which is exactly when it isn't needed.
        iterator = stream.__aiter__()
        try:
            while True:
                try:
                    async with asyncio.timeout(acc.idle_timeout):
                        fragment = await iterator.__anext__()
                except asyncio.TimeoutError:
                    log.warning(
                        f"{acc.model_id} produced nothing for {acc.idle_timeout:.0f}s "
                        f"after {acc.token_count} tokens; cancelling the prediction."
                    )
                    acc.timed_out = True
                    await stream.cancel()
                    break
                except StopAsyncIteration:
                    break

                self._consume_fragment(acc, fragment)
                await acc.push()
                if acc.looping:
                    await stream.cancel()
                    break
        finally:
            self._clear_cancel_handle(request.channel_id)

        if not acc.timed_out:
            self._adopt_stats(acc, getattr(stream, "stats", None))
            self._adopt_model(acc, getattr(stream, "model_info", None))
        acc.end_round()

    async def _generate_with_tools(
        self,
        request: GenerationRequest,
        acc: StreamAccumulator,
        model: Any,
        chat: Chat,
        tools: list[Callable],
    ) -> None:
        """Multi-round tool-calling prediction, driven by the SDK's act()."""
        bridge = _ActBridge()

        # act() has no response_format parameter; structured output rides on
        # the prediction config instead.
        prediction_config: dict[str, Any] = _sampling()
        structured = _structured_setting(request.response_format)
        if structured:
            prediction_config["structured"] = structured

        task = asyncio.create_task(
            model.act(
                chat,
                tools=tools,
                # None, not a number: act() runs an unbounded round counter
                # when no limit is given (lmstudio.async_api), so the model
                # keeps calling tools until it stops asking — matching the
                # other engines. The idle timeout in _drain and /ftg are what
                # end a runaway.
                max_prediction_rounds=None,
                config=prediction_config or None,
                on_prediction_fragment=bridge.on_fragment,
                on_message=bridge.on_message,
                on_round_start=bridge.on_round_start,
                on_prediction_completed=bridge.on_round_completed,
            )
        )
        task.add_done_callback(lambda _: bridge.done())

        try:
            await self._drain(acc, bridge, task)
        finally:
            if not task.done():
                task.cancel()
            # Surface a failure from act() itself (a tool the SDK refused, a
            # dropped websocket) rather than finishing quietly on a partial
            # reply — but never let teardown mask the /ftg cancellation that
            # brought us here.
            try:
                await task
            except asyncio.CancelledError:
                if not (acc.timed_out or acc.looping):
                    raise

    async def _drain(
        self, acc: StreamAccumulator, bridge: _ActBridge, task: asyncio.Task
    ) -> None:
        """Replay act()'s callback events in order, on this task."""
        while True:
            try:
                async with asyncio.timeout(acc.idle_timeout):
                    event = await bridge.queue.get()
            except asyncio.TimeoutError:
                log.warning(
                    f"{acc.model_id} produced nothing for {acc.idle_timeout:.0f}s "
                    f"after {acc.token_count} tokens; abandoning the act loop."
                )
                acc.timed_out = True
                task.cancel()
                return

            if event is _DONE:
                return

            kind = event[0]
            if kind == "fragment":
                self._consume_fragment(acc, event[1])
                await acc.push()
                if acc.looping:
                    task.cancel()
                    return
            elif kind == "calls":
                calls = event[1]
                acc.record_calls(calls)
            elif kind == "result":
                self._record_act_result(acc, event[1], event[2])
            elif kind == "round":
                acc.begin_round()
            elif kind == "completed":
                result = event[1]
                self._adopt_stats(acc, getattr(result, "stats", None), rate=False)
                self._adopt_model(acc, getattr(result, "model_info", None))
                acc.end_round()

    @staticmethod
    def _record_act_result(acc: StreamAccumulator, call_id: str, content: str) -> None:
        # act() hands the tool's return back JSON-encoded. A result no tool run
        # produced is the SDK refusing the call (unknown tool, bad arguments).
        for i, (result, outcome) in enumerate(acc.tool_outcomes):
            if content in (result, json.dumps(result, ensure_ascii=False)):
                del acc.tool_outcomes[i]
                acc.record_result(call_id, content, **outcome)
                return
        acc.record_result(call_id, content, failed=True)

    @staticmethod
    def _consume_fragment(acc: StreamAccumulator, fragment: Any) -> None:
        """Route one prediction fragment to the right channel.

        `reasoning_type` is one of none/reasoning/reasoningStartTag/
        reasoningEndTag. Only "reasoning" carries reasoning *text* — the tag
        variants mark where the channel opens and closes, and their content
        is the delimiter itself, which would otherwise be shown to the user
        as part of the thinking trace.
        """
        reasoning_type = getattr(fragment, "reasoning_type", "none")
        content = getattr(fragment, "content", "") or ""
        # tokensCount is the server's own count for this fragment; a fragment
        # is not one token, so tallying fragments undercounts badly.
        tokens = getattr(fragment, "tokens_count", None) or 0

        if reasoning_type == "reasoning":
            acc.add_reasoning(content, tokens)
        elif reasoning_type == "reasoningStartTag":
            acc.begin_reasoning(tokens)
        elif reasoning_type == "reasoningEndTag":
            acc.end_reasoning()
        else:
            acc.add_reply(content, tokens)

    @staticmethod
    def _adopt_model(acc: StreamAccumulator, model_info: Any) -> None:
        served = getattr(model_info, "identifier", None)
        if isinstance(served, str) and served:
            acc.served_model = served

    @staticmethod
    def _adopt_stats(acc: StreamAccumulator, stats: Any, *, rate: bool = True) -> None:
        """Prefer the server's prediction stats over anything counted here."""
        if stats is None:
            return
        acc.report_usage(
            input_tokens=getattr(stats, "prompt_tokens_count", None),
            output_tokens=getattr(stats, "predicted_tokens_count", None),
        )
        stopped = getattr(stats, "stop_reason", None)
        if isinstance(stopped, str):
            acc.stop_reason = stopped
        # One round's rate says nothing of a whole tool chain.
        measured = getattr(stats, "tokens_per_second", None) if rate else None
        if measured:
            acc.reported_tokens_per_second = float(measured)
