"""
openai_engine.py — the OpenAI-compatible REST backend.

Talks plain HTTP to anything that speaks the OpenAI chat-completions API:
Unsloth Studio (https://unsloth.ai/docs/basics/api), vLLM, llama.cpp's
llama-server, LM Studio's own OpenAI-compatible port. No SDK-specific
handles, so the same code covers all of them — which also means it can't
assume any of the optional parts of the spec are implemented. Everything
beyond `model`/`messages`/`stream` is therefore requested optimistically and
dropped on a 400 that names it (see `_DEGRADATIONS`), so one server's missing
feature degrades that request instead of failing it.

Unsloth-specific notes:
  - Auth is a bearer token (`sk-unsloth-…`), which is just `INFERENCE_API_KEY`.
  - `GET /v1/models` lists the loaded models; there is no load/unload
    endpoint, hence the JIT-warm in `load_model` and the caveat in
    `unload_model`.
  - Unsloth also exposes an Anthropic-shaped `/v1/messages` and server-side
    tools (`enable_tools`); neither is used here — tools run in this process
    via `tool_runner.run_tool` so they get the same timeout, threading and
    cancellation semantics as every other engine.
"""
from __future__ import annotations

import asyncio
import base64
import inspect
import io
import json
from typing import (
    Annotated,
    Any,
    Callable,
    Optional,
    get_args,
    get_origin,
    get_type_hints,
)

from openai import AsyncOpenAI, BadRequestError

from bananabot.config import config
from bananabot.engines import GenerationRequest, InferenceEngine, StreamAccumulator
from bananabot.log import get_logger
from bananabot.tool_runner import run_tool

log = get_logger(__name__)

# How many times the model may call tools and be given the results back
# before it has to answer with what it has.
MAX_TOOL_ROUNDS = 5


# ── Tool schema conversion ────────────────────────────────────────────────────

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
        schema["items"] = (
            _json_schema_for_annotation(args[0]) if args else {"type": "string"}
        )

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
                "parameters": raw_schema.get("parameters")
                or {"type": "object", "properties": {}},
            },
        }

    name = getattr(func, "__name__", "tool")
    doc = inspect.getdoc(func) or ""
    description = doc or f"Tool: {name}"
    arg_descriptions = _parse_docstring_args(doc)

    # A signature may have been attached explicitly (MCP tools, custom wrappers).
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
                annotated_desc = next(
                    (m for m in args[1:] if isinstance(m, str)), None
                )

            prop = _json_schema_for_annotation(annotation)
            prop["description"] = (
                annotated_desc
                or arg_descriptions.get(param_name)
                or f"Parameter {param_name}"
            )
            properties[param_name] = prop

            if param.default is inspect.Parameter.empty:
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


# ── Payload helpers ───────────────────────────────────────────────────────────


def _image_data_url(b64: str) -> str:
    """Build a data: URL for a base64-encoded image, re-encoded to a format
    every OpenAI-compatible backend can decode. Many local servers (e.g.
    llama-server's stb_image-based loader) can't handle WebP, animated GIF,
    CMYK JPEG, or 16-bit PNG, so passing the original bytes through
    (correctly labeled or not) can still fail to load. Re-encoding to PNG
    (when alpha is needed) or JPEG sidesteps all of that."""
    try:
        from PIL import Image

        img = Image.open(io.BytesIO(base64.b64decode(b64)))
        img.load()

        buf = io.BytesIO()
        if img.mode in ("RGBA", "LA") or (
            img.mode == "P" and "transparency" in img.info
        ):
            img.convert("RGBA").save(buf, format="PNG")
            mime = "image/png"
        else:
            img.convert("RGB").save(buf, format="JPEG", quality=92)
            mime = "image/jpeg"
        encoded = base64.b64encode(buf.getvalue()).decode("utf-8")
        return f"data:{mime};base64,{encoded}"
    except Exception as exc:
        log.warning(f"Failed to re-encode image for the openai engine; sending as-is: {exc}")
        return f"data:image/jpeg;base64,{b64}"


def _response_format_for_level(schema: dict | None, level: int) -> dict | None:
    """Build the OpenAI-shaped response_format for a given degrade level.

    `schema` is the engine-agnostic {"name": ..., "schema": ...} shape used
    across the codebase (see cogs/tldr.py). Level 2 asks for a fully
    constrained json_schema; level 1 falls back to a plain json_object (no
    schema — older llama.cpp builds reject the "json_schema" type); level 0
    disables structured output entirely.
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


def _safe_args(raw: Any) -> dict[str, Any]:
    """Parse a streamed tool-call argument blob, tolerating malformed JSON.

    Models truncated mid-call, or ones that emit a bare string instead of an
    object, must not take the generation down — an empty dict lets the tool
    report its own "missing argument" error back to the model instead.
    """
    if isinstance(raw, dict):
        return raw
    try:
        parsed = json.loads(raw) if raw else {}
    except Exception:
        return {}
    return parsed if isinstance(parsed, dict) else {}


def _error_field(exc: BadRequestError, key: str) -> str:
    body = getattr(exc, "body", None) or {}
    error = body.get("error", {}) if isinstance(body, dict) else {}
    value = error.get(key) if isinstance(error, dict) else None
    return str(value or "")


def _rejected_tools(exc: BadRequestError) -> bool:
    """The loaded model/chat-template doesn't support tool calling."""
    if _error_field(exc, "param") == "tools":
        return True
    msg = str(exc).lower()
    return "tool" in msg and ("template" in msg or "unsupported" in msg)


def _rejected_response_format(exc: BadRequestError) -> bool:
    """The server objected to response_format itself (e.g. an older
    llama.cpp build that only accepts "text"/"json_object")."""
    if _error_field(exc, "param") == "response_format":
        return True
    return "response_format" in str(exc).lower()


def _rejected_thinking(exc: BadRequestError) -> bool:
    """The server doesn't understand however we asked it to skip reasoning."""
    if _error_field(exc, "param") in ("chat_template_kwargs", "enable_thinking"):
        return True
    msg = str(exc).lower()
    return "chat_template_kwargs" in msg or "enable_thinking" in msg


def _rejected_stream_options(exc: BadRequestError) -> bool:
    """The server doesn't implement `stream_options` (usage reporting)."""
    if _error_field(exc, "param") == "stream_options":
        return True
    return "stream_options" in str(exc).lower()


def _context_length_exceeded(exc: BadRequestError) -> bool:
    """The prompt doesn't fit the model's context window."""
    if _error_field(exc, "code") == "context_length_exceeded":
        return True
    msg = str(exc).lower()
    return "context" in msg and (
        "exceed" in msg or "too long" in msg or "too many tokens" in msg
    )


async def list_openai_models(client: Optional[AsyncOpenAI] = None) -> list[str]:
    """Fetch the list of models the endpoint is serving.

    `client` is optional because /status and /admin's autocomplete ask
    without one; a short-lived client is opened and closed for those.
    """
    own_client = client is None
    if own_client:
        client = AsyncOpenAI(
            api_key=config.inference_api_key,
            base_url=config.inference_base_url,
            timeout=30.0,
        )
    try:
        response = await client.models.list()
        return [m.id for m in response.data]
    except Exception as exc:
        log.error(f"Could not list OpenAI models: {exc}")
        return []
    finally:
        if own_client:
            try:
                await client.close()
            except Exception:
                pass


class OpenAIEngine(InferenceEngine):
    """OpenAI-compatible REST backend (Unsloth, vLLM, llama.cpp, …)."""

    # ── Lifecycle ─────────────────────────────────────────────────────────

    async def create_client(self) -> Any:
        import httpx

        # Per-operation HTTP timeout, kept above the idle budget so this
        # module's stall detection is what decides when a quiet generation is
        # over, not httpx.
        timeout = httpx.Timeout(
            config.stream_idle_timeout_seconds + 30.0, connect=10.0
        )

        # Connection reuse is off by default. Every request shares one client,
        # so with keep-alive the connection that just carried an SSE stream is
        # the one the next request gets — including round 2 of a tool call,
        # issued immediately after round 1's stream closed. A backend that
        # doesn't cleanly serve a second request on such a connection accepts
        # the socket and never answers, which is indistinguishable from a hung
        # model. Against a local endpoint a fresh TCP handshake per request
        # costs nothing worth measuring.
        limits = (
            httpx.Limits(max_connections=100, max_keepalive_connections=20)
            if config.inference_http_keepalive
            else httpx.Limits(max_connections=100, max_keepalive_connections=0)
        )

        return AsyncOpenAI(
            api_key=config.inference_api_key,
            base_url=config.inference_base_url,
            http_client=httpx.AsyncClient(timeout=timeout, limits=limits),
        )

    async def close_client(self, client: Any) -> None:
        await client.close()

    async def is_reachable(self, client: Any) -> bool:
        try:
            if client is None:
                return bool(await list_openai_models())
            await client.with_options(timeout=5.0).models.list()
            return True
        except Exception:
            return False

    # ── Models ────────────────────────────────────────────────────────────

    async def list_available_models(self, client: Any) -> list[str]:
        return await list_openai_models(client)

    async def list_loaded_models(self, client: Any) -> list[str]:
        # /v1/models reports what the server is actually serving, so
        # "available" and "loaded" are the same list here.
        return await list_openai_models(client)

    async def default_model(self, client: Any) -> Optional[str]:
        # A generic OpenAI-compatible server has no "no model loaded" state to
        # report: /v1/models lists what it serves, and if it lists anything at
        # all the first entry is as good a default as any. Refusing instead
        # would mean refusing forever, since no /admin load can change it.
        available = await list_openai_models(client)
        return available[0] if available else None

    async def refresh_model_capabilities(self, client: Any) -> None:
        """No vision-discovery endpoint exists on a generic OpenAI-compatible
        server, so nothing is tracked. The startup call is used instead to
        notice a backend that is really Unsloth Studio: it answers
        `GET /v1/status`, and `INFERENCE_ENGINE=unsloth` gets real model
        load/unload and server-side cancellation out of the same endpoint.
        """
        if type(self) is not OpenAIEngine:
            return  # a subclass already knows what it's talking to

        import httpx

        try:
            async with httpx.AsyncClient(timeout=5.0) as probe:
                response = await probe.get(
                    f"{config.inference_base_url}/status",
                    headers={"Authorization": f"Bearer {config.inference_api_key}"},
                )
            if response.status_code != 200:
                return
            if "active_model" not in (response.json() or {}):
                return
        except Exception:
            return

        log.info(
            f"{config.inference_base_url} looks like Unsloth Studio. Setting "
            "INFERENCE_ENGINE=unsloth enables real model load/unload and "
            "server-side cancellation instead of the generic fallbacks."
        )

    async def load_model(self, client: Any, model: str) -> None:
        # No standard "load" endpoint — a minimal completion forces the
        # backend to JIT-load it, and surfaces a bad model id as an error.
        await client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": "hi"}],
            max_tokens=1,
        )

    async def unload_model(self, client: Any, model: str) -> Optional[str]:
        return (
            f"Cleared `{model}` as the active model, but the OpenAI-compatible backend has no "
            "standard unload endpoint — whether VRAM is actually freed depends on your "
            "server. Check its own UI/API if it needs a manual unload."
        )

    # ── Presentation ──────────────────────────────────────────────────────

    def connection_error_hint(self) -> str:
        return (
            f"⚠️ Can't reach API endpoint at `{config.inference_base_url}`. "
            "Please check your network or credentials."
        )

    def describe(self) -> str:
        return f"OpenAI API ({config.inference_base_url})"

    # ── Generation ────────────────────────────────────────────────────────

    def thinking_fields(self, enable_thinking: bool | None) -> dict[str, Any]:
        """How to ask *this* backend to skip the reasoning pass.

        There is no field for this in the OpenAI spec, so the portable form is
        `chat_template_kwargs`, which vLLM and llama.cpp forward into the Jinja
        chat template — where a Qwen3/GLM-style template reads `enable_thinking`
        and emits an empty reasoning block instead of an open one.

        It only works where all three line up: the server forwards the kwargs,
        and the model's template reads that particular name. Reasoning-native
        models (R1 distills, QwQ) have no such branch and will think anyway,
        which is why this is best-effort and dropped on rejection rather than
        being allowed to fail the request.
        """
        if enable_thinking is None:
            return {}
        return {"chat_template_kwargs": {"enable_thinking": enable_thinking}}

    async def _generate(
        self, request: GenerationRequest, acc: StreamAccumulator
    ) -> None:
        acc.used_vision = request.has_images

        payload = _Payload(request, self.thinking_fields(request.enable_thinking))
        tool_map = {
            getattr(t, "__name__", "tool"): t for t in (request.tools or [])
        }

        for round_index in range(1, MAX_TOOL_ROUNDS + 1):
            calls = await self._run_round(acc, payload, round_index)
            if acc.timed_out or not calls:
                break

            acc.record_calls(calls)
            await acc.announce_calls(calls)

            for call in calls:
                result = await run_tool(
                    tool_map.get(call["name"]), call["name"], call["args"]
                )
                acc.record_result(call["id"], result)
                payload.add_tool_result(call["id"], result)
        else:
            # Fell out of the loop still wanting tools. Rather than returning
            # whatever half-thought was on screen, tell the model the tools
            # are gone and let it answer from what it already gathered.
            log.warning(
                f"{acc.model_id} still requesting tools after {MAX_TOOL_ROUNDS} rounds; "
                "asking it to answer with what it has."
            )
            payload.disable_tools()
            payload.add_user_note(
                "You have reached the tool call limit. Answer now using the "
                "results you already have, without calling any more tools."
            )
            await self._run_round(acc, payload, MAX_TOOL_ROUNDS + 1)

    async def _run_round(
        self,
        acc: StreamAccumulator,
        payload: "_Payload",
        round_index: int,
    ) -> list[dict]:
        """Open one streamed completion and read it to the end.

        Returns the tool calls the model asked for (empty if it just answered).
        """
        stream = await self._open_stream(acc, payload)
        if stream is None:
            return []

        collected: dict[Any, dict[str, Any]] = {}
        assistant_content = ""
        stream_iter = stream.__aiter__()

        try:
            while True:
                # Iterated by hand rather than with `async for` so each chunk
                # carries its own idle deadline — a stalled stream never
                # reaches the loop body at all, so a check inside it could
                # only ever fire once the model resumed.
                try:
                    chunk = await asyncio.wait_for(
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

                # The usage-bearing final chunk (stream_options) has no choices.
                usage = getattr(chunk, "usage", None)
                if usage is not None:
                    acc.report_tokens(getattr(usage, "completion_tokens", 0) or 0)

                if not chunk.choices:
                    continue
                delta = chunk.choices[0].delta
                if delta is None:
                    continue

                # Separated reasoning channel, where the backend exposes one
                # (DeepSeek-style `reasoning_content`, Ollama-style `reasoning`).
                reasoning_delta = getattr(delta, "reasoning_content", None) or getattr(
                    delta, "reasoning", None
                )
                if reasoning_delta:
                    acc.add_reasoning(reasoning_delta)

                if delta.content:
                    assistant_content += delta.content
                    acc.add_reply(delta.content)

                if delta.tool_calls:
                    _merge_tool_call_deltas(collected, delta.tool_calls)

                await acc.push()
        finally:
            # Hang up regardless of how the read loop ended (clean finish,
            # timeout, or a cancelled task from /ftg). OpenAI-compatible chat
            # completions have no cancel endpoint, so closing the HTTP
            # response *is* the cancel signal — llama.cpp, vLLM and friends
            # drop a request whose client went away. Leaving the stream for
            # the GC instead keeps the backend generating tokens nobody will
            # read, which is what makes the *next* request look stuck too.
            await _abort_stream(stream)

        if acc.timed_out or not collected:
            return []

        calls = _finalize_tool_calls(collected, round_index)
        payload.add_assistant_tool_calls(assistant_content, calls)
        return calls

    async def _open_stream(
        self, acc: StreamAccumulator, payload: "_Payload"
    ) -> Any | None:
        """Create the streamed completion, degrading the request on rejection.

        Each 400 that names a specific part of the payload drops just that
        part and retries, so a server missing one optional feature costs the
        request that feature rather than the whole answer.
        """
        while True:
            try:
                return await asyncio.wait_for(
                    payload.create(acc.model_id), timeout=acc.idle_timeout
                )
            except asyncio.TimeoutError:
                log.warning(
                    f"{acc.model_id} did not start responding within "
                    f"{acc.idle_timeout:.0f}s; giving up."
                )
                acc.timed_out = True
                return None
            except BadRequestError as exc:
                if not payload.degrade(exc, acc.model_id):
                    raise


def _merge_tool_call_deltas(
    collected: dict[Any, dict[str, Any]], deltas: list[Any]
) -> None:
    """Reassemble streamed tool calls, which arrive a few characters at a time.

    Keyed by the delta's `index` where the server sends one. Some backends
    omit it entirely; falling back to the call id (and then to positional
    order) keeps parallel calls from being merged into one mangled call.
    """
    for tc in deltas:
        key = getattr(tc, "index", None)
        if key is None:
            key = getattr(tc, "id", None) or len(collected)

        entry = collected.setdefault(key, {"id": "", "name": "", "arguments": ""})
        if getattr(tc, "id", None):
            entry["id"] = tc.id
        function = getattr(tc, "function", None)
        if function is not None:
            if getattr(function, "name", None):
                entry["name"] = function.name
            if getattr(function, "arguments", None):
                entry["arguments"] += function.arguments


def _finalize_tool_calls(
    collected: dict[Any, dict[str, Any]], round_index: int
) -> list[dict]:
    """Turn reassembled deltas into calls with usable ids and parsed args.

    Some backends stream tool calls without ever sending an id. An empty id
    still has to round-trip to the tool result that answers it, so it gets a
    synthetic one rather than pairing "" with "".
    """
    calls: list[dict] = []
    for position, entry in enumerate(collected.values()):
        call_id = entry["id"] or f"call_{round_index}_{position}"
        calls.append(
            {
                "id": call_id,
                "name": entry["name"] or "unknown",
                "args": _safe_args(entry["arguments"]),
                "raw_arguments": entry["arguments"],
            }
        )
    return calls


async def _abort_stream(stream: Any) -> None:
    """Close an in-flight streamed completion.

    Shielded because this also runs while the surrounding task is itself
    being cancelled (/ftg), where a bare `await` would be cancelled before
    the connection ever got closed.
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


class _Payload:
    """The request body across a multi-round generation.

    Owns the conversation as it grows (assistant tool calls, tool results)
    and the degrade state for every optional field, so `_run_round` can just
    ask for a stream without tracking which features this server turned out
    not to have.
    """

    def __init__(
        self, request: GenerationRequest, thinking: dict[str, Any] | None = None
    ) -> None:
        self._client = request.client
        self._schema = request.response_format
        # Non-standard fields a subclass wants on the wire (see
        # GenerationRequest.extra_body). Applied last in build(), but never
        # over a key this class manages itself.
        self._extra = dict(request.extra_body)
        # Kept apart from _extra so the degrade ladder can drop exactly this
        # and keep the rest (a cancel_id must survive a rejected thinking hint).
        self._thinking = dict(thinking or {})

        self.messages: list[dict[str, Any]] = [
            {"role": "system", "content": request.system_prompt}
        ]
        for m in request.messages:
            self.messages.append(_format_message(m))

        self.tools: list[dict[str, Any]] | None = None
        if request.tools:
            self.tools = [func_to_openai_tool(t) for t in request.tools]

        # Degrade levels: each drops one optional feature when the server
        # rejects it. `format_level` is 2 (json_schema) → 1 (json_object) → 0.
        self.format_level = 2 if self._schema else 0
        self.want_tools = bool(self.tools)
        self.want_usage = True
        self.want_thinking = bool(self._thinking)

    def build(self, model_id: str) -> dict[str, Any]:
        kwargs: dict[str, Any] = {
            "model": model_id,
            "messages": self.messages,
            "stream": True,
        }
        if self.tools and self.want_tools:
            kwargs["tools"] = self.tools
        response_format = _response_format_for_level(self._schema, self.format_level)
        if response_format:
            kwargs["response_format"] = response_format
        if self.want_usage:
            # Gets a final chunk carrying real token counts, so the footer
            # reports the server's numbers instead of a delta tally.
            kwargs["stream_options"] = {"include_usage": True}
        extra = dict(self._extra)
        if self.want_thinking:
            extra.update(self._thinking)
        if extra:
            # `create()` has a closed signature, so a non-standard field can
            # only reach the wire through extra_body — passing it as a keyword
            # is a TypeError, not a request the server gets to reject.
            kwargs["extra_body"] = extra
        return kwargs

    def create(self, model_id: str) -> Any:
        return self._client.chat.completions.create(**self.build(model_id))

    def degrade(self, exc: BadRequestError, model_id: str) -> bool:
        """Drop whatever the server just rejected. False if nothing can be."""
        if self.want_tools and _rejected_tools(exc):
            log.warning(
                f"Model {model_id} doesn't support tool calling; retrying without tools."
            )
            self.want_tools = False
            return True

        if self.want_thinking and _rejected_thinking(exc):
            log.warning(
                f"{model_id}'s backend rejected the thinking hint "
                f"{self._thinking!r}; it will reason as it normally does."
            )
            self.want_thinking = False
            return True

        if self.want_usage and _rejected_stream_options(exc):
            log.warning(
                f"{model_id}'s backend rejected stream_options; "
                "token counts will be estimated from the stream."
            )
            self.want_usage = False
            return True

        if self.format_level > 0 and _rejected_response_format(exc):
            self.format_level -= 1
            log.warning(
                f"Model {model_id} rejected the requested response_format; "
                f"downgrading to level {self.format_level}."
            )
            return True

        # Keep the system prompt (index 0) and the most recent message (the
        # actual request); drop the oldest context message first.
        if _context_length_exceeded(exc) and len(self.messages) > 2:
            dropped = self.messages.pop(1)
            log.warning(
                f"Context too long for {model_id}; dropped oldest message "
                f"({dropped.get('role')}) and retrying with {len(self.messages)} left."
            )
            return True

        return False

    def add_assistant_tool_calls(self, content: str, calls: list[dict]) -> None:
        self.messages.append(
            {
                "role": "assistant",
                # The spec allows null content on a tool-call-only assistant
                # message, but chat templates that interpolate it directly
                # (llama.cpp-derived servers among them) can choke on None
                # where they expect a string. Empty string means the same
                # thing and survives templating.
                "content": content or "",
                "tool_calls": [
                    {
                        "id": call["id"],
                        "type": "function",
                        "function": {
                            "name": call["name"],
                            "arguments": call["raw_arguments"] or "{}",
                        },
                    }
                    for call in calls
                ],
            }
        )

    def add_tool_result(self, call_id: str, content: str) -> None:
        self.messages.append(
            {"role": "tool", "tool_call_id": call_id, "content": content}
        )

    def add_user_note(self, text: str) -> None:
        self.messages.append({"role": "user", "content": text})

    def disable_tools(self) -> None:
        self.want_tools = False


def _format_message(message: Any) -> dict[str, Any]:
    """Render one ChatMessage as an OpenAI message object."""
    role = getattr(message, "role", "user")
    content = getattr(message, "content", "")
    images = getattr(message, "images", None) or []

    if role != "user" or not images:
        return {"role": role, "content": content}

    parts: list[dict[str, Any]] = [{"type": "text", "text": content}]
    for b64 in images:
        parts.append(
            {"type": "image_url", "image_url": {"url": _image_data_url(b64)}}
        )
    return {"role": role, "content": parts}
