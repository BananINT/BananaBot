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
import collections
import json
import re
from typing import Any, Callable, Optional

from openai import AsyncOpenAI, BadRequestError

from bananabot.config import config
from bananabot.context import ImageSegment
from bananabot.engine_payloads import describe_tool, prepare_image
from bananabot.engines import GenerationRequest, InferenceEngine, StreamAccumulator
from bananabot.log import get_logger
from bananabot.tool_runner import run_tool

log = get_logger(__name__)

# Diffusion is slow, and slower still on the first call after a load. Well
# past config.tool_timeout_seconds, which is sized for a web fetch — the tool
# passes this as its own budget rather than inheriting that one.
IMAGE_TIMEOUT_SECONDS = 300.0


def _error_detail(response: Any) -> str:
    """The human-readable half of an error body, whichever shape it took.

    FastAPI backends (Unsloth) use `{"detail": ...}`, OpenAI uses
    `{"error": {"message": ...}}`, and a proxy in between may send neither.
    """
    try:
        body = response.json()
    except Exception:
        return (response.text or "").strip()[:300]
    if isinstance(body, dict):
        detail = body.get("detail")
        if isinstance(detail, str):
            return detail
        if isinstance(detail, dict) and isinstance(detail.get("message"), str):
            return detail["message"]
        error = body.get("error")
        if isinstance(error, dict) and isinstance(error.get("message"), str):
            return error["message"]
    return str(body)[:300]


def strip_continuation_overlap(tail: str, new_text: str) -> str:
    """If new_text begins with words that already ended tail, trim them so text flows seamlessly."""
    if not tail or not new_text:
        return new_text
    clean_tail = tail.rstrip()
    max_check = min(len(clean_tail), len(new_text), 120)
    for length in range(max_check, 2, -1):
        if clean_tail.endswith(new_text[:length]):
            return new_text[length:]
    return new_text


# ── Tool schema conversion ────────────────────────────────────────────────────

def func_to_openai_tool(func: Callable) -> dict[str, Any]:
    """Wrap a tool's shared schema in OpenAI's function-tool envelope."""
    tool = describe_tool(func)
    return {
        "type": "function",
        "function": {
            "name": tool.name,
            "description": tool.description,
            "parameters": tool.parameters,
        },
    }


# ── Payload helpers ───────────────────────────────────────────────────────────


def _image_data_url(b64: str) -> str | None:
    """Build a data: URL for an image, in the shape OpenAI content parts want.
    None for an image nothing can decode — see `prepare_image`."""
    image = prepare_image(b64)
    if image is None:
        return None
    return f"data:{image.media_type};base64,{image.data}"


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


def _rejected_images(exc: BadRequestError) -> bool:
    """The server won't take the pictures in this request.

    Two different refusals, one remedy. A backend that guards its vision
    models rejects a picture sent to a text-only one outright — Unsloth
    Studio answers `Image provided but current GGUF model does not support
    vision` where a plain llama.cpp server would have quietly ignored it —
    and a backend whose decoder can't read the bytes rejects them too
    (`Failed to load image or audio file`, stb_image's verdict via mtmd).

    Either way the picture is not going to be looked at, and the rest of the
    turn — the question, the transcription, the scroll-back — still is.
    """
    msg = str(exc).lower()
    if "image" not in msg and "vision" not in msg:
        return False
    return any(
        phrase in msg
        for phrase in (
            "not support vision",
            "does not support image",
            "image input is not supported",
            "failed to load image",
            "failed to process image",
            "invalid image",
        )
    )


def _context_length_exceeded(exc: BadRequestError) -> bool:
    """The prompt doesn't fit the model's context window."""
    if _error_field(exc, "code") == "context_length_exceeded":
        return True
    msg = str(exc).lower()
    return "context" in msg and (
        "exceed" in msg or "too long" in msg or "too many tokens" in msg
    )


# Best-effort vision detection from model ids. Split into whole-word markers
# (matched against the id's tokens, so "vl" doesn't fire on "mixtral") and
# family prefixes whose every variant sees images. Deliberately conservative:
# a false negative costs a re-route that VISION_MODELS can restore, while a
# false positive sends images to a model that will error on them.
_VISION_WORD_MARKERS = frozenset(
    {"vl", "vision", "visual", "multimodal", "mmproj", "omni"}
)
_VISION_FAMILIES = (
    "llava", "pixtral", "internvl", "minicpm-v", "moondream", "idefics",
    # Both spellings of the Gemma generations: quant repos are inconsistent
    # about the hyphen ("gemma-4-26b-it", "Gemma4-26B"), and a miss here is
    # an image silently dropped before the backend ever sees it.
    "cogvlm", "molmo", "smolvlm", "gemma-3", "gemma3", "gemma-4", "gemma4",
    "qwen-vl", "qwen2-vl",
    "qwen2.5-vl", "qwen3-vl", "gpt-4o", "gpt-4.1", "gpt-5", "claude-",
    "gemini-", "aya-vision", "granite-vision", "phi-3-vision",
    "phi-4-multimodal", "mistral-small-3",
)


def _looks_like_vision(model_id: str) -> bool:
    name = model_id.lower()
    if any(family in name for family in _VISION_FAMILIES):
        return True
    # Tokenise on separators so a marker only matches as a whole segment.
    tokens = set(re.split(r"[^a-z0-9.]+", name))
    return bool(tokens & _VISION_WORD_MARKERS)


async def list_openai_models(client: Optional[AsyncOpenAI] = None) -> list[str]:
    """Fetch the list of models the endpoint is serving.

    `client` is optional because /status and /admin's autocomplete ask
    without one; a short-lived client is opened and closed for those.
    """
    own_client = client is None
    if own_client:
        client = AsyncOpenAI(
            api_key=config.chat.api_key,
            base_url=config.chat.base_url,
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

    # The request-body class this engine builds tool-call replays with.
    # A subclass whose server attaches non-standard data to a streamed tool
    # call (see _capture_tool_call_extra/_decorate_tool_call below) swaps in
    # its own payload class to echo that data back, without this class
    # needing to know it exists.
    payload_cls: type["_Payload"] = None  # set below, once _Payload exists

    # ── Lifecycle ─────────────────────────────────────────────────────────

    async def create_client(self) -> Any:
        import httpx

        # Per-operation HTTP timeout, kept above the idle budget so this
        # module's stall detection is what decides when a quiet generation is
        # over, not httpx.
        timeout = httpx.Timeout(
            config.stream_idle_timeout_seconds + 30.0, connect=10.0
        )

        # Connection reuse is always off. Every request shares one client, so
        # with keep-alive the connection that just carried an SSE stream is
        # the one the next request gets — including round 2 of a tool call,
        # issued immediately after round 1's stream closed. A backend that
        # doesn't cleanly serve a second request on such a connection accepts
        # the socket and never answers, which is indistinguishable from a hung
        # model. Against a local endpoint a fresh TCP handshake per request
        # costs nothing worth measuring.
        limits = httpx.Limits(max_connections=100, max_keepalive_connections=0)

        return AsyncOpenAI(
            api_key=config.chat.api_key,
            base_url=config.chat.base_url,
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


    async def discover_vision_models(self, client: Any) -> set[str]:
        """Guess from model ids, because the spec offers nothing better.

        `GET /v1/models` returns ids and nothing about capabilities, so the
        only signal available without configuration is the naming convention
        every vision family happens to follow. That is genuinely a guess —
        it will miss a model with an unusual name, and `VISION_MODELS` is
        the documented way to correct it. It is still much better than the
        alternative of reporting nothing, which leaves generation.warn_if_blind
        unable to tell a text-only model from one that can see.
        """
        return {m for m in await list_openai_models(client) if _looks_like_vision(m)}

    async def refresh_model_capabilities(self, client: Any) -> None:
        await super().refresh_model_capabilities(client)
        await self._suggest_unsloth_engine()
        await self._suggest_9router_engine()

    # ── Image generation ──────────────────────────────────────────────────

    def supports_image_generation(self) -> bool:
        # `POST /v1/images/generations` is part of the OpenAI spec, so this
        # covers OpenAI itself and every local server that implements it
        # (Unsloth among them). A server that doesn't will 404, which reaches
        # the model as a tool error like any other.
        return True

    async def generate_image(self, client: Any, prompt: str, size: str) -> bytes:
        """One image, as raw bytes.

        `b64_json` rather than the default `url`: a local backend hands back
        a URL into its own gallery, signed and reachable only from wherever
        the bot is running — Discord could not fetch it to render it, and it
        would rot as soon as the gallery was cleared. Bytes we can upload.

        Goes to `config.images`, which is the chat endpoint unless IMAGE_HOST
        says otherwise — a diffusion checkpoint is a second model in VRAM and
        often lives on whichever box has room for it.
        """
        import base64
        from bananabot.engines import classify_provider_error

        backoff = 2.0
        payload = None
        for attempt in range(1, 4):
            try:
                payload = await self._image_request(
                    client, {"prompt": prompt, "size": size, "n": 1, "response_format": "b64_json"}
                )
                break
            except Exception as exc:
                classification = classify_provider_error(exc)
                if classification.is_rate_limit and attempt < 3:
                    wait = classification.retry_after or backoff
                    log.warning(
                        f"Image generation rate-limited (attempt {attempt}/3). Retrying in {wait:.1f}s…"
                    )
                    await asyncio.sleep(wait)
                    backoff *= 2.0
                    continue
                raise

        data = (payload or {}).get("data") or []
        b64 = data[0].get("b64_json") if data and isinstance(data[0], dict) else None
        if not b64:
            raise RuntimeError("The image endpoint returned no image.")
        return base64.b64decode(b64)

    async def _image_request(self, client: Any, body: dict[str, Any]) -> dict:
        """POST to /v1/images/generations, mapping "nothing loaded" to a
        typed error. Raw httpx rather than the OpenAI SDK: the SDK's images
        client insists on its own model/param vocabulary, and local backends
        take neither."""
        import httpx

        from bananabot.engines import ImageModelNotLoaded

        async with httpx.AsyncClient(
            timeout=httpx.Timeout(IMAGE_TIMEOUT_SECONDS, connect=10.0),
            headers={"Authorization": f"Bearer {config.images.api_key}"},
        ) as http:
            response = await http.post(
                f"{config.images.base_url}/images/generations", json=body
            )

        if response.status_code == 503:
            raise ImageModelNotLoaded(_error_detail(response) or "No image model loaded.")
        if response.status_code == 429:
            raise httpx.HTTPStatusError(
                f"Rate limit exceeded (429): {_error_detail(response)}",
                request=response.request,
                response=response,
            )
        if response.status_code >= 400:
            raise RuntimeError(
                _error_detail(response) or f"Image generation failed ({response.status_code})."
            )
        return response.json()

    async def _suggest_unsloth_engine(self) -> None:
        """Notice a backend that is really Unsloth Studio.

        It answers `GET /v1/status`, and `INFERENCE_ENGINE=unsloth` gets real
        model load/unload and server-side cancellation out of the same
        endpoint — worth saying once at startup rather than leaving the user
        on the generic fallbacks without knowing.
        """
        if type(self) is not OpenAIEngine:
            return  # a subclass already knows what it's talking to

        import httpx

        try:
            async with httpx.AsyncClient(timeout=5.0) as probe:
                response = await probe.get(
                    f"{config.chat.base_url}/status",
                    headers={"Authorization": f"Bearer {config.chat.api_key}"},
                )
            if response.status_code != 200:
                return
            if "active_model" not in (response.json() or {}):
                return
        except Exception:
            return

        log.info(
            f"{config.chat.base_url} looks like Unsloth Studio. Setting "
            "INFERENCE_ENGINE=unsloth enables real model load/unload and "
            "server-side cancellation instead of the generic fallbacks."
        )

    async def _suggest_9router_engine(self) -> None:
        """Notice a backend that is really 9Router.

        If the port is 20128 or the server reports 9Router headers, inform
        the user that setting INFERENCE_ENGINE=9router enables dashboard links
        and optimized gateway routing.
        """
        if type(self) is not OpenAIEngine:
            return

        if ":20128" in config.chat.host:
            log.info(
                f"{config.chat.base_url} appears to be an OmniRoute / 9Router gateway (port 20128). Setting "
                "INFERENCE_ENGINE=omniroute or INFERENCE_ENGINE=9router enables dashboard links in /status and "
                "optimized gateway route management."
            )
            return

        import httpx

        try:
            async with httpx.AsyncClient(timeout=3.0) as probe:
                response = await probe.get(
                    config.chat.root_url,
                    headers={"Authorization": f"Bearer {config.chat.api_key}"},
                )
            server_header = response.headers.get("server", "").lower()
            text = (response.text or "").lower()
            if "omniroute" in server_header or "omniroute" in text:
                log.info(
                    f"{config.chat.base_url} looks like OmniRoute. Setting "
                    "INFERENCE_ENGINE=omniroute enables dashboard links in /status and "
                    "optimized gateway route management."
                )
            elif "9router" in server_header or "9router" in text:
                log.info(
                    f"{config.chat.base_url} looks like 9Router. Setting "
                    "INFERENCE_ENGINE=9router enables dashboard links in /status and "
                    "optimized gateway route management."
                )
        except Exception:
            return

    async def load_model(self, client: Any, model: str) -> None:
        """Nothing to call: this class doesn't know of a load endpoint.

        A server-side `/load` is what UnslothEngine overrides this for; here
        there isn't one, so every model this backend reports is already
        being served — a hosted API (OpenAI, Gemini) has no concept of
        "not loaded" to begin with, and a plain llama.cpp/vLLM instance is
        already running whatever it was started with. `/admin load` on a
        backend like that is just telling the ChatSlot cache which model to
        send requests to, which costs nothing to do — a bad model id still
        surfaces, just on the first real generation instead of here.
        """
        return

    async def unload_model(self, client: Any, model: str) -> Optional[str]:
        return (
            f"Cleared `{model}` as the active model, but the OpenAI-compatible backend has no "
            "standard unload endpoint — whether VRAM is actually freed depends on your "
            "server. Check its own UI/API if it needs a manual unload."
        )

    # ── Presentation ──────────────────────────────────────────────────────

    def connection_error_hint(self) -> str:
        return (
            f"⚠️ Can't reach API endpoint at `{config.chat.base_url}`. "
            "Please check your network or credentials."
        )

    def describe(self) -> str:
        return f"OpenAI API ({config.chat.base_url})"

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
        from bananabot.tools.history_tools import take_pending as take_reloaded_images

        payload = self.payload_cls(request, self.thinking_fields(request.enable_thinking))
        # What was actually put on the wire, not what was attached: an image
        # nothing could decode never made it into the payload, and the footer
        # badge shouldn't claim the model was shown one.
        acc.used_vision = payload.has_images
        tool_map = {
            getattr(t, "__name__", "tool"): t for t in (request.tools or [])
        }

        # Rounds are not capped: the model calls tools until it stops asking
        # for them. What ends a runaway is the same thing that ends any other
        # stalled generation — the per-round idle timeout
        # (config.stream_idle_timeout_seconds), the per-tool timeout, or /ftg
        # — rather than a round count, so a model working through a genuinely
        # long chain isn't cut off mid-way and told to answer from half of it.
        round_index = 0
        consecutive_tool_failures: dict[str, int] = collections.defaultdict(int)
        disabled_tools: set[str] = set()

        while True:
            round_index += 1
            calls = await self._run_round(acc, payload, round_index)
            if acc.timed_out or not calls:
                break

            acc.record_calls(calls)

            for call in calls:
                tool_name = call["name"]
                if tool_name in disabled_tools:
                    result = (
                        f"[System Notice: Tool '{tool_name}' has failed repeatedly and is disabled for this turn. "
                        f"Do NOT call it again. Formulate your final response now using the information already provided.]"
                    )
                    acc.record_result(call["id"], result)
                    payload.add_tool_result(call["id"], result)
                    continue

                tool_fn = tool_map.get(tool_name)
                if tool_fn is None and tool_name in ("reload_image", "read_file", "reload_file", "read_attachment"):
                    tool_fn = tool_map.get("recall_attachment")
                result = await run_tool(
                    tool_fn, tool_name, call["args"]
                )

                is_failure = (
                    result.startswith(f"Tool '{tool_name}'")
                    or result.startswith(f"Tool {tool_name}")
                ) and any(
                    indicator in result.lower()
                    for indicator in ("failed", "unavailable", "timed out", "error", "not found")
                )
                if is_failure:
                    consecutive_tool_failures[tool_name] += 1
                    if consecutive_tool_failures[tool_name] >= 2:
                        disabled_tools.add(tool_name)
                        payload.disable_tool(tool_name)
                        result += (
                            f"\n[System Notice: Tool '{tool_name}' has failed {consecutive_tool_failures[tool_name]} times "
                            "and has been disabled for the remainder of this request. Formulate your final answer now.]"
                        )
                else:
                    consecutive_tool_failures[tool_name] = 0

                acc.record_result(call["id"], result)
                payload.add_tool_result(call["id"], result)

            # reload_image dropped bytes here rather than in its own string
            # result (see tools/history_tools.py) — splice them in as a fresh
            # user turn so the next round actually sees the picture, not just
            # a sentence saying it's there.
            reloaded = take_reloaded_images()
            if reloaded:
                payload.add_image_message(reloaded)
                acc.used_vision = True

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
        continuation_tail = getattr(payload, "continuation_tail", "")
        is_first_continuation_delta = bool(continuation_tail)
        has_tools = bool(getattr(payload, "want_tools", False) and getattr(payload, "tools", None))
        pending_reply_buf = ""
        flushed_to_reply = False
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
                choice = chunk.choices[0]
                if getattr(choice, "finish_reason", None):
                    acc.finish_reason = choice.finish_reason

                delta = choice.delta
                if delta is None:
                    continue

                # Separated reasoning channel, where the backend exposes one
                # (DeepSeek-style `reasoning_content`, Ollama-style `reasoning`).
                reasoning_delta = getattr(delta, "reasoning_content", None) or getattr(
                    delta, "reasoning", None
                )
                if reasoning_delta:
                    acc.add_reasoning(reasoning_delta)

                if delta.tool_calls:
                    self._merge_tool_call_deltas(collected, delta.tool_calls)
                    if pending_reply_buf:
                        acc.record_artifact(pending_reply_buf)
                        pending_reply_buf = ""

                if delta.content:
                    text_delta = delta.content
                    if is_first_continuation_delta:
                        text_delta = strip_continuation_overlap(continuation_tail, text_delta)
                        is_first_continuation_delta = False
                    if text_delta:
                        assistant_content += text_delta
                        if not has_tools:
                            acc.add_reply(text_delta)
                        elif collected:
                            # Tool call already detected: buffer intermediate text as artifact
                            pending_reply_buf += text_delta
                        elif flushed_to_reply:
                            acc.add_reply(text_delta)
                        else:
                            pending_reply_buf += text_delta
                            # Once buffer exceeds typical pre-tool scratchpad length, flush to reply
                            if len(pending_reply_buf) > 500:
                                flushed_to_reply = True
                                acc.add_reply(pending_reply_buf)
                                pending_reply_buf = ""

                await acc.push()
        finally:
            if pending_reply_buf:
                if collected:
                    acc.record_artifact(pending_reply_buf)
                else:
                    acc.add_reply(pending_reply_buf)
                pending_reply_buf = ""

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

        calls = self._finalize_tool_calls(collected, round_index)
        payload.add_assistant_tool_calls(assistant_content, calls)
        return calls

    def _merge_tool_call_deltas(
        self, collected: dict[Any, dict[str, Any]], deltas: list[Any]
    ) -> None:
        """Reassemble streamed tool calls, which arrive a few characters at a
        time.

        Keyed by the delta's `index` where the server sends one. Some
        backends omit it entirely; falling back to the call id (and then to
        positional order) keeps parallel calls from being merged into one
        mangled call.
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
            self._capture_tool_call_extra(entry, tc)

    def _capture_tool_call_extra(self, entry: dict[str, Any], tc: Any) -> None:
        """Hook for a backend that attaches non-standard data to a streamed
        tool-call delta. No-op on the plain OpenAI wire format; see
        GeminiEngine for Gemini's `thought_signature`."""
        return

    def _finalize_tool_calls(
        self, collected: dict[Any, dict[str, Any]], round_index: int
    ) -> list[dict]:
        """Turn reassembled deltas into calls with usable ids and parsed args.

        Some backends stream tool calls without ever sending an id. An empty
        id still has to round-trip to the tool result that answers it, so it
        gets a synthetic one rather than pairing "" with "".
        """
        calls: list[dict] = []
        for position, entry in enumerate(collected.values()):
            call_id = entry["id"] or f"call_{round_index}_{position}"
            call = {
                "id": call_id,
                "name": entry["name"] or "unknown",
                "args": _safe_args(entry["arguments"]),
                "raw_arguments": entry["arguments"],
            }
            self._decorate_tool_call(call, entry)
            calls.append(call)
        return calls

    def _decorate_tool_call(self, call: dict[str, Any], entry: dict[str, Any]) -> None:
        """Hook mirroring `_capture_tool_call_extra`: attach whatever the
        entry picked up onto the finalized call dict. No-op here."""
        return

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
                # The vision badge on the footer says the model was shown a
                # picture. Once the pictures are gone it would be claiming
                # something that didn't happen.
                acc.used_vision = payload.has_images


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
        self.has_images = any(
            isinstance(m.get("content"), list) for m in self.messages
        )
        self.continuation_tail: str = ""
        if request.continuation_from:
            self._apply_continuation(request.continuation_from)

    def _apply_continuation(self, continuation_text: str) -> None:
        if not continuation_text.strip():
            return
        # Keep sliding-window tail if continuation_text is very long (>4000 chars)
        max_tail_chars = 4000
        if len(continuation_text) > max_tail_chars:
            tail = continuation_text[-max_tail_chars:]
            nl = tail.find("\n")
            if nl != -1 and nl < 200:
                tail = tail[nl + 1 :]
            snippet = f"[...earlier text omitted for context...]\n\n{tail}"
        else:
            snippet = continuation_text

        self.continuation_tail = snippet
        self.messages.append({"role": "assistant", "content": snippet})
        self.messages.append(
            {
                "role": "user",
                "content": (
                    "Your previous response was cut short mid-generation. "
                    "Continue generating seamlessly from the exact character where it stopped above. "
                    "Do NOT repeat any of the text above, and do NOT include any introductory or transitional words. "
                    "Output ONLY the continuation."
                ),
            }
        )

    def disable_tool(self, name: str) -> None:
        """Strip a specific tool from the active tools list after repeated failures."""
        if self.tools:
            self.tools = [t for t in self.tools if t.get("function", {}).get("name") != name]
            if not self.tools:
                self.want_tools = False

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

        if self.has_images and _rejected_images(exc):
            log.warning(
                f"{model_id}'s backend refused the images in this request "
                f"({_error_field(exc, 'message') or exc}); retrying with the "
                "text alone."
            )
            self._drop_images()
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

    def _drop_images(self) -> None:
        """Flatten every multimodal turn back to the string it wraps.

        The `<IMAGE name></IMAGE>` tags are text parts, so they survive the
        flattening — which is exactly what should be left behind: an empty
        tag pair already means "this exists and you were not given it", so
        the model answers around the picture instead of pretending it saw one.
        """
        for message in self.messages:
            content = message.get("content")
            if isinstance(content, list):
                message["content"] = "".join(
                    part.get("text", "")
                    for part in content
                    if part.get("type") == "text"
                )
        self.has_images = False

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
                "tool_calls": [self._build_tool_call(call) for call in calls],
            }
        )

    def _build_tool_call(self, call: dict[str, Any]) -> dict[str, Any]:
        """One entry of a replayed `tool_calls` array. A subclass whose
        engine decorated the call with extra data (see
        OpenAIEngine._decorate_tool_call) overrides this to echo it back."""
        return {
            "id": call["id"],
            "type": "function",
            "function": {
                "name": call["name"],
                "arguments": call["raw_arguments"] or "{}",
            },
        }

    def add_tool_result(self, call_id: str, content: str) -> None:
        self.messages.append(
            {"role": "tool", "tool_call_id": call_id, "content": content}
        )

    def add_image_message(self, images: list) -> None:
        """Splice reload_image's bytes in as a fresh user turn.

        Not appended to the tool result itself: the spec has no image part
        for the `tool` role, so a plain `user` message right after it — which
        every OpenAI-compatible server already accepts mid-tool-round, there
        being no strict role-alternation rule here unlike Anthropic's — is
        the one shape guaranteed to actually reach the model as a picture.
        """
        parts: list[dict[str, Any]] = []
        names: list[str] = []
        for image in images:
            if (url := _image_data_url(image.data)) is not None:
                parts.append({"type": "image_url", "image_url": {"url": url}})
                names.append(image.name)
        if not parts:
            return
        parts.append(
            {
                "type": "text",
                "text": f"(the image{'s' if len(names) > 1 else ''} you just "
                f"reloaded: {', '.join(names)})",
            }
        )
        self.messages.append({"role": "user", "content": parts})
        self.has_images = True


# Set here rather than as a class-body default: OpenAIEngine is defined
# before _Payload exists, and forward-referencing a name that isn't a type
# annotation doesn't work.
OpenAIEngine.payload_cls = _Payload


def _format_message(message: Any) -> dict[str, Any]:
    """Render one ChatMessage as an OpenAI message object.

    Segment order is preserved exactly, so a picture sits where its `<IMAGE
    name>` tags are rather than at the end of the turn: the content array is
    ordered, and nothing requires the text around an image to be contiguous.
    That is what lets a message carrying two pictures be talked about — each
    one is between the tags that name it.
    """
    role = getattr(message, "role", "user")
    segments = getattr(message, "segments", None) or []
    images = getattr(message, "images", None) or []

    if role != "user" or not images:
        return {"role": role, "content": getattr(message, "content", "")}

    parts: list[dict[str, Any]] = []
    for segment in segments:
        if isinstance(segment, ImageSegment):
            if (url := _image_data_url(segment.data)) is not None:
                parts.append({"type": "image_url", "image_url": {"url": url}})
        elif segment.text:
            parts.append({"type": "text", "text": segment.text})

    # Every picture turned out to be unreadable: send the turn as the plain
    # string it now is. A content array that no longer holds an image is a
    # multimodal message for no reason, and an empty one — a turn that was
    # nothing but a dropped picture — is a shape some chat templates render
    # as nothing at all.
    if not any(part["type"] == "image_url" for part in parts):
        return {"role": role, "content": getattr(message, "content", "")}

    return {"role": role, "content": parts}
