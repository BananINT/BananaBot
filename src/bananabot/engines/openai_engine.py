"""
openai_engine.py — the OpenAI-compatible REST backend.

Talks plain HTTP to anything that speaks the OpenAI chat-completions API:
Unsloth Studio (https://unsloth.ai/docs/basics/api), vLLM, llama.cpp's
llama-server, LM Studio's own OpenAI-compatible port. No SDK-specific
handles, so the same code covers all of them — which also means it can't
assume any of the optional parts of the spec are implemented. Everything
beyond `model`/`messages`/`stream` is requested explicitly; unsupported
features are reported as errors without resubmitting the request.

Unsloth-specific notes:
  - Auth is a bearer token (`sk-unsloth-…`), the provider's API key.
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
import json
import re
from typing import Any, Callable, Optional

from openai import AsyncOpenAI

from bananabot.settings.config import config
from bananabot.pipeline.context import ImageSegment
from bananabot.engines.payloads import describe_tool, prepare_image
from bananabot.interfaces.engine import GenerationRequest
from bananabot.engines.stream import StreamAccumulator, retry_empty_round
from bananabot.log import get_logger
from bananabot.models.model_kinds import chat_ids
from bananabot.engines.tool_history import shorten_old_results
from bananabot.tool_runtime.tool_calls import parse_arguments, resolve_call
from bananabot.tool_runtime.tool_guard import ToolGuard
from bananabot.tool_runtime.tool_offer import ToolOffer
from bananabot.tool_runtime.tool_runner import is_tool_failure, run_tool
from bananabot.engines.base import BaseEngine

log = get_logger(__name__)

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


def _field(obj: Any, name: str) -> Any:
    """A usage field, whether the server's client gave an object or a dict."""
    return obj.get(name) if isinstance(obj, dict) else getattr(obj, name, None)


# ── Payload helpers ───────────────────────────────────────────────────────────


def _image_data_url(b64: str) -> str | None:
    """Build a data: URL for an image, in the shape OpenAI content parts want.
    None for an image nothing can decode — see `prepare_image`."""
    image = prepare_image(b64)
    if image is None:
        return None
    return f"data:{image.media_type};base64,{image.data}"


def _data_url_bytes(part: dict[str, Any]) -> bytes:
    """The image bytes of an `image_url` content part built by `_image_data_url`."""
    import base64

    url = (part.get("image_url") or {}).get("url", "")
    try:
        return base64.b64decode(url.split(",", 1)[1])
    except Exception:
        return b""


def _response_format(schema: dict | None) -> dict | None:
    """Build the requested structured response format without fallback attempts."""
    if not schema:
        return None
    return {
        "type": "json_schema",
        "json_schema": {
            "name": schema.get("name", "response"),
            "schema": schema.get("schema", schema),
            "strict": False,
        },
    }


def _replayable(raw: str) -> str:
    """The arguments as sent back with the next round: always valid JSON, since
    a chat template that parses them (llama.cpp's do) fails the whole request
    on a call the model got slightly wrong."""
    try:
        json.loads(raw)
        return raw
    except (TypeError, ValueError):
        return json.dumps(parse_arguments(raw), ensure_ascii=False)


# ── Vision capability metadata ───────────────────────────────────────────────
#
# The OpenAI spec's `GET /v1/models` says nothing about capabilities, but many
# servers add it anyway, each in its own shape. Read whatever is there; where
# nothing is, ask the two local servers that have a dedicated endpoint for it.
# A model none of this covers is left unknown — never guessed from its name —
# and gets pixels anyway, with the refusal fallback in `_open_stream` behind it.

_IMAGE_WORDS = frozenset({"image", "images", "vision", "multimodal"})
_PROBE_TIMEOUT = 5.0
_MAX_PER_MODEL_PROBES = 20


def _mentions_image(values: Any) -> bool:
    return any(str(v).lower() in _IMAGE_WORDS for v in values)


def _vision_from_entry(entry: dict[str, Any]) -> bool | None:
    """Read one `/v1/models` entry's vision capability, if it states one.

    Shapes seen in the wild:
      OpenRouter and gateways copying it: architecture.input_modalities /
        architecture.modality ("text+image->text")
      llama.cpp, Ollama-style: capabilities ["completion", "multimodal"]
      LiteLLM and others: supports_vision, model_info.supports_vision
      a few servers: top-level input_modalities / modalities
    A list that is present and has no image in it is a real "no".
    """
    places = [entry, entry.get("architecture") or {}, entry.get("model_info") or {}]
    for place in places:
        if not isinstance(place, dict):
            continue
        if isinstance(place.get("supports_vision"), bool):
            return place["supports_vision"]
        for key in ("input_modalities", "modalities", "capabilities"):
            value = place.get(key)
            if isinstance(value, list):
                return _mentions_image(value)
            if isinstance(value, dict):
                flags = [v for k, v in value.items() if str(k).lower() in _IMAGE_WORDS]
                if flags:
                    return any(bool(v) for v in flags)
        modality = place.get("modality")
        if isinstance(modality, str) and "->" in modality:
            inputs = modality.split("->", 1)[0]
            return _mentions_image(re.split(r"[^a-z]+", inputs.lower()))
    return None


def _entry_dict(model: Any) -> dict[str, Any]:
    """A `client.models.list()` item as a plain dict, extra fields included."""
    for method in ("to_dict", "model_dump"):
        dump = getattr(model, method, None)
        if callable(dump):
            try:
                result = dump()
            except Exception:
                continue
            if isinstance(result, dict):
                return result
    return {"id": getattr(model, "id", "")}


def _server_root(base_url: str) -> str:
    """The server's own root, below the OpenAI-compatible `/v1` prefix,
    which is where llama.cpp's `/props` and Ollama's `/api/show` live."""
    root = str(base_url).rstrip("/")
    return root[: -len("/v1")] if root.endswith("/v1") else root


async def _probe_server_vision(
    base_url: str, api_key: str | None, model_ids: list[str], total: int
) -> dict[str, bool]:
    """Ask llama.cpp (`/props`) and Ollama (`/api/show`) directly.

    Each is tried once and abandoned on the first answer that isn't its own
    format, so a server that is neither costs two failed requests per refresh.
    """
    import httpx

    root = _server_root(base_url)
    headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
    found: dict[str, bool] = {}
    async with httpx.AsyncClient(timeout=_PROBE_TIMEOUT, headers=headers) as http:
        # llama.cpp: one model per server, or router mode with ?model=.
        targets = [None] if total == 1 else model_ids[:_MAX_PER_MODEL_PROBES]
        for model_id in targets:
            try:
                params = {"model": model_id} if model_id else None
                response = await http.get(f"{root}/props", params=params)
                vision = response.json().get("modalities", {}).get("vision")
            except Exception:
                break
            if not isinstance(vision, bool):
                break
            if model_id is None:
                found.update(dict.fromkeys(model_ids, vision))
            else:
                found[model_id] = vision

        remaining = [m for m in model_ids if m not in found]
        for model_id in remaining[:_MAX_PER_MODEL_PROBES]:
            try:
                response = await http.post(f"{root}/api/show", json={"model": model_id})
                capabilities = response.json().get("capabilities")
            except Exception:
                break
            if not isinstance(capabilities, list):
                break
            found[model_id] = _mentions_image(capabilities)
    return found


async def discover_openai_model_vision(client: Optional[AsyncOpenAI] = None) -> dict[str, bool]:
    """Every capability report the endpoint offers, by model id."""
    own_client = client is None
    if own_client:
        client = AsyncOpenAI(
            api_key=config.chat.api_key,
            base_url=config.chat.base_url,
            timeout=30.0,
            max_retries=0,
        )
    try:
        try:
            response = await client.models.list()
        except Exception as exc:
            log.error(f"Could not list OpenAI models: {exc}")
            return {}
        report: dict[str, bool] = {}
        unknown: list[str] = []
        entries = [_entry_dict(m) for m in response.data]
        for entry in entries:
            model_id = entry.get("id")
            if not model_id:
                continue
            vision = _vision_from_entry(entry)
            if vision is None:
                unknown.append(model_id)
            else:
                report[model_id] = vision
        if unknown:
            report.update(await _probe_server_vision(
                str(client.base_url), client.api_key, unknown, len(entries)
            ))
        return report
    finally:
        if own_client:
            try:
                await client.close()
            except Exception:
                pass


# ── Image refusal fallback ────────────────────────────────────────────────────
#
# A model that can't take images makes its server refuse the whole request.
# llama.cpp answers 500 "image input is not supported" (no projector loaded),
# vLLM 400 "... is not a multimodal model", OpenAI 400 "image_url is only
# supported by certain models". The fallback is narrow on purpose: only a
# request that carried images, only an error that is about them, and only at
# open, before anything streamed or any tool ran — so what is resent is the
# same request with each picture's OCR text where its pixels were, and no
# side effect is ever replayed.

_IMAGE_REFUSAL = re.compile(r"image|vision|multi-?modal|mmproj", re.IGNORECASE)


def _is_image_refusal(exc: Exception) -> bool:
    status = getattr(exc, "status_code", None)
    if status not in (400, 415, 422, 500):
        return False
    return bool(_IMAGE_REFUSAL.search(str(exc)))


async def list_openai_models(client: Optional[AsyncOpenAI] = None) -> list[str]:
    """Fetch the chat models the endpoint is serving.

    Chat models only: a catalog that says what its entries are (a gateway's
    embedding and image routes, see model_kinds) keeps the others out of the
    chat picker. One that says nothing is listed whole.

    `client` is optional because /admin panel and autocomplete ask
    without one; a short-lived client is opened and closed for those.
    """
    own_client = client is None
    if own_client:
        client = AsyncOpenAI(
            api_key=config.chat.api_key,
            base_url=config.chat.base_url,
            timeout=30.0,
            max_retries=0,
        )
    try:
        response = await client.models.list()
        return chat_ids([_entry_dict(m) for m in response.data])
    except Exception as exc:
        log.error(f"Could not list OpenAI models: {exc}")
        return []
    finally:
        if own_client:
            try:
                await client.close()
            except Exception:
                pass


class OpenAIEngine(BaseEngine):
    """OpenAI-compatible REST backend (Unsloth, vLLM, llama.cpp, …)."""

    display_name = "OpenAI-compatible"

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
            api_key=config.chat.api_key or "none",
            base_url=config.chat.base_url,
            http_client=httpx.AsyncClient(timeout=timeout, limits=limits),
            max_retries=0,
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


    # Unknown models get pixels: `_open_stream` turns a refusal into OCR text.
    vision_when_unknown = True

    async def discover_model_vision(self, client: Any) -> dict[str, bool]:
        return await discover_openai_model_vision(client)

    async def refresh_model_capabilities(self, client: Any) -> None:
        await super().refresh_model_capabilities(client)
        await self._suggest_unsloth_engine()
        await self._suggest_omniroute_engine()

    async def _suggest_unsloth_engine(self) -> None:
        """Notice a backend that is really Unsloth Studio.

        It answers `GET /v1/status`, and a provider of type `unsloth` gets real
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
            f"{config.chat.base_url} looks like Unsloth Studio. On the "
            "dashboard, giving its provider the type unsloth enables real model load/unload and "
            "server-side cancellation instead of the generic fallbacks."
        )

    async def _suggest_omniroute_engine(self) -> None:
        """Notice a backend that is really OmniRoute.

        If the port is 20128 or the server reports OmniRoute headers, inform
        the user that selecting the OmniRoute engine enables dashboard links
        and optimized gateway routing.
        """
        if type(self) is not OpenAIEngine:
            return

        hint = (
            "Selecting the OmniRoute engine in /admin enables dashboard links in the admin panel and "
            "optimized gateway route management."
        )
        if ":20128" in config.chat.host:
            log.info(f"{config.chat.base_url} appears to be an OmniRoute gateway (port 20128). {hint}")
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
                log.info(f"{config.chat.base_url} looks like OmniRoute. {hint}")
        except Exception:
            return

    async def load_model(self, client: Any, model: str) -> None:
        """Nothing to call: this class doesn't know of a load endpoint.

        A server-side `/load` is what UnslothEngine overrides this for; here
        there isn't one, so every model this backend reports is already
        being served — a hosted API (OpenAI, Gemini) has no concept of
        "not loaded" to begin with, and a plain llama.cpp/vLLM instance is
        already running whatever it was started with. `/admin load` on a
        backend like that is just telling the chat target which model to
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
            f"Can't reach API endpoint at {config.chat.base_url}. "
            "Please check your network or credentials."
        )

    def describe(self) -> str:
        return f"OpenAI API ({config.chat.base_url})"

    def shows_tool_images(self) -> bool:
        return True  # spliced as a user turn, see _Payload.add_image_message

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

        offer = ToolOffer(request.tools)
        payload = self.payload_cls(request, self.thinking_fields(request.enable_thinking), tools=offer.initial)
        # What was actually put on the wire, not what was attached: an image
        # nothing could decode never made it into the payload, and the footer
        # badge shouldn't claim the model was shown one.
        acc.used_vision = payload.has_images
        acc.temperature = config.temperature
        tool_map = offer.tools

        # Individual tools are removed when their calls fail repeatedly or
        # cycle without progress, and the whole chain has a budget
        # (config.max_tool_calls) so rotating between tools still ends.
        round_index = 0
        guard = ToolGuard()

        while True:
            round_index += 1
            calls = await self._run_round(acc, payload, round_index)
            if acc.timed_out or not calls:
                break

            acc.record_calls(calls)
            await acc.push(force=True)

            for call in calls:
                tool_fn, args = resolve_call(tool_map, call["name"], call["args"])
                # The tool's own name from here on, so the results teach it.
                tool_name = getattr(tool_fn, "__name__", call["name"])
                if (result := guard.refuse(tool_name)) is not None:
                    acc.record_result(call["id"], result, name=tool_name, failed=True)
                    payload.add_tool_result(call["id"], result)
                    continue

                payload.offer(tool_fn)
                started = acc.tool_clock()
                result = await run_tool(tool_fn, tool_name, args, offered=tool_map)
                seconds = acc.tool_clock() - started
                failed = tool_fn is None or is_tool_failure(tool_name, result)
                payload.offer(*offer.take_loaded())

                from bananabot.tools.file_collector import drain_all_pending_files

                tool_files = drain_all_pending_files()
                if tool_files:
                    await acc.record_tool_files(tool_files)

                result = guard.observe(tool_name, args, result, tool_fn)
                if guard.notice(tool_name) is not None:
                    payload.disable_tool(tool_name)

                acc.record_result(call["id"], result, name=tool_name, seconds=seconds, failed=failed)
                payload.add_tool_result(call["id"], result)

            shorten_old_results([m for m in payload.messages if m.get("role") == "tool"])

            # recall_attachment dropped bytes here rather than in its own string
            # result (see tools/history_tools.py) — splice them in as a fresh
            # user turn so the next round actually sees the picture, not just
            # a sentence saying it's there.
            reloaded = take_reloaded_images()
            if reloaded:
                payload.add_image_message(reloaded)
                acc.used_vision = True

            if guard.exhausted:
                # Out of tool budget: one more round with tools withdrawn, so
                # the model reads these results and answers instead of asking
                # for more.
                if not payload.want_tools:
                    break
                log.info(f"Tool budget of {guard.max_calls} calls used up; asking for the reply.")
                payload.want_tools = False

        # A model can read its last tool result and stop without a word, which
        # sends the channel nothing at all. One more round, tools withdrawn so
        # the only thing left to do is answer, turns that into a reply.
        if round_index > 1 and not acc.timed_out and not acc.looping and not acc.reply.strip():
            payload.add_reply_prompt()
            payload.want_tools = False
            await self._run_round(acc, payload, round_index + 1)

    async def _run_round(
        self,
        acc: StreamAccumulator,
        payload: "_Payload",
        round_index: int,
    ) -> list[dict]:
        """Open one streamed completion and read it to the end.

        Returns the tool calls the model asked for (empty if it just answered).
        A round that fails before producing anything is re-sent
        (engines.retry_empty_round).
        """
        acc.begin_round()
        try:
            return await retry_empty_round(
                acc, lambda: self._run_round_once(acc, payload, round_index)
            )
        finally:
            acc.end_round()

    async def _run_round_once(
        self,
        acc: StreamAccumulator,
        payload: "_Payload",
        round_index: int,
    ) -> list[dict]:
        stream = await self._open_stream(acc, payload)
        if stream is None:
            return []

        collected: dict[Any, dict[str, Any]] = {}
        assistant_content = ""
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
                    async with asyncio.timeout(acc.idle_timeout):
                        chunk = await stream_iter.__anext__()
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
                    acc.report_usage(
                        input_tokens=_field(usage, "prompt_tokens"),
                        cached_tokens=_field(_field(usage, "prompt_tokens_details"), "cached_tokens"),
                        output_tokens=_field(usage, "completion_tokens"),
                        thinking_tokens=_field(
                            _field(usage, "completion_tokens_details"), "reasoning_tokens"
                        ),
                    )
                served = getattr(chunk, "model", None)
                if isinstance(served, str) and served:
                    acc.served_model = served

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
                    for tc in delta.tool_calls:
                        acc.add_arguments(getattr(getattr(tc, "function", None), "arguments", None))
                    if pending_reply_buf:
                        acc.record_artifact(pending_reply_buf)
                        pending_reply_buf = ""

                if delta.content:
                    text_delta = delta.content
                    if text_delta:
                        assistant_content += text_delta
                        acc.count_reply(text_delta)
                        if not has_tools:
                            acc.add_reply(text_delta, counted=True)
                        elif collected:
                            # Tool call already detected: buffer intermediate text as artifact
                            pending_reply_buf += text_delta
                        elif flushed_to_reply:
                            acc.add_reply(text_delta, counted=True)
                        else:
                            pending_reply_buf += text_delta
                            # Once buffer exceeds typical pre-tool scratchpad length, flush to reply
                            if len(pending_reply_buf) > 500:
                                flushed_to_reply = True
                                acc.add_reply(pending_reply_buf, counted=True)
                                pending_reply_buf = ""

                await acc.push()
                if acc.looping:
                    break
        finally:
            if pending_reply_buf:
                if collected:
                    acc.record_artifact(pending_reply_buf)
                else:
                    acc.add_reply(pending_reply_buf, counted=True)
                pending_reply_buf = ""

            # Hang up regardless of how the read loop ended (clean finish,
            # timeout, or a cancelled task from /ftg). OpenAI-compatible chat
            # completions have no cancel endpoint, so closing the HTTP
            # response *is* the cancel signal — llama.cpp, vLLM and friends
            # drop a request whose client went away. Leaving the stream for
            # the GC instead keeps the backend generating tokens nobody will
            # read, which is what makes the *next* request look stuck too.
            await _abort_stream(stream)

        if acc.timed_out or acc.looping or not collected:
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
                "args": parse_arguments(entry["arguments"]),
                "raw_arguments": _replayable(entry["arguments"]),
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
        """Open one request; report timeouts and propagate provider errors.

        The one exception is a refusal of the request's images (see
        `_is_image_refusal`): the model is recorded as text-only, so later
        requests send OCR text from the start, and this request is resent
        once with that text where the pictures were.
        """
        try:
            return await self._open_once(acc, payload)
        except Exception as exc:
            if not (payload.has_images and _is_image_refusal(exc)):
                raise
            from bananabot.models.model_state import mark_text_only

            log.warning(
                f"{acc.model_id} refused image input ({exc}); recording it as "
                "text-only and resending with OCR text."
            )
            mark_text_only(acc.model_id)
            await payload.replace_images_with_text()
            acc.used_vision = False
            return await self._open_once(acc, payload)

    async def _open_once(
        self, acc: StreamAccumulator, payload: "_Payload"
    ) -> Any | None:
        try:
            async with asyncio.timeout(acc.idle_timeout):
                return await payload.create(acc.model_id)
        except asyncio.TimeoutError:
            log.warning(
                f"{acc.model_id} did not start responding within "
                f"{acc.idle_timeout:.0f}s; giving up."
            )
            acc.timed_out = True
            return None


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

    Owns the conversation as it grows: assistant tool calls and their results.
    """

    def __init__(
        self, request: GenerationRequest, thinking: dict[str, Any] | None = None,
        tools: list[Callable] | None = None,
    ) -> None:
        self._client = request.client
        self._schema = request.response_format
        # Non-standard fields a subclass wants on the wire (see
        # GenerationRequest.extra_body). Applied last in build(), but never
        # over a key this class manages itself.
        self._extra = dict(request.extra_body)
        self._thinking = dict(thinking or {})

        self.messages: list[dict[str, Any]] = [
            {"role": "system", "content": request.system_prompt}
        ]
        for m in request.messages:
            self.messages.append(_format_message(m))

        self.tools: list[dict[str, Any]] | None = None
        offered = request.tools if tools is None else tools
        if offered:
            self.tools = [func_to_openai_tool(t) for t in offered]

        self.want_tools = bool(self.tools)
        self.has_images = any(
            isinstance(m.get("content"), list) for m in self.messages
        )

    def offer(self, *tools: Callable | None) -> None:
        """Add tools the model turned on, or called without having been shown them."""
        shown = {t.get("function", {}).get("name") for t in self.tools or []}
        for tool in tools:
            if tool is not None and self.tools is not None and getattr(tool, "__name__", "tool") not in shown:
                self.tools.append(func_to_openai_tool(tool))

    def disable_tool(self, name: str) -> None:
        """Remove a tool that tripped its failure or repetition breaker."""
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
        if config.temperature is not None:
            kwargs["temperature"] = config.temperature
        response_format = _response_format(self._schema)
        if response_format:
            kwargs["response_format"] = response_format
        kwargs["stream_options"] = {"include_usage": True}
        extra = dict(self._extra)
        extra.update(self._thinking)
        if extra:
            # `create()` has a closed signature, so a non-standard field can
            # only reach the wire through extra_body — passing it as a keyword
            # is a TypeError, not a request the server gets to reject.
            kwargs["extra_body"] = extra
        return kwargs

    def create(self, model_id: str) -> Any:
        return self._client.chat.completions.create(**self.build(model_id))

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

    async def replace_images_with_text(self) -> None:
        """Swap every picture in the conversation for its OCR transcription.

        In place, at the pixels' own position: each image part sits between
        the `<IMAGE name>` tags that name it, so its text lands there too. A
        message left with only text parts is flattened back to a string,
        because a text-only chat template is the likeliest to choke on the
        list form.
        """
        from bananabot.pipeline.attachments import MAX_EXTRACTED_CHARS, _ocr_text
        from bananabot.pipeline.context import neutralise_tags, truncate

        for message in self.messages:
            content = message.get("content")
            if not isinstance(content, list):
                continue
            parts = []
            for part in content:
                if part.get("type") != "image_url":
                    parts.append(part)
                    continue
                text = await asyncio.to_thread(_ocr_text, _data_url_bytes(part))
                text = truncate(neutralise_tags(text), MAX_EXTRACTED_CHARS, label="text truncated")
                parts.append({
                    "type": "text",
                    "text": text or "[Image not shown: this model can't take images, and it has no readable text.]",
                })
            if all(p.get("type") == "text" for p in parts):
                message["content"] = "".join(p.get("text", "") for p in parts)
            else:
                message["content"] = parts
        self.has_images = False

    def add_reply_prompt(self) -> None:
        """Ask for the reply after a tool chain that ended in silence.

        Framed as harness text, not the user speaking, for the same reason
        add_image_message frames its pixels: a bare user turn mid-round reads
        as someone posting something new, and the model answers that instead.
        """
        self.messages.append({
            "role": "user",
            "content": (
                "<TOOLS>Tool calls are finished. Write your reply to the last <M> "
                "now, using what the tools returned.</TOOLS>"
            ),
        })

    def add_image_message(self, images: list) -> None:
        """Splice recall_attachment's bytes in as a fresh user turn.

        Not appended to the tool result itself: the spec has no image part
        for the `tool` role, so a plain `user` message right after it — which
        every OpenAI-compatible server already accepts mid-tool-round, there
        being no strict role-alternation rule here unlike Anthropic's — is
        the one shape guaranteed to actually reach the model as a picture.
        """
        image_parts: list[dict[str, Any]] = []
        names: list[str] = []
        for image in images:
            if (url := _image_data_url(image.data)) is not None:
                image_parts.append({"type": "image_url", "image_url": {"url": url}})
                names.append(image.name)
        if not image_parts:
            return
        # The framing comes *before* the pixels and says outright that this
        # turn is tool output: a bare user-role image mid-round otherwise reads
        # as the user posting something new, and the model answers that.
        label = {
            "type": "text",
            "text": (
                f'<TOOL_ATTACHMENT name="{", ".join(names)}">'
                "Image(s) returned by your tool call, not a new message from the user. "
                "Continue answering the original request.</TOOL_ATTACHMENT>"
            ),
        }
        self.messages.append({"role": "user", "content": [label, *image_parts]})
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
