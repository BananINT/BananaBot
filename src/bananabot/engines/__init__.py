"""
engines.py — the inference-engine abstraction every backend implements.

Everything engine-specific — which client object to hold, how to open/close
it, how to check reachability, list/load/unload models, and stream a chat
response — lives behind the `InferenceEngine` base class below. The rest of
the bot (main.py, generation.py, the cogs) only ever calls through the
`engine` singleton, so adding a backend means writing one subclass in its own
module and registering it in `_ENGINES` — nothing else in the codebase
changes.

The base class is not just an interface. Both backends have to do the same
bookkeeping around whatever their SDK hands them — accumulate reply text and
a separate reasoning channel, throttle live Discord updates, keep the tool
trace in the order it actually happened, notice a stream that has gone quiet,
and report a token rate at the end. That work is identical either way, so it
lives here in `StreamAccumulator` and `generate_response()`; a subclass only
implements `_generate()`, which pumps its own SDK into the accumulator.

Concrete engines:
  - `bananabot.engines.openai_engine.OpenAIEngine`   — OpenAI-compatible REST (Unsloth, vLLM, llama.cpp)
  - `bananabot.engines.lmstudio_engine.LMStudioEngine` — native LM Studio via the `lmstudio` SDK

Nothing here imports either of them at module scope: `get_engine()` resolves
the configured one lazily, so running against Unsloth never imports the
`lmstudio` SDK and vice versa.
"""
from __future__ import annotations

import abc
import asyncio
import importlib
import re
import time
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Awaitable, Callable, NamedTuple, Optional

from bananabot.config import config
from bananabot.engines.payloads import ToolSchema, describe_tool, prepare_image, strip_args_section
from bananabot.helpers import frame_index
from bananabot.log import get_logger

log = get_logger(__name__)

# on_update(accumulated_text, model_id, state) — state is "animation" or
# "writing". See docs/generation-flow.md.
OnUpdate = Callable[[str, str, str], Awaitable[None]]

# How far apart live Discord edits may be while the reply itself is streaming.
# That text is what the user is reading and what the edits are *for*; the
# indicator rides along on them rather than adding any of its own, so the
# animation can never push the answer itself behind a rate limit.
#
# There is no matching constant for the animation state, and deliberately not:
# it is not throttled by an interval at all. It draws on the frame grid
# (`helpers.frame_index`) — one edit per frame, phase-locked to the same grid
# generation.py's ticker uses, so the two drivers cannot land twice in one
# frame between them or drift a frame apart.
WRITING_UPDATE_INTERVAL = 1.5

# A generation is only retried while nothing has been shown to the user yet —
# see `generate_response`.
MAX_ATTEMPTS = 3
MAX_RATE_LIMIT_RETRIES = 5
INITIAL_BACKOFF_SECONDS = 1.0

# What to wait on a 429 with no Retry-After header to go by — comfortably
# longer than INITIAL_BACKOFF_SECONDS's 1s/2s, which is sized for "the
# backend is still coming up", not "come back later". A rate limit that
# clears in under this was never going to clear on a 1s retry anyway.
RATE_LIMIT_BACKOFF_SECONDS = 15.0


class ProviderQuotaExceededError(RuntimeError):
    """Raised when a provider's billing balance or daily/monthly quota is exhausted."""

    def __init__(
        self,
        message: str,
        model: str = "",
        engine_name: str = "",
        partial_reply: str = "",
    ) -> None:
        super().__init__(message)
        self.model = model
        self.engine_name = engine_name
        self.partial_reply = partial_reply


class ErrorClassification(NamedTuple):
    is_rate_limit: bool
    is_quota_exceeded: bool
    retry_after: float | None
    error_message: str


def classify_provider_error(exc: Exception) -> ErrorClassification:
    """Classifies provider exceptions into transient rate limits vs permanent quota exhaustion.

    Inspects status codes, response headers, error codes, and message bodies
    across OpenAI, Anthropic, Gemini, httpx, and generic gateways.
    """
    status = getattr(exc, "status_code", None)
    response = getattr(exc, "response", None)
    if status is None and response is not None:
        status = getattr(response, "status_code", None)

    msg = str(exc).lower()
    if response is not None:
        try:
            resp_text = getattr(response, "text", "")
            if resp_text:
                msg += " " + resp_text.lower()
        except Exception:
            pass

    # Extract body / error object if available (e.g. OpenAI / Anthropic / httpx)
    body = getattr(exc, "body", None)
    code = getattr(exc, "code", None)
    explicit_retry_after: float | None = None
    if isinstance(body, dict):
        err_obj = body.get("error") if isinstance(body.get("error"), dict) else body
        code = err_obj.get("code") or code
        msg += " " + str(err_obj.get("message", "")).lower()
        msg += " " + str(err_obj.get("type", "")).lower()
        reset_val = err_obj.get("reset_seconds") or body.get("reset_seconds")
        if reset_val is not None:
            try:
                explicit_retry_after = max(float(reset_val), 1.0)
            except (TypeError, ValueError):
                pass

    # Permanent quota exhaustion checks
    is_quota = (
        code == "insufficient_quota"
        or "insufficient_quota" in msg
        or "credit_balance_too_low" in msg
        or "credit balance" in msg
        or "requests per day" in msg
        or "check your plan and billing details" in msg
        or "exceeded your current quota" in msg
        or "usage_limit_reached" in msg
        or "key limit exceeded" in msg
        or ("limit exceeded" in msg and "limit" in msg)
        or ("permission_denied" in msg and "limit" in msg)
        or status == 402
    )

    if is_quota:
        return ErrorClassification(
            is_rate_limit=False,
            is_quota_exceeded=True,
            retry_after=None,
            error_message=str(exc),
        )

    # Rate limit checks (HTTP 429, RateLimitError, RESOURCE_EXHAUSTED rate limits, cooldowns)
    is_rate_limit = (
        status == 429
        or "rate_limit" in msg
        or "rate limit" in msg
        or "too many requests" in msg
        or "resource_exhausted" in msg
        or "throttled" in msg
        or "model_cooldown" in msg
        or "cooling down" in msg
        or type(exc).__name__ in ("RateLimitError",)
    )

    if not is_rate_limit:
        return ErrorClassification(
            is_rate_limit=False,
            is_quota_exceeded=False,
            retry_after=None,
            error_message=str(exc),
        )

    # Determine retry_after from headers, parsed body, or error message
    headers = getattr(response, "headers", None) if response is not None else None
    retry_after: float | None = explicit_retry_after
    if retry_after is None and headers:
        # OpenAI sometimes sends retry-after-ms
        ms_val = headers.get("retry-after-ms")
        if ms_val:
            try:
                retry_after = max(float(ms_val) / 1000.0, 1.0)
            except (TypeError, ValueError):
                pass

        if retry_after is None:
            raw = headers.get("retry-after")
            if raw:
                try:
                    retry_after = max(float(raw), 1.0)
                except (TypeError, ValueError):
                    pass

    if retry_after is None:
        match = re.search(r"(?:retry|try again) in (\d+(?:\.\d+)?)\s*s", msg)
        if match:
            try:
                retry_after = max(float(match.group(1)), 1.0)
            except (TypeError, ValueError):
                pass

    if retry_after is None:
        match_cooldown = re.search(r"reset_seconds[\"':\s]+(\d+(?:\.\d+)?)", msg)
        if match_cooldown:
            try:
                retry_after = max(float(match_cooldown.group(1)), 1.0)
            except (TypeError, ValueError):
                pass

    if retry_after is None:
        retry_after = RATE_LIMIT_BACKOFF_SECONDS

    return ErrorClassification(
        is_rate_limit=True,
        is_quota_exceeded=False,
        retry_after=retry_after,
        error_message=str(exc),
    )


def _retry_after_seconds(exc: Exception) -> float | None:
    """How long a 429 says to wait before trying again — delegating to classify_provider_error."""
    classification = classify_provider_error(exc)
    if classification.is_rate_limit:
        return classification.retry_after or RATE_LIMIT_BACKOFF_SECONDS
    return None


class ImageModelNotLoaded(RuntimeError):
    """The backend can generate images but has nothing in its image slot.

    Distinct from a generation failure because it is the one image error with
    an obvious remedy — load a model and try again — which is what
    `tools.image_tools` does with it.
    """


class ModelSlot(abc.ABC):
    """One loadable model position on one backend.

    Chat and image generation are the same problem twice over: a place that
    holds at most one model, a catalog of what could go in it, a way to put a
    model there and take it out again, and one rule for what to do when it's
    empty. Written twice, those two copies agreed by coincidence — this is the
    one copy, so `/admin` and the resolve-on-demand rule can't
    drift between slots.

    A slot caches what it believes is loaded. `/admin load` writes that
    directly, which is why the common path costs no round trip; a cold start
    asks the backend once.
    """

    kind: str = ""  # "chat" | "image", as /admin names it
    label: str = ""  # human-facing, e.g. "Image model"

    def __init__(self, engine: "InferenceEngine") -> None:
        self._engine = engine
        self._active: Optional[str] = None

    @property
    def active(self) -> Optional[str]:
        return self._active

    def set_active(self, model: Optional[str]) -> None:
        self._active = model

    @property
    @abc.abstractmethod
    def endpoint(self) -> Any:
        """The `config.Endpoint` this slot lives on."""

    @abc.abstractmethod
    async def list_available(self, client: Any = None) -> list[str]: ...

    @abc.abstractmethod
    async def list_loaded(self, client: Any = None) -> list[str]: ...

    @abc.abstractmethod
    async def load(self, model: str, client: Any = None) -> None: ...

    @abc.abstractmethod
    async def unload(self, client: Any = None) -> Optional[str]:
        """Free the slot. Returns a warning when it couldn't really be freed."""

    async def resolve(self, client: Any = None) -> Optional[str]:
        """What this slot should serve, loading something if it's empty.

        The rule, in one place for every slot: what's already loaded wins;
        failing that the first model the backend lists is loaded, because with
        nothing running there is nothing to choose between and the alternative
        is a slot that stays empty until someone notices. Nothing here picks
        *between* models — that's `/admin load`.

        None means the backend serves nothing at all, which is a real answer
        and the caller's to report.
        """
        if self._active:
            return self._active

        loaded = await self.list_loaded(client)
        if loaded:
            self.set_active(loaded[0])
            log.info(f"No {self.kind} model tracked; the backend has '{loaded[0]}' loaded.")
            return loaded[0]

        available = await self.list_available(client)
        if not available:
            return None

        model = available[0]
        try:
            await self.load(model, client)
        except Exception as exc:
            # Report the id anyway: on a backend with no real load step the
            # call is a formality and generating against it works regardless.
            log.warning(f"Could not load {self.kind} model '{model}': {exc}")
        self.set_active(model)
        log.info(f"Nothing in the {self.kind} slot; loaded '{model}'.")
        return model


class ChatSlot(ModelSlot):
    """The LLM position. Delegates to the engine's own model methods, which
    is where the per-backend knowledge already lives."""

    kind = "chat"
    label = "Model"

    @property
    def endpoint(self) -> Any:
        return config.chat

    def set_active(self, model: Optional[str]) -> None:
        super().set_active(model)
        config.model = model
        if hasattr(config, "chat") and config.chat and config.chat.model != model:
            from dataclasses import replace
            config.chat = replace(config.chat, model=model)

    async def list_available(self, client: Any = None) -> list[str]:
        return await self._engine.list_available_models(client)

    async def list_loaded(self, client: Any = None) -> list[str]:
        return await self._engine.list_loaded_models(client)

    async def load(self, model: str, client: Any = None) -> None:
        await self._engine.load_model(client, model)

    async def unload(self, client: Any = None) -> Optional[str]:
        target = self._active
        if not target:
            return None
        warning = await self._engine.unload_model(client, target)
        self.set_active(None)
        return warning


class ImageSlot(ModelSlot):
    """The diffusion position, on whichever endpoint `config.images` names.

    Holds exactly one model, and the backend reports it directly rather than
    as a list — hence the one-element wrapping below.
    """

    kind = "image"
    label = "Image model"

    @property
    def endpoint(self) -> Any:
        return config.images

    async def list_available(self, client: Any = None) -> list[str]:
        return await self._engine.list_image_models(client)

    async def list_loaded(self, client: Any = None) -> list[str]:
        loaded = await self._engine.loaded_image_model(client)
        return [loaded] if loaded else []

    async def load(self, model: str, client: Any = None) -> None:
        await self._engine.load_image_model(client, model)

    async def unload(self, client: Any = None) -> Optional[str]:
        await self._engine.unload_image_model(client)
        self.set_active(None)
        return None


class EmbeddingSlot(ModelSlot):
    """The embedding model position.

    Unlike chat/image, 'loading' here is just setting config.embedding_model
    and resetting the client — there is no VRAM load RPC. The slot still
    makes sense because it gives /admin load a consistent slot: embedding,
    persists the model name across restarts, surfaces stale-chunk warnings,
    and lets autocomplete list the models the endpoint actually serves.

    If the new model has a different vector dimension from what the DB was
    built with, subsequent writes will raise until /knowledge reembed has
    backfilled every chunk.
    """

    kind = "embedding"
    label = "Embedding model"

    @property
    def endpoint(self) -> Any:
        return config.embeddings

    def set_active(self, model: Optional[str]) -> None:
        super().set_active(model)
        from bananabot.rag import reset_embedding_client
        config.embedding_model = model
        reset_embedding_client()

    async def list_available(self, client: Any = None) -> list[str]:
        """List /v1/models from the embeddings endpoint, filtering for likely embedding models."""
        from openai import AsyncOpenAI
        try:
            emb_client = AsyncOpenAI(
                api_key=config.embeddings.api_key or "none",
                base_url=config.embeddings.base_url,
                timeout=10.0,
            )
            resp = await emb_client.models.list()
            all_models = [m.id for m in resp.data]
            # Heuristic: prefer models with 'embed' in the name; fall back to all
            embed_models = [m for m in all_models if "embed" in m.lower()]
            return embed_models or all_models
        except Exception:
            current = config.embedding_model
            return [current] if current else []

    async def list_loaded(self, client: Any = None) -> list[str]:
        current = config.embedding_model
        return [current] if current else []

    async def load(self, model: str, client: Any = None) -> None:
        """Set the active embedding model and probe the endpoint to confirm it works."""
        from bananabot.rag import embed_text, reset_embedding_client, embedding_status
        config.embedding_model = model
        reset_embedding_client()
        # Probe: catches wrong model name or unavailable endpoint early
        await embed_text("probe")
        # Warn about stale chunks so the admin knows to /knowledge reembed
        status = embedding_status()
        stale = status.get("stale_chunks", 0)
        if stale:
            log.warning(
                f"🧠 Embedding model set to '{model}'. "
                f"{stale} knowledge chunk(s) were embedded with a different model — "
                f"run /knowledge reembed to backfill them."
            )

    async def unload(self, client: Any = None) -> Optional[str]:
        self.set_active(None)
        return (
            "Cleared active embedding model. "
            "Queries will fail until a new model is loaded with `/admin load slot: embedding`."
        )


class GenerationResult(NamedTuple):
    """What a completed generation reports back to generation.py.

    A NamedTuple rather than a bare tuple so the fields have names at the
    engine boundary, while callers that unpack it positionally (the whole
    existing call path does) keep working unchanged.
    """

    reply: str
    model: str
    used_vision: bool
    token_count: int
    tokens_per_second: float
    reasoning: str
    tool_events: list[dict]
    finish_reason: Optional[str] = None


@dataclass
class GenerationRequest:
    """One resolved generation, as an engine sees it.

    `model_id` is already resolved here — it is whichever model the backend
    has loaded (see generation.resolve_model), looked up once in
    `generate_response` rather than separately inside each backend.
    """

    client: Any
    system_prompt: str
    messages: list[Any]  # generation.ChatMessage
    username: str
    model_id: str
    # Our own display name, as it appears on our turns in the conversation.
    # Only `_finalize` uses it, to take it back off if the model copies it.
    bot_name: str = ""
    on_update: OnUpdate | None = None
    channel_id: int | None = None
    response_format: dict | None = None
    tools: list[Callable] | None = None
    # Tri-state. None leaves the model's own default alone; False asks the
    # backend to skip the reasoning pass entirely. Not every model can honour
    # it — reasoning-native models (R1 distills, QwQ) have no switch, and
    # backends without one ignore this — so it is a request, not a guarantee.
    enable_thinking: bool | None = None
    # Per-request, engine-specific fields to merge into the outgoing payload.
    # A backend that extends a standard wire format (Unsloth over the OpenAI
    # API, say) puts its extras here rather than threading another argument
    # through every layer — and unlike engine state, this is per-request, so
    # concurrent generations against the one engine singleton can't collide.
    extra_body: dict[str, Any] = field(default_factory=dict)
    continuation_from: str = ""
    show_artifacts: bool = True
    show_tools: bool = False
    show_thinking: bool = False

    @property
    def has_images(self) -> bool:
        return any(getattr(m, "images", None) for m in self.messages)


class StreamAccumulator:
    """The running state of one in-flight generation.

    Engines feed fragments in as their SDK produces them; everything else —
    when to push a live update, how the reasoning/tool trace is ordered, how
    many tokens went by — is handled here so both backends behave identically
    from the user's side.

    On ordering: `tool_events` is a single interleaved list of "thinking",
    "call" and "result" entries that helpers.format_thinking_trace() renders
    in sequence. For that to read correctly, the reasoning that preceded a
    tool call has to be committed *before* the call is, which is what
    `flush_reasoning()` does and why `record_calls()` calls it first.
    """

    def __init__(
        self,
        model_id: str,
        on_update: OnUpdate | None,
        *,
        show_artifacts: bool = True,
        show_tools: bool = False,
        show_thinking: bool = False,
        on_file_attachments: Callable[[list[tuple[str, bytes]]], Awaitable[None]] | None = None,
    ) -> None:
        self.model_id = model_id
        self._on_update = on_update
        self._on_file_attachments = on_file_attachments
        self.show_artifacts = show_artifacts
        self.show_tools = show_tools
        self.show_thinking = show_thinking
        # Silence, not total elapsed time, is what ends a generation early:
        # a stream still producing tokens is making progress however long it
        # takes, while a quiet one holds its channel's lock for nothing.
        self.idle_timeout = float(config.stream_idle_timeout_seconds)
        self.finish_reason: Optional[str] = None
        self.paused_until: Optional[float] = None
        self.pause_message: Optional[str] = None
        self.reset()

    def reset(self) -> None:
        """Drop everything accumulated so far, for a retried attempt."""
        self.reply = ""
        self.reasoning = ""
        # Estimated from the stream (one per fragment/delta), and only used
        # when the backend doesn't report real counts of its own.
        self.token_count = 0
        self.tool_events: list[dict] = []
        self.artifacts: list[str] = []
        self.used_vision = False
        self.timed_out = False
        self.finish_reason = None
        self.paused_until = None
        self.pause_message = None
        # Authoritative counts/rates, where the backend supplies them —
        # LM Studio's per-fragment `tokensCount` and prediction stats, or an
        # OpenAI-compatible server's `usage` chunk. These win at finalize.
        self.reported_token_count: int = 0
        self.reported_tokens_per_second: float | None = None
        self._state = "writing"
        self._flushed_reasoning = 0
        self._last_update = time.monotonic()
        self._started = time.monotonic()

    async def notify_paused(
        self, wait_seconds: float, attempt: int, max_attempts: int
    ) -> None:
        """Inform live status that the generation is paused for a rate limit."""
        self.paused_until = time.monotonic() + wait_seconds
        self.pause_message = (
            f"Rate limit reached — pausing for {wait_seconds:.0f}s before resuming… "
            f"[attempt {attempt}/{max_attempts}]"
        )
        from bananabot.generation import active_ops

        for op in active_ops.values():
            if op.task == asyncio.current_task():
                op.pause_status = f"⏳ *{self.pause_message}*"
                break

    def clear_pause(self) -> None:
        self.paused_until = None
        self.pause_message = None
        from bananabot.generation import active_ops

        for op in active_ops.values():
            if op.task == asyncio.current_task():
                op.pause_status = None
                break

    # ── What the user has already seen ────────────────────────────────────

    @property
    def has_output(self) -> bool:
        """True once anything at all has been produced.

        This is the retry gate. Restarting an attempt resets `reply` and
        `reasoning` to "", but the LiveView on the Discord side keeps its
        ingest offset — a position in the *old* attempt's text — so a silent
        retry after something has been streamed desyncs the two and strands
        stale committed messages on screen.
        """
        return bool(self.reply.strip() or self.reasoning.strip() or self.tool_events)

    @property
    def elapsed(self) -> float:
        return time.monotonic() - self._started

    # ── Ingest ────────────────────────────────────────────────────────────

    def add_reply(self, text: str, tokens: int = 1) -> None:
        if not text:
            return
        self.reply += text
        self.token_count += max(tokens, 0)
        if self.reply.strip():
            self._state = "writing"

    def add_reasoning(self, text: str, tokens: int = 1) -> None:
        if not text:
            return
        self.reasoning += text
        self.token_count += max(tokens, 0)
        self._state = "animation"

    def begin_reasoning(self, tokens: int = 0) -> None:
        """The model opened its reasoning channel, with no text yet."""
        self.token_count += max(tokens, 0)
        self._state = "animation"

    def end_reasoning(self) -> None:
        """The model closed its reasoning channel; back to reply text."""
        self._state = "writing"

    def report_tokens(self, count: int) -> None:
        """Record a real token count from the backend for one round.

        Kept apart from `token_count` rather than folded into it: the
        estimate is still being tallied per fragment as the round streams, so
        adding to the same counter would double-count every round that
        reports usage.
        """
        if isinstance(count, int) and count > 0:
            self.reported_token_count += count

    # ── Trace ─────────────────────────────────────────────────────────────

    def flush_reasoning(self) -> None:
        """Commit reasoning produced since the last flush as a trace entry."""
        pending = self.reasoning[self._flushed_reasoning:]
        self._flushed_reasoning = len(self.reasoning)
        if pending.strip():
            self.tool_events.append({"type": "thinking", "content": pending})

    def record_artifact(self, text: str) -> None:
        """Commit an intermediate pre-tool monologue / commentary artifact."""
        clean = text.strip()
        if not clean:
            return
        self.flush_reasoning()
        self.artifacts.append(clean)
        self.tool_events.append({"type": "artifact", "content": clean})
        if self.show_artifacts:
            if self.reply and not self.reply.endswith("\n\n"):
                if self.reply.endswith("\n"):
                    self.reply += f"\n{clean}\n\n"
                else:
                    self.reply += f"\n\n{clean}\n\n"
            else:
                self.reply += f"{clean}\n\n"
            self._state = "writing"

    def record_calls(self, calls: list[dict]) -> None:
        """Record tool calls about to run. `calls` items are
        {"id": ..., "name": ..., "args": {...}}."""
        self.flush_reasoning()
        for call in calls:
            self.tool_events.append(
                {
                    "type": "call",
                    "id": call.get("id") or "unknown",
                    "name": call.get("name") or "unknown",
                    "args": call.get("args") or {},
                }
            )

    def record_result(self, call_id: str, content: str) -> None:
        self.tool_events.append(
            {"type": "result", "id": call_id or "unknown", "content": content}
        )

    async def record_tool_files(self, files: list[tuple[str, bytes]]) -> None:
        """Record file attachments produced by a tool and notify the live view to attach and split."""
        if not files:
            return
        await self.push(force=True)
        if self._on_file_attachments:
            try:
                await self._on_file_attachments(files)
            except Exception as exc:
                log.warning(f"Failed delivering file attachments to live view: {exc}")

    # ── Live updates ──────────────────────────────────────────────────────

    async def emit(self, text: str, state: str) -> None:
        """Push one live update, swallowing rendering failures.

        A Discord edit that fails (rate limit, deleted message, oversized
        payload) must never take the generation down with it — the reply is
        still being produced and can still be finalized.
        """
        if not self._on_update:
            return
        try:
            await self._on_update(text, self.model_id, state)
        except Exception as exc:
            log.debug(f"Live update failed ({state}): {exc}")

    async def push(self, *, force: bool = False) -> None:
        """Push a throttled live update for whatever is current.

        The two states are throttled differently because they are throttled
        for different reasons. Writing is rate-limit protection: keep edits
        this far apart, measured from the last one. Animation is a frame
        clock: draw once per frame of the shared grid (`helpers.frame_index`),
        which both bounds the rate *and* keeps this driver in step with the
        ticker in generation.py. Measuring a frame from the last push instead
        let each edit's own latency push the next one further off the grid,
        until a frame fell between two draws and the act skipped a glyph.
        """
        if not self._on_update:
            return
        now = time.monotonic()
        if not force:
            if self._state == "animation":
                if frame_index(now) == frame_index(self._last_update):
                    return
            elif now - self._last_update < WRITING_UPDATE_INTERVAL:
                return
        text = self.reasoning if self._state == "animation" else self.reply
        if not text.strip():
            return
        self._last_update = now
        await self.emit(text, self._state)

    # There is deliberately no live "about to run these tools" announcement.
    # It used to fire here, once per round, to fill the gap while tools ran.
    # Two problems, and the second is why it's gone rather than gated: the
    # typing indicator already covers that gap (run_managed_request starts
    # _keep_typing for every message-triggered request), and a line the
    # harness writes into the reply is indistinguishable, once the message is
    # read back as channel history, from something the model wrote itself —
    # so the model learned the format and started emitting fake tool calls as
    # plain text, then waiting for results that never came. Tool calls are
    # still recorded (record_calls) and still shown after the fact, in the
    # trace thread or the inline block; nothing is injected mid-stream.


class InferenceEngine(abc.ABC):
    """Everything the rest of the bot needs from an inference backend."""

    # ── Lifecycle ─────────────────────────────────────────────────────────

    def configure(self) -> None:
        """One-time, process-wide setup performed before the bot connects."""
        return None

    @abc.abstractmethod
    async def create_client(self) -> Any:
        """Build and open the long-lived client used for the whole bot lifetime."""

    @abc.abstractmethod
    async def close_client(self, client: Any) -> None: ...

    def reports_loaded_status(self) -> bool:
        """Whether this engine reliably tracks and reports models resident in GPU VRAM.

        Returns False for routers (OmniRoute, 9Router) and generic APIs (OpenAI, Anthropic)
        where requests route dynamically on demand rather than keeping models loaded in VRAM.
        """
        return False

    def is_router(self) -> bool:
        """Whether this engine functions as an AI gateway or router across multiple providers."""
        return hasattr(self, "gateway_name") or type(self).__name__ in ("OmniRouteEngine", "NineRouterEngine")

    @abc.abstractmethod
    async def is_reachable(self, client: Any) -> bool: ...

    # ── Slots ─────────────────────────────────────────────────────────────

    @property
    def slots(self) -> dict[str, ModelSlot]:
        """Every model position this backend has, keyed as /admin names them.

        Built once and cached on the instance: a slot holds what it believes
        is loaded, so rebuilding the dict would throw that away and put a
        round trip back on every request.

        The image slot is absent — not empty — on a backend that can't draw,
        which is what lets /admin offer only what exists rather
        than each re-deriving it from `supports_image_generation()`.
        """
        cached = getattr(self, "_slots", None)
        if cached is None:
            cached = {"chat": ChatSlot(self)}
            if self.supports_image_generation():
                cached["image"] = ImageSlot(self)
            cached["embedding"] = EmbeddingSlot(self)
            # Seed the embedding slot's active state from config so it
            # reflects what was persisted on startup without a round trip.
            if config.embedding_model:
                cached["embedding"].set_active(config.embedding_model)
            self._slots = cached
        return cached

    # ── Models ────────────────────────────────────────────────────────────
    #
    # The per-backend half of the slots above: a slot says *what* to ask, and
    # these say how to ask this particular server. Call them through the slot
    # rather than directly — it is the slot that caches, resolves and reports.
    #
    # `client` may be None: /admin's autocomplete and panel call these
    # without one, so every implementation has to cope with that (typically
    # by opening a short-lived client of its own).

    @abc.abstractmethod
    async def list_available_models(self, client: Any) -> list[str]: ...

    @abc.abstractmethod
    async def list_loaded_models(self, client: Any) -> list[str]: ...

    # There is deliberately no `default_model`. Nothing here nominates a model
    # to answer with: `generation.resolve_model` takes the first *loaded* one,
    # which on a hosted API or a plain OpenAI-compatible server is the first
    # one served (nothing is ever resident there, so the two lists are equal),
    # and on LM Studio or Unsloth is genuinely what is in VRAM. An engine that
    # nominated a model would be asking the backend to load something no admin
    # asked for.

    async def discover_vision_models(self, client: Any) -> set[str]:
        """Which of this backend's models can actually see images.

        The default is "no idea", which is honest for a backend with no
        capability endpoint. Nothing is re-routed on the strength of this —
        the loaded model answers regardless — but it decides whether an image
        request is logged as suspect (generation.warn_if_blind), so a backend
        that can tell should say so. `VISION_MODELS` in the config fills the
        gap by hand wherever discovery can't.
        """
        return set()

    async def refresh_model_capabilities(self, client: Any) -> None:
        """Refresh the shared vision-capable model set (bananabot.model_state).

        Whatever the engine discovers is the whole answer. There used to be a
        `VISION_MODELS` config to union in by hand; it existed to correct a
        bad guess back when the guess decided *routing*, and now that it only
        decides whether a line is logged, a config knob is more upkeep than
        the mistake it prevents.
        """
        from bananabot.model_state import set_vision_capable_models

        try:
            vision_capable = await self.discover_vision_models(client)
        except Exception as exc:
            log.warning(f"Could not discover vision-capable models: {exc}")
            vision_capable = set()

        set_vision_capable_models(vision_capable)

        if vision_capable:
            log.info(f"Vision-capable models: {sorted(vision_capable)}")
        else:
            log.info(
                "No vision-capable models identified. Image requests go to the "
                "loaded model as-is."
            )

    # ── Image generation ──────────────────────────────────────────────────
    #
    # Optional, and separate from everything above: a backend that generates
    # images keeps them in their own model slot, loaded and unloaded
    # independently of the LLM. Unsupported by default so the `generate_image`
    # tool can ask rather than the tool registry having to know which engine
    # is configured.

    def supports_image_generation(self) -> bool:
        return False

    async def generate_image(self, client: Any, prompt: str, size: str) -> bytes:
        """Render `prompt` and return the image bytes (PNG).

        Raises `ImageModelNotLoaded` when the backend has no image model in
        its slot, which the caller may answer by loading one and retrying.
        """
        raise NotImplementedError(f"{self.describe()} cannot generate images.")

    async def list_image_models(self, client: Any) -> list[str]:
        """Image models this backend could load. Empty when it can't say."""
        return []

    async def loaded_image_model(self, client: Any) -> Optional[str]:
        """Whatever is in the image slot, or None."""
        return None

    async def load_image_model(self, client: Any, model: str) -> None:
        raise NotImplementedError(f"{self.describe()} cannot load image models.")

    async def unload_image_model(self, client: Any) -> None:
        raise NotImplementedError(f"{self.describe()} cannot unload image models.")

    @abc.abstractmethod
    async def load_model(self, client: Any, model: str) -> None:
        """Load/JIT-warm `model`. Raise on failure."""

    @abc.abstractmethod
    async def unload_model(self, client: Any, model: str) -> Optional[str]:
        """Unload `model` if the backend supports it. Returns an optional
        warning to surface to the user when it can't actually unload."""

    # ── Presentation ──────────────────────────────────────────────────────

    @abc.abstractmethod
    def connection_error_hint(self) -> str:
        """User-facing hint shown when a request fails to connect."""

    @abc.abstractmethod
    def describe(self) -> str:
        """One-line description of the endpoint in use, for logs/UI."""

    # ── Generation ────────────────────────────────────────────────────────

    @abc.abstractmethod
    async def _generate(
        self, request: GenerationRequest, acc: StreamAccumulator
    ) -> None:
        """Run one full generation, feeding `acc` as output arrives.

        Implementations own only the backend-specific parts: building their
        SDK's request shape, iterating its stream, and executing tool calls.
        Retries, the reasoning fallback, the final live update, timing and
        logging are all handled by `generate_response` around this.

        Must raise `asyncio.CancelledError` through untouched (that is /ftg),
        and should set `acc.timed_out` rather than raising when a stream goes
        quiet for `acc.idle_timeout`.
        """

    async def generate_response(
        self,
        *,
        client: Any,
        system_prompt: str,
        messages: list[Any],
        username: str,
        bot_name: str = "",
        on_update: OnUpdate | None = None,
        channel_id: int | None = None,
        response_format: dict | None = None,
        tools: list[Callable] | None = None,
        enable_thinking: bool | None = None,
        continuation_from: str = "",
        show_artifacts: bool = True,
        show_tools: bool = False,
        show_thinking: bool = False,
        on_file_attachments: Callable[[list[tuple[str, bytes]]], Awaitable[None]] | None = None,
    ) -> GenerationResult:
        """Stream a chat completion from this engine.

        Returns (reply, model_used, used_vision, token_count,
        tokens_per_second, reasoning, tool_events, finish_reason).
        """
        from bananabot.generation import resolve_model, warn_if_blind

        # Which model answers is not this layer's decision, nor any caller's:
        # it is whichever one the backend has loaded. Resolved per request
        # rather than held, so an /admin load between two requests takes
        # effect on the second without anything having to invalidate a cache.
        model_id = await resolve_model(client)
        if not model_id:
            raise RuntimeError("No model is loaded — ask an admin to run /admin load.")

        if any(getattr(m, "images", None) for m in messages):
            warn_if_blind(model_id)

        request = GenerationRequest(
            client=client,
            system_prompt=system_prompt,
            messages=messages,
            username=username,
            model_id=model_id,
            bot_name=bot_name,
            on_update=on_update,
            channel_id=channel_id,
            response_format=response_format,
            tools=tools,
            enable_thinking=enable_thinking,
            continuation_from=continuation_from,
            show_artifacts=show_artifacts,
            show_tools=show_tools,
            show_thinking=show_thinking,
        )
        acc = StreamAccumulator(
            model_id,
            on_update,
            show_artifacts=show_artifacts,
            show_tools=show_tools,
            show_thinking=show_thinking,
            on_file_attachments=on_file_attachments,
        )

        try:
            await self._run_with_retries(request, acc)
        finally:
            self._clear_cancel_handle(channel_id)

        result = self._finalize(request, acc)

        # Settle the live view last, on the finished text. `push()` throttles,
        # so the tail of the reply has not been shown yet — and `_finalize`
        # may still have changed it (appending a cut-short notice, lifting
        # inline reasoning out of the answer). Emitting before that ran would
        # leave the user looking at neither.
        if result.reply.strip():
            await acc.emit(result.reply, "writing")

        self.log_completion(request, result)
        return result

    async def _run_with_retries(
        self, request: GenerationRequest, acc: StreamAccumulator
    ) -> None:
        """Run generation with retries for transient errors and rate limits.

        Distinguishes between:
        1. Permanent quota exhaustion (e.g. insufficient_quota / daily limits):
           raises ProviderQuotaExceededError immediately so higher layers can offer
           continuation with a different model or router.
        2. Transient rate limits (429 / RPM / TPM): retried up to MAX_RATE_LIMIT_RETRIES
           times, respecting Retry-After headers and exponential backoff. If output was
           already streamed mid-generation, generation is paused cleanly and
           resumed seamlessly from the last accumulated text rather than aborted.
        3. Other transient errors (e.g. connection resets before first token):
           retried up to MAX_ATTEMPTS times, only if nothing has been output yet.
        """
        import random

        backoff = INITIAL_BACKOFF_SECONDS
        rate_limit_attempts = 0
        general_attempts = 0

        while True:
            try:
                await self._generate(request, acc)
                acc.clear_pause()
                return
            except asyncio.CancelledError:
                acc.clear_pause()
                log.debug("Generation cancelled.")
                raise
            except Exception as exc:
                classification = classify_provider_error(exc)

                if classification.is_quota_exceeded:
                    acc.clear_pause()
                    log.warning(f"Provider quota exhausted on {request.model_id}: {exc}")
                    raise ProviderQuotaExceededError(
                        str(exc),
                        model=request.model_id,
                        engine_name=self.describe(),
                        partial_reply=acc.reply,
                    )

                if classification.is_rate_limit:
                    rate_limit_attempts += 1
                    if rate_limit_attempts > MAX_RATE_LIMIT_RETRIES:
                        acc.clear_pause()
                        log.error(
                            f"Rate limit exceeded maximum retries ({MAX_RATE_LIMIT_RETRIES}) on {request.model_id}: {exc}"
                        )
                        raise

                    wait = (
                        classification.retry_after
                        if classification.retry_after is not None
                        else backoff + random.uniform(0.5, 2.0)
                    )
                    log.warning(
                        f"Rate limit encountered on {request.model_id} (attempt {rate_limit_attempts}/{MAX_RATE_LIMIT_RETRIES}). "
                        f"Waiting {wait:.1f}s before resuming… Error: {exc}"
                    )

                    if acc.has_output:
                        # Mid-stream rate limit: pause, notify Discord LiveView, wait, and resume
                        await acc.notify_paused(wait, rate_limit_attempts, MAX_RATE_LIMIT_RETRIES)
                        start_sleep = time.monotonic()
                        while time.monotonic() - start_sleep < wait:
                            remaining = max(1.0, wait - (time.monotonic() - start_sleep))
                            await acc.notify_paused(remaining, rate_limit_attempts, MAX_RATE_LIMIT_RETRIES)
                            await asyncio.sleep(min(1.0, remaining))
                        acc.clear_pause()

                        # Pass current accumulated reply as continuation base for the next attempt
                        request.continuation_from = acc.reply
                        acc.flush_reasoning()
                    else:
                        acc.reset()
                        await asyncio.sleep(wait)

                    backoff *= 2.0
                    continue

                # General transient failure
                general_attempts += 1
                if general_attempts >= MAX_ATTEMPTS or acc.has_output:
                    acc.clear_pause()
                    log.error(f"Generation failed after {general_attempts} attempt(s): {exc}")
                    raise

                wait = backoff + random.uniform(0.1, 0.5)
                log.warning(f"Attempt {general_attempts} failed: {exc}. Retrying in {wait:.1f}s…")
                acc.reset()
                await asyncio.sleep(wait)
                backoff *= 2.0

    def _finalize(
        self, request: GenerationRequest, acc: StreamAccumulator
    ) -> GenerationResult:
        """Shared epilogue: notices, reasoning recovery, trace flush, logging."""
        # Our own entries in the window are written `<M 7 BananaBot>…</M>`, so
        # that a model reading a dozen speakers can find itself among them.
        # A model that copies the format back is answering correctly in the
        # wrong shape; take the wrapper off rather than ship it to the channel,
        # where it would be read back as our own prose next turn and compound.
        # `Name:` too — the format is gone, but it is still sitting in the
        # history of every channel this bot has ever talked in.
        acc.reply = re.sub(r"^\s*<M \d+(?: ->[\d?]+)?[^>\n]*>\s*", "", acc.reply)
        acc.reply = re.sub(r"\s*</M>\s*$", "", acc.reply)
        if request.bot_name:
            acc.reply = re.sub(
                rf"^\s*{re.escape(request.bot_name)}\s*:\s*", "", acc.reply
            )

        if acc.timed_out:
            acc.reply += (
                f"\n\n⚠️ *(Response cut short: no output for "
                f"{config.stream_idle_timeout_seconds}s)*"
            )

        # Models without a separate reasoning channel inline it in the reply
        # behind <thought>/<|channel>thought/[THOUGHT] style delimiters.
        # Recover it before the trace is flushed so it lands in the thinking
        # thread rather than being shown to the user as part of the answer.
        if not acc.reasoning:
            matches = list(re.finditer(config.reasoning_regex, acc.reply))
            if matches:
                thoughts = [
                    text
                    for match in matches
                    if (text := next((g for g in match.groups() if g), "").strip())
                ]
                acc.reasoning = "\n\n".join(thoughts)
                acc.reply = re.sub(config.reasoning_regex, "", acc.reply).strip()

        acc.flush_reasoning()

        if not acc.reply.strip() and not acc.reasoning.strip():
            log.warning(f"Model {acc.model_id} returned an empty response.")

        tokens = acc.reported_token_count or acc.token_count
        tps = acc.reported_tokens_per_second
        if tps is None:
            tps = tokens / acc.elapsed if acc.elapsed > 0 else 0.0

        return GenerationResult(
            reply=acc.reply,
            model=acc.model_id,
            used_vision=acc.used_vision,
            token_count=tokens,
            tokens_per_second=tps,
            reasoning=acc.reasoning,
            tool_events=acc.tool_events,
            finish_reason=acc.finish_reason,
        )

    # ── Cancellation plumbing ─────────────────────────────────────────────

    def _set_cancel_handle(self, channel_id: int | None, handle: Any) -> None:
        """Publish a handle /ftg can cancel directly.

        Engines that can stop a request at the protocol level register one
        here; the rest leave it unset and /ftg falls back to cancelling the
        asyncio task (which generation.py handles as a CancelledError).
        """
        if channel_id is None:
            return
        from bananabot.generation import active_ops

        op = active_ops.get(channel_id)
        if op is not None:
            op.stream = handle

    def _clear_cancel_handle(self, channel_id: int | None) -> None:
        self._set_cancel_handle(channel_id, None)

    # ── Logging ───────────────────────────────────────────────────────────

    @staticmethod
    def log_completion(
        request: GenerationRequest, result: GenerationResult
    ) -> None:
        from bananabot.helpers import capability_badges

        tag = capability_badges(
            result.used_vision, result.reasoning, result.tool_events
        )
        log.info(
            f"{tag} [{request.username}] → {result.model} "
            f"({result.token_count} tokens, {result.tokens_per_second:.1f} tps)"
        )


# ── Registry ──────────────────────────────────────────────────────────────────
#
# Resolved lazily by module path so importing this file never drags in a
# backend SDK the deployment doesn't use — an Unsloth-only install shouldn't
# need `lmstudio` importable, and vice versa.

_ENGINES: dict[str, tuple[str, str]] = {
    "openai": ("bananabot.engines.openai_engine", "OpenAIEngine"),
    "unsloth": ("bananabot.engines.unsloth_engine", "UnslothEngine"),
    "lms": ("bananabot.engines.lmstudio_engine", "LMStudioEngine"),
    "anthropic": ("bananabot.engines.anthropic_engine", "AnthropicEngine"),
    "gemini": ("bananabot.engines.gemini_engine", "GeminiEngine"),
    "omniroute": ("bananabot.engines.omniroute_engine", "OmniRouteEngine"),
    "9router": ("bananabot.engines.ninerouter_engine", "NineRouterEngine"),
    "ninerouter": ("bananabot.engines.ninerouter_engine", "NineRouterEngine"),
    "g4f": ("bananabot.engines.openai_engine", "OpenAIEngine"),
    "llamacpp": ("bananabot.engines.openai_engine", "OpenAIEngine"),
}

_DEFAULT_ENGINE = "openai"


def get_engine(name: str | None = None) -> InferenceEngine:
    """Build a fresh engine instance for `name` (default: the configured one)."""
    key = (name or config.chat.engine or "").lower()
    if key not in _ENGINES:
        log.warning(
            f"Unknown INFERENCE_ENGINE '{key}'; falling back to '{_DEFAULT_ENGINE}'. "
            f"Valid values: {', '.join(sorted(_ENGINES))}."
        )
        key = _DEFAULT_ENGINE

    module_path, class_name = _ENGINES[key]
    module = importlib.import_module(module_path)
    engine_cls: type[InferenceEngine] = getattr(module, class_name)
    return engine_cls()


_engine: InferenceEngine | None = None


def get_active_engine() -> InferenceEngine:
    """Return the active engine instance, initializing it lazily on first access."""
    global _engine
    if _engine is None:
        _engine = get_engine()
    return _engine


def set_active_engine(new_engine: InferenceEngine) -> None:
    """Update the active engine instance during runtime router switching."""
    global _engine
    _engine = new_engine


class _EngineProxy:
    """Dynamic proxy delegating all attribute lookups to the currently active engine.

    This ensures that modules that did `from bananabot.engines import engine` at
    startup transparently route calls to the newly active engine whenever
    the router is switched on the fly.
    """

    @property
    def __class__(self):
        return get_active_engine().__class__

    def __getattr__(self, name: str) -> Any:
        return getattr(get_active_engine(), name)

    def __repr__(self) -> str:
        return repr(get_active_engine())


engine: Any = _EngineProxy()


if TYPE_CHECKING:  # the singleton above, for type checkers and IDEs
    engine: InferenceEngine


def __getattr__(name: str) -> Any:
    """Lazily load concrete engine classes when imported from bananabot.engines."""
    _lazy_engines = {
        "OpenAIEngine": ("bananabot.engines.openai_engine", "OpenAIEngine"),
        "AnthropicEngine": ("bananabot.engines.anthropic_engine", "AnthropicEngine"),
        "GeminiEngine": ("bananabot.engines.gemini_engine", "GeminiEngine"),
        "LMStudioEngine": ("bananabot.engines.lmstudio_engine", "LMStudioEngine"),
        "NineRouterEngine": ("bananabot.engines.ninerouter_engine", "NineRouterEngine"),
        "OmniRouteEngine": ("bananabot.engines.omniroute_engine", "OmniRouteEngine"),
        "UnslothEngine": ("bananabot.engines.unsloth_engine", "UnslothEngine"),
    }
    if name in _lazy_engines:
        mod_name, attr_name = _lazy_engines[name]
        mod = importlib.import_module(mod_name)
        return getattr(mod, attr_name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


