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
import importlib
import re
import time
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Awaitable, Callable, NamedTuple, Optional

from bananabot.config import config
from bananabot.helpers import frame_index
from bananabot.log import get_logger
from bananabot.reply_details import ReplyDetails, tools_from_events

log = get_logger(__name__)

# on_update(accumulated_text, model_id, state) — state is "animation" or
# "writing".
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

class ImageModelNotLoaded(RuntimeError):
    """The image backend can generate images but has nothing in its slot.

    Raised by model_backends' image backends; reported by the image tool so
    an admin can load a model.
    """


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
    details: Optional[ReplyDetails] = None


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
    show_artifacts: bool = True
    show_tools: bool = False
    show_thinking: bool = False

    @property
    def has_images(self) -> bool:
        return any(getattr(m, "images", None) for m in self.messages)


# A model stuck in a loop repeats the same stretch of text over and over until
# the token limit or the idle timeout ends it — minutes of channel lock and a
# wall of garbage. LOOP_COPIES identical consecutive copies of one stretch at
# least LOOP_MIN_PERIOD characters long is not something a real answer does
# (a table's rows differ; code repeats lines, not whole multi-line runs six
# times over), so the stream is ended there and the copies trimmed to one.
LOOP_MIN_PERIOD = 30
LOOP_MAX_PERIOD = 800
LOOP_COPIES = 6
LOOP_CHECK_EVERY = 200  # characters between checks


def repeated_tail(text: str) -> int:
    """Length of the stretch the end of `text` repeats LOOP_COPIES times, or 0."""
    n = len(text)
    for period in range(LOOP_MIN_PERIOD, min(LOOP_MAX_PERIOD, n // LOOP_COPIES) + 1):
        chunk = text[n - period:]
        if all(
            text[n - (k + 1) * period:n - k * period] == chunk
            for k in range(1, LOOP_COPIES)
        ):
            return period
    return 0


# ── Retrying a round that produced nothing ────────────────────────────────────
#
# Gateways (OmniRoute and friends) fail a request whose upstream never sent a
# first event — "Stream produced no non-ping SSE event within 95000ms",
# "Stream ended before producing a non-ping SSE event" — and a provider under
# load answers 502/503/504/529. When that happens before a single token,
# reasoning fragment or tool-call delta arrived, nothing of the round exists
# yet: re-sending it replays no output and no side effect (tools of earlier
# rounds already ran and their results are part of what is re-sent). Any
# failure after output still propagates as it always has.

_EMPTY_STREAM_MARKERS = (
    "non-ping sse event",
    "stream ended before",
    "no non-ping",
    "upstream connect error",
    "empty response",
)
_TRANSIENT_STATUSES = {502, 503, 504, 520, 521, 522, 523, 524, 529}
_TRANSIENT_CLASSES = {
    "APIConnectionError", "APITimeoutError", "RemoteProtocolError",
    "ReadError", "ConnectError", "ServerDisconnectedError",
}


def is_transient_empty_failure(exc: BaseException) -> bool:
    """Whether `exc` is a provider failure worth re-sending a still-empty round for."""
    if not isinstance(exc, Exception):
        return False
    text = str(exc).lower()
    if any(marker in text for marker in _EMPTY_STREAM_MARKERS):
        return True
    status = getattr(exc, "status_code", None) or getattr(getattr(exc, "response", None), "status_code", None)
    if isinstance(status, int):
        return status in _TRANSIENT_STATUSES
    return any(cls.__name__ in _TRANSIENT_CLASSES for cls in type(exc).__mro__)


def round_output_mark(acc: "StreamAccumulator") -> tuple[int, int, int, int]:
    """A fingerprint of everything a round can add, to tell whether it added any."""
    return (len(acc.reply), len(acc.reasoning), len(acc.artifacts), len(acc.tool_events))


async def retry_empty_round(acc: "StreamAccumulator", run: Callable[[], Awaitable[Any]]) -> Any:
    """Run one model round, re-sending it (config.stream_retry_attempts times,
    with backoff) when it fails transiently before producing anything."""
    import asyncio

    attempts = max(0, int(config.stream_retry_attempts))
    for attempt in range(attempts + 1):
        mark = round_output_mark(acc)
        try:
            return await run()
        except Exception as exc:
            if (
                attempt >= attempts
                or round_output_mark(acc) != mark
                or not is_transient_empty_failure(exc)
            ):
                raise
            delay = 2.0 * (attempt + 1)
            log.warning(
                f"{acc.model_id} failed before producing anything ({exc}); "
                f"re-sending the round in {delay:.0f}s (retry {attempt + 1}/{attempts})."
            )
            await asyncio.sleep(delay)


@dataclass
class ModelRound:
    """One model round: what the backend reported for it (None: it didn't) and
    what was seen streaming, to estimate the rest."""

    first_output: float | None = None
    last_output: float | None = None
    ended: float | None = None
    input_tokens: int | None = None
    cached_tokens: int | None = None
    output_tokens: int | None = None
    thinking_tokens: int | None = None
    streamed_tokens: int = 0
    reply_chars: int = 0
    reasoning_chars: int = 0
    argument_chars: int = 0

    @property
    def output(self) -> int:
        if self.output_tokens is not None:
            return self.output_tokens
        # Tool-call arguments stream without a token tally of their own.
        return self.streamed_tokens + self.argument_chars // 4

    @property
    def reasoning_share(self) -> float:
        total = self.reply_chars + self.reasoning_chars + self.argument_chars
        return self.reasoning_chars / total if total else 0.0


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
        update_interval: float | None = None,
    ) -> None:
        self.model_id = model_id
        self._on_update = on_update
        # How far apart "writing" updates are kept. Discord edits want
        # WRITING_UPDATE_INTERVAL; a caller that isn't editing a message
        # (live voice, speaking each sentence as it lands) asks for less.
        self._writing_interval = WRITING_UPDATE_INTERVAL if update_interval is None else update_interval
        self._on_file_attachments = on_file_attachments
        self.show_artifacts = show_artifacts
        self.show_tools = show_tools
        self.show_thinking = show_thinking
        # Silence, not total elapsed time, is what ends a generation early:
        # a stream still producing tokens is making progress however long it
        # takes, while a quiet one holds its channel's lock for nothing.
        self.idle_timeout = float(config.stream_idle_timeout_seconds)
        self.finish_reason: Optional[str] = None
        self.reply = ""
        self.reasoning = ""
        # Estimated from the stream (one per fragment/delta), and only used
        # when the backend doesn't report real counts of its own.
        self.token_count = 0
        self.tool_events: list[dict] = []
        self.artifacts: list[str] = []
        self.used_vision = False
        self.timed_out = False
        # Set when the reply or reasoning started repeating itself
        # (repeated_tail); engines end the stream when they see it.
        self.looping = False
        self._next_loop_check = LOOP_CHECK_EVERY
        # Authoritative counts/rates, where the backend supplies them (per
        # round in `rounds`). These win at finalize.
        self.reported_tokens_per_second: float | None = None
        self.rounds: list[ModelRound] = []
        # What the backend says about the request, for the reply's details.
        self.served_model: str | None = None
        self.temperature: float | None = None
        self.stop_reason: str | None = None
        # Time spent waiting for a human, kept out of tool durations.
        self.paused: Callable[[], float] = lambda: 0.0
        # LM Studio's act(): how each tool run turned out, by the result text
        # the SDK will hand back, which is all the two have in common.
        self.tool_outcomes: list[tuple[str, dict]] = []
        self._state = "writing"
        self._flushed_reasoning = 0
        self._last_update = time.monotonic()
        self._started = time.monotonic()

    @property
    def elapsed(self) -> float:
        return time.monotonic() - self._started

    # ── Rounds ────────────────────────────────────────────────────────────

    def begin_round(self) -> None:
        self.rounds.append(ModelRound())

    def end_round(self) -> None:
        if self.rounds:
            self.rounds[-1].ended = time.monotonic()

    @property
    def _round(self) -> ModelRound:
        if not self.rounds:
            self.begin_round()
        return self.rounds[-1]

    def _output(self, tokens: int = 0) -> ModelRound:
        """Note that the model produced something just now."""
        current = self._round
        now = time.monotonic()
        if current.first_output is None:
            current.first_output = now
        current.last_output = now
        current.streamed_tokens += max(tokens, 0)
        self.token_count += max(tokens, 0)
        return current

    def report_usage(
        self,
        *,
        input_tokens: int | None = None,
        cached_tokens: int | None = None,
        output_tokens: int | None = None,
        thinking_tokens: int | None = None,
    ) -> None:
        """Record the backend's counts for the current round.

        The last report wins: some servers send running totals on several
        chunks, and adding them up would count the round many times.
        """
        for name, value in (
            ("input_tokens", input_tokens), ("cached_tokens", cached_tokens),
            ("output_tokens", output_tokens), ("thinking_tokens", thinking_tokens),
        ):
            if not isinstance(value, int) or isinstance(value, bool) or value < 0:
                continue
            # A round with no input or output tokens means "not counted".
            if value or name in ("cached_tokens", "thinking_tokens"):
                setattr(self._round, name, value)

    @property
    def output_total(self) -> int:
        return sum(r.output for r in self.rounds)

    # ── Ingest ────────────────────────────────────────────────────────────

    def count_reply(self, text: str, tokens: int = 1) -> None:
        """Count reply text as it streams, for an engine that holds it back
        before showing it (then `add_reply(..., counted=True)`)."""
        self._output(tokens).reply_chars += len(text)

    def add_reply(self, text: str, tokens: int = 1, *, counted: bool = False) -> None:
        if not text:
            return
        self.reply += text
        if not counted:
            self.count_reply(text, tokens)
        if self.reply.strip():
            self._state = "writing"
        self._check_loop()

    def add_reasoning(self, text: str, tokens: int = 1) -> None:
        if not text:
            return
        self.reasoning += text
        self._output(tokens).reasoning_chars += len(text)
        self._state = "animation"
        self._check_loop()

    def _check_loop(self) -> None:
        """Flag (and trim) a reply or reasoning that has started repeating itself."""
        if self.looping or len(self.reply) + len(self.reasoning) < self._next_loop_check:
            return
        self._next_loop_check = len(self.reply) + len(self.reasoning) + LOOP_CHECK_EVERY
        for part in ("reply", "reasoning"):
            text = getattr(self, part)
            period = repeated_tail(text)
            if period:
                setattr(self, part, text[: len(text) - (LOOP_COPIES - 1) * period])
                self.looping = True
                log.warning(
                    f"{self.model_id} started repeating a {period}-character stretch in its "
                    f"{part}; ending the stream."
                )
                return

    def begin_reasoning(self, tokens: int = 0) -> None:
        """The model opened its reasoning channel, with no text yet."""
        self._output(tokens)
        self._state = "animation"

    def end_reasoning(self) -> None:
        """The model closed its reasoning channel; back to reply text."""
        self._state = "writing"

    def add_arguments(self, text: str) -> None:
        """A piece of a tool call's arguments: output, though not shown."""
        if isinstance(text, str) and text:
            self._output().argument_chars += len(text)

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

    def record_result(
        self,
        call_id: str,
        content: str,
        *,
        name: str | None = None,
        seconds: float | None = None,
        failed: bool | None = None,
    ) -> None:
        event = {"type": "result", "id": call_id or "unknown", "content": content}
        for key, value in (("name", name), ("seconds", seconds), ("failed", failed)):
            if value is not None:
                event[key] = value
        self.tool_events.append(event)

    def tool_clock(self) -> float:
        """A clock for timing tools that stops while a human is being asked."""
        return time.monotonic() - self.paused()

    def details(self) -> ReplyDetails:
        """What this generation can say about itself. The engine and the
        request fill in the rest (see reply_details.ReplyDetails)."""
        rounds = self.rounds
        output = self.output_total or None
        thinking, estimated = self._thinking_tokens()
        last = rounds[-1] if rounds else ModelRound()
        firsts = [r.first_output for r in rounds if r.first_output is not None]
        spans = [
            (r.ended or r.last_output) - r.first_output
            for r in rounds if r.first_output is not None
        ]
        # Reasoning that was counted but never streamed happened before the
        # first token we saw, so the streaming time doesn't cover it.
        hidden = any(r.thinking_tokens and not r.reasoning_chars for r in rounds) and not self.reasoning
        return ReplyDetails(
            served_model=self.served_model,
            input_tokens=last.input_tokens,
            cached_tokens=last.cached_tokens,
            thinking_tokens=thinking,
            thinking_estimated=estimated,
            output_tokens=output,
            output_estimated=output is not None and any(r.output_tokens is None for r in rounds),
            first_token_seconds=min(firsts) - self._started if firsts else None,
            generation_seconds=sum(spans) if spans and not hidden else None,
            reported_tps=self.reported_tokens_per_second if len(rounds) <= 1 else None,
            tools=tools_from_events(self.tool_events),
            rounds=len(rounds) or None,
            temperature=self.temperature,
            stop_reason=self.stop_reason or self.finish_reason,
            used_vision=self.used_vision,
            reasoned=bool(self.reasoning.strip()) or thinking is not None,
        )

    def _thinking_tokens(self) -> tuple[int | None, bool]:
        """(tokens spent reasoning, whether any of it is our estimate)."""
        thought = [r for r in self.rounds if r.reasoning_chars or r.thinking_tokens]
        if thought:
            total, estimated = 0.0, False
            for r in thought:
                if r.thinking_tokens:
                    total += r.thinking_tokens
                else:
                    total += r.output * r.reasoning_share
                    estimated = True
            return round(total) or None, estimated
        if not self.reasoning.strip():
            return None, False
        # Reasoning written inline in the reply, lifted out afterwards.
        share = len(self.reasoning) / (len(self.reasoning) + len(self.reply))
        return round(self.output_total * share) or None, True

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
            elif now - self._last_update < self._writing_interval:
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

    # What a reply's details call this backend.
    display_name: str = ""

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

        Returns False for routers (OmniRoute) and generic APIs (OpenAI, Anthropic)
        where requests route dynamically on demand rather than keeping models loaded in VRAM.
        """
        return False

    def is_router(self) -> bool:
        """Whether this engine functions as an AI gateway or router across multiple providers."""
        return hasattr(self, "gateway_name") or type(self).__name__ == "OmniRouteEngine"

    @abc.abstractmethod
    async def is_reachable(self, client: Any) -> bool: ...

    # ── Models ────────────────────────────────────────────────────────────
    #
    # How to ask this particular server about its chat models. Call them
    # through model_targets (targets["chat"]) rather than directly — it is the
    # target that tracks, resolves and persists which one is active.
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

    # Whether a model the backend said nothing about gets image pixels. Only
    # an engine that recovers from a refusal (openai_engine falls back to OCR
    # text) can afford to say yes; for the rest an unknown model stays on OCR.
    vision_when_unknown: bool = False

    async def discover_model_vision(self, client: Any) -> dict[str, bool]:
        """What the backend reports about which of its models see images.

        Only what it actually reports: a model missing from the result is
        "the backend didn't say", which model_state treats per
        `vision_when_unknown`. Nothing is inferred from a model's name — a
        renamed or fine-tuned model would defeat it, and quietly.
        """
        return {}

    async def refresh_model_capabilities(self, client: Any) -> None:
        """Refresh the shared vision report (bananabot.model_state)."""
        from bananabot.model_state import set_model_vision

        try:
            report = await self.discover_model_vision(client)
        except Exception as exc:
            log.warning(f"Could not discover model vision capabilities: {exc}")
            report = {}

        # A chat-engine switch during the discovery makes this report the old
        # engine's; it must not replace what the new engine's refresh sets.
        if get_active_engine() is not self:
            log.debug("Model capability report dropped: the chat engine changed meanwhile.")
            return

        set_model_vision(report)

        sees = sorted(m for m, v in report.items() if v)
        blind = sorted(m for m, v in report.items() if not v)
        if sees:
            log.info(f"Vision-capable models: {sees}")
        if blind:
            log.info(f"Text-only models: {blind}")
        if not report:
            log.info(
                "The backend reports no vision capabilities. Images go to "
                + ("models as pixels, falling back to OCR text if refused."
                   if self.vision_when_unknown else "models as OCR text.")
            )

    # ── Tool images ───────────────────────────────────────────────────────

    def shows_tool_images(self) -> bool:
        """Whether pixels a tool held (recall_attachment) reach the model in
        the next round. False by default: an engine has to splice them in
        itself, and one that doesn't would have the tool promise a picture
        that never arrives."""
        return False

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
        The reasoning fallback, the final live update, timing and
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
        show_artifacts: bool = True,
        show_tools: bool = False,
        show_thinking: bool = False,
        on_file_attachments: Callable[[list[tuple[str, bytes]]], Awaitable[None]] | None = None,
        update_interval: float | None = None,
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
            update_interval=update_interval,
        )
        acc.paused = lambda: _paused_seconds(channel_id)

        try:
            await self._generate(request, acc)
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
        elif acc.looping:
            acc.reply += "\n\n⚠️ *(Response cut short: the model started repeating itself)*"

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

        # Per round: a reported count where there is one, the estimate where not.
        tokens = acc.output_total or acc.token_count
        tps = acc.reported_tokens_per_second
        if tps is None:
            tps = tokens / acc.elapsed if acc.elapsed > 0 else 0.0

        details = acc.details()
        details.requested_model = acc.model_id
        details.backend = self.display_name or None
        details.thinking_enabled = request.enable_thinking

        return GenerationResult(
            reply=acc.reply,
            model=acc.model_id,
            used_vision=acc.used_vision,
            token_count=tokens,
            tokens_per_second=tps,
            reasoning=acc.reasoning,
            tool_events=acc.tool_events,
            finish_reason=acc.finish_reason,
            details=details,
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
        from bananabot.generation import active_op_for

        op = active_op_for(channel_id)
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
        ) or "💬"
        log.info(
            f"{tag} [{request.username}] → {result.model} "
            f"({result.token_count} tokens, {result.tokens_per_second:.1f} tps)"
        )


def _paused_seconds(channel_id: int | None) -> float:
    from bananabot.generation import active_op_for

    op = active_op_for(channel_id)
    return op.paused_seconds if op else 0.0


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
    "llamacpp": ("bananabot.engines.openai_engine", "OpenAIEngine"),
    "ollama": ("bananabot.engines.openai_engine", "OpenAIEngine"),
    "openrouter": ("bananabot.engines.openai_engine", "OpenAIEngine"),
    "groq": ("bananabot.engines.openai_engine", "OpenAIEngine"),
    "vllm": ("bananabot.engines.openai_engine", "OpenAIEngine"),
    "aztek": ("bananabot.engines.openai_engine", "OpenAIEngine"),
}

_DEFAULT_ENGINE = "openai"


def get_engine(name: str | None = None) -> InferenceEngine:
    """Build a fresh engine instance for `name` (default: the configured one)."""
    key = (name or config.chat.engine or "").lower()
    if key not in _ENGINES:
        log.warning(
            f"Unknown inference engine '{key}'; falling back to '{_DEFAULT_ENGINE}' (OpenAI-compatible)."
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
        "OmniRouteEngine": ("bananabot.engines.omniroute_engine", "OmniRouteEngine"),
        "UnslothEngine": ("bananabot.engines.unsloth_engine", "UnslothEngine"),
    }
    if name in _lazy_engines:
        mod_name, attr_name = _lazy_engines[name]
        mod = importlib.import_module(mod_name)
        return getattr(mod, attr_name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


