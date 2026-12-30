"""
What every engine does with a stream: accumulate the reply and
reasoning, throttle live updates, keep the trace ordered, stop loops and
re-send rounds that failed before producing anything.
"""
from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass
from typing import Any, Awaitable, Callable, Optional

from bananabot.interfaces.engine import OnUpdate
from bananabot.interfaces.reply_metadata import ReplyDetails
from bananabot.log import get_logger
from bananabot.pipeline.reply_details import tools_from_events
from bananabot.rendering.thinking_indicator import frame_index
from bananabot.settings.config import config

log = get_logger(__name__)


# How far apart live Discord edits may be while the reply itself is streaming.
# That text is what the user is reading and what the edits are *for*; the
# indicator rides along on them rather than adding any of its own, so the
# animation can never push the answer itself behind a rate limit.
#
# There is no matching constant for the animation state, and deliberately not:
# it is not throttled by an interval at all. It draws on the frame grid
# (`thinking_indicator.frame_index`) — one edit per frame, phase-locked to the same grid
# generation.py's ticker uses, so the two drivers cannot land twice in one
# frame between them or drift a frame apart.
WRITING_UPDATE_INTERVAL = 1.5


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


async def abort_stream(stream: Any) -> None:
    """Close an in-flight SDK stream, which is what tells the server to stop.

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
    "call" and "result" entries that trace_format.format_thinking_trace() renders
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
        clock: draw once per frame of the shared grid (`thinking_indicator.frame_index`),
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
