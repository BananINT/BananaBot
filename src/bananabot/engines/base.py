from __future__ import annotations

import abc
import re
from typing import Any, Awaitable, Callable

from bananabot.engines.stream import StreamAccumulator
from bananabot.interfaces.engine import (
    ChatClient,
    GenerationRequest,
    GenerationResult,
    InferenceEngine,
    OnUpdate,
    PromptMessage,
)
from bananabot.log import get_logger
from bananabot.settings.config import config
from bananabot.tool_runtime.tool_calls import resolve_call
from bananabot.tool_runtime.tool_guard import ToolGuard
from bananabot.tool_runtime.tool_offer import ToolOffer
from bananabot.tool_runtime.tool_runner import is_tool_failure, run_tool

log = get_logger(__name__)


class BaseEngine(InferenceEngine):
    """The template shared by every backend: a subclass implements `_generate`,
    which pumps its own SDK into the accumulator."""

    async def refresh_model_capabilities(self, client: ChatClient) -> None:
        from bananabot.engines import get_active_engine
        from bananabot.models.model_state import set_model_vision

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
        client: ChatClient,
        system_prompt: str,
        messages: list[PromptMessage],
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
        from bananabot.pipeline.generation import resolve_model, warn_if_blind

        # Which model answers is not this layer's decision, nor any caller's:
        # it is whichever one the backend has loaded. Resolved per request
        # rather than held, so an /admin load between two requests takes
        # effect on the second without anything having to invalidate a cache.
        model_id = await resolve_model(client)
        if not model_id:
            raise RuntimeError("No model is loaded — ask an admin to run /admin load.")

        if any(m.images for m in messages):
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

    # ── Tool calls ────────────────────────────────────────────────────────

    async def _run_call(
        self,
        acc: StreamAccumulator,
        guard: ToolGuard,
        offer: ToolOffer,
        call: dict[str, Any],
        *,
        expose: Callable[..., None],
        withdraw: Callable[[str], None],
    ) -> str:
        """Run one tool call for an engine that drives its own tool loop, and
        return the text to send back to the model.

        `expose` and `withdraw` edit the tool list of the engine's own request
        shape: add these tools, or drop the one of this name.
        """
        tool_fn, args = resolve_call(offer.tools, call["name"], call["args"])
        # The tool's own name from here on, so the results teach it.
        tool_name = getattr(tool_fn, "__name__", call["name"])
        if (output := guard.refuse(tool_name)) is not None:
            acc.record_result(call["id"], output, name=tool_name, failed=True)
            return output

        expose(tool_fn)
        started = acc.tool_clock()
        output = await run_tool(tool_fn, tool_name, args, offered=offer.tools)
        seconds = acc.tool_clock() - started
        failed = tool_fn is None or is_tool_failure(tool_name, output)
        expose(*offer.take_loaded())

        from bananabot.tools.file_collector import drain_all_pending_files

        tool_files = drain_all_pending_files()
        if tool_files:
            await acc.record_tool_files(tool_files)

        output = guard.observe(tool_name, args, output, tool_fn)
        if guard.notice(tool_name) is not None:
            withdraw(tool_name)

        acc.record_result(call["id"], output, name=tool_name, seconds=seconds, failed=failed)
        return output

    # ── Cancellation plumbing ─────────────────────────────────────────────

    def _set_cancel_handle(self, channel_id: int | None, handle: Any) -> None:
        """Publish a handle /ftg can cancel directly.

        Engines that can stop a request at the protocol level register one
        here; the rest leave it unset and /ftg falls back to cancelling the
        asyncio task (which generation.py handles as a CancelledError).
        """
        if channel_id is None:
            return
        from bananabot.pipeline.generation import active_op_for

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
        from bananabot.rendering.reply_footer import capability_badges

        tag = capability_badges(
            result.used_vision, result.reasoning, result.tool_events
        ) or "💬"
        log.info(
            f"{tag} [{request.username}] → {result.model} "
            f"({result.token_count} tokens, {result.tokens_per_second:.1f} tps)"
        )


def _paused_seconds(channel_id: int | None) -> float:
    from bananabot.pipeline.generation import active_op_for

    op = active_op_for(channel_id)
    return op.paused_seconds if op else 0.0
