"""
An inference backend, and what goes into and comes out of one generation.

`client` may be None wherever models are listed or managed: the admin's
autocomplete and panel call without one, so implementations must cope
(typically with a short-lived client of their own).
"""
from __future__ import annotations

import abc
import json
from dataclasses import asdict, dataclass, field, fields
from typing import Any, Awaitable, Callable, NamedTuple, Optional


# on_update(accumulated_text, model_id, state) — state is "animation" or
# "writing".
OnUpdate = Callable[[str, str, str], Awaitable[None]]


# Below this a rate is mostly timing noise: a reply that arrived in one burst
# would read as thousands of tokens a second.
MIN_RATE_SECONDS = 0.5


@dataclass
class ReplyDetails:
    """What is known about how one reply was generated: metadata only, never
    message text, tool arguments or reasoning, so it is kept even when the
    message record is off. A field is None when nobody told us: 0 never stands
    for "unknown"."""

    requested_model: str | None = None
    served_model: str | None = None  # as the backend named the one that answered
    backend: str | None = None
    persona: str | None = None
    persona_is_default: bool | None = None
    note: str | None = None  # the footer's extra_info
    # What the prompt held in the *last* round. Each round re-sends the
    # conversation, so a sum over rounds would count it several times.
    input_tokens: int | None = None
    cached_tokens: int | None = None  # of input_tokens
    thinking_tokens: int | None = None  # of output_tokens
    thinking_estimated: bool = False
    output_tokens: int | None = None  # summed over rounds
    output_estimated: bool = False  # true if any round went unreported
    queue_seconds: float | None = None
    first_token_seconds: float | None = None  # from the engine starting
    generation_seconds: float | None = None  # streaming only, tools excluded
    total_seconds: float | None = None  # request received to reply complete
    reported_tps: float | None = None  # the backend's rate, when it covers it all
    # One entry per call, in order: {"name", "seconds", "failed"}.
    tools: list[dict] = field(default_factory=list)
    rounds: int | None = None
    context_limit: int | None = None
    dropped_messages: int | None = None
    temperature: float | None = None  # only when it was sent
    thinking_enabled: bool | None = None  # as requested; None left to the model
    stop_reason: str | None = None
    used_vision: bool | None = None
    reasoned: bool | None = None

    @property
    def tokens_per_second(self) -> float | None:
        if self.reported_tps is not None:
            return self.reported_tps
        if self.output_tokens is None or (self.generation_seconds or 0) < MIN_RATE_SECONDS:
            return None
        return self.output_tokens / self.generation_seconds

    def to_json(self) -> str:
        return json.dumps(asdict(self), ensure_ascii=False)

    @classmethod
    def from_json(cls, text: str) -> "ReplyDetails":
        data = json.loads(text)
        known = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in data.items() if k in known})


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


class InferenceEngine(abc.ABC):
    """Everything the rest of the bot needs from an inference backend."""

    # What a reply's details call this backend.
    display_name: str = ""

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

    @abc.abstractmethod
    def is_router(self) -> bool:
        """Whether this engine functions as an AI gateway or router across multiple providers."""

    @abc.abstractmethod
    async def is_reachable(self, client: Any) -> bool: ...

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

    @abc.abstractmethod
    async def refresh_model_capabilities(self, client: Any) -> None:
        """Refresh the shared vision report (bananabot.models.model_state)."""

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

    @abc.abstractmethod
    def connection_error_hint(self) -> str:
        """User-facing hint shown when a request fails to connect."""

    @abc.abstractmethod
    def describe(self) -> str:
        """One-line description of the endpoint in use, for logs/UI."""

    @abc.abstractmethod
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
