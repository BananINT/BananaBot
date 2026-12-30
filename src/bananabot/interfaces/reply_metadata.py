from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field, fields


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
