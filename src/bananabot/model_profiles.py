"""
model_profiles.py — settings that belong to one chat model.

A small local model and a large hosted one want different things from the same
bot: how much it may read at once, how freely it writes, how many tools it can
choose between. Kept in config.json under the model's name, set on the Models
page, and applied to whichever model is answering. Whatever a profile leaves
out keeps the general setting.
"""
from __future__ import annotations

from typing import Any, NamedTuple, Optional

from bananabot.config import config
from bananabot.persisted_state import config_signature, load_dict, modify_checked

_KEY = "model_profiles"

CONTEXT_RANGE = (512, 1_000_000)
TEMPERATURE_RANGE = (0.0, 2.0)
# "all": every tool is offered on every request. "core": the everyday ones,
# and the model asks for the others by group (tool_offer.py).
TOOL_CHOICES = ("all", "core")


class Profile(NamedTuple):
    context_length: Optional[int] = None
    temperature: Optional[float] = None
    tools: str = "all"


_cache: tuple[Any, dict[str, Any]] = (None, {})


def _stored() -> dict[str, Any]:
    global _cache
    signature = config_signature()
    if _cache[0] != signature:
        _cache = (signature, load_dict(_KEY))
    return _cache[1]


def active_model() -> str:
    from bananabot.model_targets import targets

    return targets["chat"].active or ""


def get(model: str | None = None) -> Profile:
    """The profile of `model`, by default the one that is answering."""
    stored = _stored()
    raw = stored.get(active_model() if model is None else model) if stored else None
    if not isinstance(raw, dict):
        return Profile()
    try:
        return _checked(raw.get("context_length"), raw.get("temperature"), raw.get("tools"))
    except ValueError:  # edited by hand
        return Profile()


def context_length(model: str | None = None) -> int | None:
    """The context window to work with: the model's own, else the general setting."""
    return get(model).context_length or config.context_length


def _number(value: Any, kind: type, limits: tuple[float, float], label: str) -> Any:
    if value is None or str(value).strip() == "":
        return None
    try:
        number = kind(str(value).strip())
    except ValueError:
        raise ValueError(f"{label} must be a number.") from None
    if not limits[0] <= number <= limits[1]:
        raise ValueError(f"{label} must be between {limits[0]:,} and {limits[1]:,}.")
    return number


def _checked(context: Any, temperature: Any, tools: Any) -> Profile:
    tools = tools or "all"
    if tools not in TOOL_CHOICES:
        raise ValueError("Unknown choice of tools.")
    return Profile(
        _number(context, int, CONTEXT_RANGE, "Context length"),
        _number(temperature, float, TEMPERATURE_RANGE, "Temperature"),
        tools,
    )


def save(model: str, *, context_length: Any = None, temperature: Any = None, tools: Any = None) -> Profile:
    """Store `model`'s settings; blank ones go back to the general setting.
    Raises ValueError for a value out of range, or one that couldn't be saved."""
    if not model:
        raise ValueError("Choose a chat model first.")
    profile = _checked(context_length, temperature, tools)
    values = {k: v for k, v in profile._asdict().items() if v is not None and (k, v) != ("tools", "all")}

    def change(current: object) -> dict:
        profiles = dict(current) if isinstance(current, dict) else {}
        profiles.pop(model, None)
        return {**profiles, model: values} if values else profiles

    modify_checked(_KEY, change)
    return profile
