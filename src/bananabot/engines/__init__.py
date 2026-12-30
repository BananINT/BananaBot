"""
The engine registry: `get_engine` builds the configured backend, and `engine`
is the active one, whatever the admin has switched to. Backends are imported
lazily, so a deployment never needs the SDK of one it doesn't use.
"""
from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

from bananabot.interfaces.engine import InferenceEngine
from bananabot.log import get_logger
from bananabot.settings.config import config

log = get_logger(__name__)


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


def engine_names() -> tuple[str, ...]:
    """Every engine a provider may name."""
    return tuple(_ENGINES)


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
