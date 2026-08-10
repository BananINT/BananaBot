"""
config.py — Loads and validates all environment variables.
Exposes a single `config` singleton used across the bot.

No default values for secrets or prompts — everything must be set in .env.
See .env.example for all required keys.
"""
from __future__ import annotations

import os
import sys
from dataclasses import dataclass

from dotenv import load_dotenv

from bananabot.log import get_logger

load_dotenv()
log = get_logger(__name__)


# ── Loaders ───────────────────────────────────────────────────────────────────

def _require(key: str) -> str:
    """Return env var or exit with a clear message."""
    value = os.getenv(key, "").strip()
    if not value:
        log.error(f"Missing required environment variable: {key}")
        log.error("Copy .env.example to .env and fill in the values.")
        sys.exit(1)
    return value


def _get(key: str, default: str = "") -> str:
    return os.getenv(key, default).strip()


def _get_int(key: str, default: int) -> int:
    raw = os.getenv(key, "").strip()
    if not raw:
        return default
    try:
        return int(raw)
    except ValueError:
        log.warning(f"{key} must be an integer, got '{raw}'. Using default: {default}")
        return default


def _get_set(key: str) -> set[str]:
    """Comma-separated list env var → set of trimmed, non-empty values."""
    return {item.strip() for item in _get(key).split(",") if item.strip()}


def _get_bool(key: str, default: bool = True) -> bool:
    raw = os.getenv(key, "").strip().lower()
    if raw in ("false", "0", "no"):
        return False
    if raw in ("true", "1", "yes"):
        return True
    return default


def _require_int(key: str) -> int:
    raw = _require(key)
    try:
        return int(raw)
    except ValueError:
        log.error(f"{key} must be an integer Discord user ID, got '{raw}'.")
        sys.exit(1)


# ── Config dataclass ──────────────────────────────────────────────────────────

@dataclass
class Config:
    # ── Discord ──────────────────────────────────────────────────────────
    discord_token: str
    admin_user_id: int  # only this user can load/unload models

    # ── Inference Engine ─────────────────────────────────────────────────
    # LM Studio and Unsloth Studio both run on this same machine — only the
    # engine (which client talks to it) and the port differ between them.
    inference_engine: str  # "lms" | "unsloth" | "openai"
    inference_host: str  # host:port, e.g. "localhost:1234"
    inference_scheme: str  # "http" | "https", used for the openai-compatible base URL
    inference_api_key: str  # sent as bearer token when inference_engine == "openai"
    # Reuse HTTP connections between requests. Off by default: see the
    # comment in openai_engine.py:OpenAIEngine.create_client for why a pooled
    # connection is a liability against a streaming inference backend.
    inference_http_keepalive: bool

    # ── Anthropic (INFERENCE_ENGINE=anthropic) ────────────────────────────
    # Separate from INFERENCE_* because Anthropic is a hosted API rather than
    # the local server the rest of the config describes. Base URL is optional:
    # unset means api.anthropic.com, set points at any Anthropic-shaped
    # endpoint (Unsloth Studio serves one at /v1/messages).
    anthropic_api_key: str
    anthropic_base_url: str
    anthropic_model: str

    # ── RAG / Knowledge base ──────────────────────────────────────────────
    # Embeddings always go over an OpenAI-compatible /v1/embeddings endpoint,
    # whatever the chat engine is — but not necessarily the *same* endpoint.
    # Unsloth Studio and Anthropic serve no embedding models at all, so the
    # knowledge base needs its own host (LM Studio, Ollama, llama.cpp, OpenAI)
    # when chat is pointed at one of those. Unset falls back to the inference
    # host, which is right whenever one server does both.
    embedding_model: str
    embedding_host: str
    embedding_scheme: str
    embedding_api_key: str
    rag_db_path: str

    # ── Model ────────────────────────────────────────────────────────────
    # No model is loaded automatically — an admin picks one at runtime via
    # /admin load. This is just the default context length used for that load.
    context_length: int
    # Models known to accept images, for backends that can't report it.
    # LM Studio and Anthropic detect this themselves; a generic
    # OpenAI-compatible server has no capability endpoint, so without this
    # the bot can't tell a vision model from a text one and an image request
    # is sent to whatever is loaded (see engines.discover_vision_models).
    vision_models: set[str]

    # ── Prompts ───────────────────────────────────────────────────────────
    system_prompt: str
    tldr_prompt: str
    translate_prompt: str
    banana_reaction_prompt: str
    summary_reaction_prompt: str

    # ── Behaviour ─────────────────────────────────────────────────────────
    load_chat_context: bool
    enable_tools: bool
    enable_mcp: bool
    show_thinking: bool
    # How long a generation may go without producing a single token before
    # it's abandoned. There is deliberately no cap on total generation time —
    # a stream that keeps producing output is making progress, however long
    # it takes; one that has gone quiet is what actually wedges a channel
    # (the per-channel lock is held for the whole generation).
    stream_idle_timeout_seconds: int
    # Per tool call. Nothing else bounds tool execution — the idle timeout
    # above only covers reading from the model — so without this a tool that
    # never returns holds its channel's lock indefinitely.
    tool_timeout_seconds: int
    max_parallel_requests: int

    # ── Rate limiting ─────────────────────────────────────────────────────
    rate_limit_requests: int
    rate_limit_window_seconds: int

    # ── Logging ───────────────────────────────────────────────────────────
    log_level: str  # INFO | DEBUG | WARNING | ERROR

    # ── Squeeze preview (long code-block anti-spam, /ask + @mention + DM only) ──
    # The moment a streaming code block passes this size it collapses, for
    # good, to a one-line summary (live_view.py) instead of dumping raw
    # growing code into the channel, and the block itself streams into a
    # snippet file attached when the reply finishes. Paragraphs are never
    # squeezed — only code blocks.
    squeeze_code_chars: int

    # ── Constants ─────────────────────────────────────────────────────────
    max_discord_embed_length: int = 1000
    reasoning_regex: str = r"(?i)<thought>([\s\S]*?)(?:</thought>|$)|(?:\[THOUGHT\]|\[REASONING\])([\s\S]*?)(?:\[/THOUGHT\]|\[/REASONING\]|$)"

    @property
    def inference_base_url(self) -> str:
        """OpenAI-compatible base URL for the chat engine."""
        return f"{self.inference_scheme}://{self.inference_host}/v1"

    @property
    def embedding_base_url(self) -> str:
        """OpenAI-compatible base URL for /v1/embeddings.

        Falls back to the inference endpoint, so a single server that does
        both chat and embeddings needs no extra configuration.
        """
        if not self.embedding_host:
            return self.inference_base_url
        return f"{self.embedding_scheme or self.inference_scheme}://{self.embedding_host}/v1"

    @property
    def embedding_key(self) -> str:
        return self.embedding_api_key or self.inference_api_key

    @property
    def embeddings_are_separate(self) -> bool:
        """True when embeddings don't come from the chat endpoint."""
        return bool(self.embedding_host) and self.embedding_base_url != self.inference_base_url


# ── Factory ───────────────────────────────────────────────────────────────────

def load_config() -> Config:
    return Config(
        # Required
        discord_token=_require("DISCORD_TOKEN"),
        admin_user_id=_require_int("ADMIN_USER_ID"),
        system_prompt=_require("SYSTEM_PROMPT"),
        tldr_prompt=_require("TLDR_PROMPT"),
        translate_prompt=_require("TRANSLATE_PROMPT"),
        banana_reaction_prompt=_require("BANANA_REACTION_PROMPT"),
        summary_reaction_prompt=_require("SUMMARY_REACTION_PROMPT"),

        # Optional with safe defaults
        inference_engine=_get("INFERENCE_ENGINE", "openai").lower(),
        inference_host=_get("INFERENCE_HOST", "localhost:1234"),
        inference_scheme=_get("INFERENCE_SCHEME", "http").lower(),
        inference_api_key=_get("INFERENCE_API_KEY", "lm-studio"),
        inference_http_keepalive=_get_bool("INFERENCE_HTTP_KEEPALIVE", False),
        anthropic_api_key=_get("ANTHROPIC_API_KEY"),
        anthropic_base_url=_get("ANTHROPIC_BASE_URL"),
        anthropic_model=_get("ANTHROPIC_MODEL", "claude-opus-5"),
        embedding_model=_get("EMBEDDING_MODEL", "nomic-embed-text-v1.5"),
        embedding_host=_get("EMBEDDING_HOST"),
        embedding_scheme=_get("EMBEDDING_SCHEME").lower(),
        embedding_api_key=_get("EMBEDDING_API_KEY"),
        rag_db_path=_get("RAG_DB_PATH", "data/rag/knowledge.db"),
        context_length=_get_int("CONTEXT_LENGTH", 8192),
        vision_models=_get_set("VISION_MODELS"),
        load_chat_context=_get_bool("LOAD_CHAT_CONTEXT", True),
        enable_tools=_get_bool("ENABLE_TOOLS", True),
        enable_mcp=_get_bool("ENABLE_MCP", True),
        show_thinking=_get_bool("SHOW_THINKING", True),
        stream_idle_timeout_seconds=_get_int("STREAM_IDLE_TIMEOUT_SECONDS", 60),
        tool_timeout_seconds=_get_int("TOOL_TIMEOUT_SECONDS", 30),
        max_parallel_requests=_get_int("MAX_PARALLEL_REQUESTS", 1),
        rate_limit_requests=_get_int("RATE_LIMIT_REQUESTS", 5),
        rate_limit_window_seconds=_get_int("RATE_LIMIT_WINDOW_SECONDS", 60),
        squeeze_code_chars=_get_int("SQUEEZE_CODE_CHARS", 400),
        log_level=_get("LOG_LEVEL", "INFO").upper(),
    )


# Singleton — imported everywhere
config = load_config()
