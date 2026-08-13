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


# ── Per-engine defaults ───────────────────────────────────────────────────────
#
# One backend, one set of INFERENCE_* settings, whatever engine talks to it.
# All that differs between engines is what to assume when a value is left
# unset: a local server lives on localhost, over http, behind a placeholder
# key nothing checks — a hosted API has a real address, TLS, and a real key.
_LOCAL_DEFAULTS = ("localhost:1234", "http", "lm-studio")
_ENGINE_DEFAULTS: dict[str, tuple[str, str, str]] = {
    # engine → (host, scheme, api key)
    "anthropic": ("api.anthropic.com", "https", ""),
}


# ── Config dataclass ──────────────────────────────────────────────────────────

@dataclass
class Config:
    # ── Discord ──────────────────────────────────────────────────────────
    discord_token: str
    admin_user_id: int  # only this user can load/unload models

    # ── Inference Engine ─────────────────────────────────────────────────
    # One backend, described the same way whoever serves it: the engine says
    # which client library speaks to it, the rest says where it is. LM Studio
    # and Unsloth Studio differ only by engine and port; Anthropic is the
    # same three settings pointed at a hosted address (see _ENGINE_DEFAULTS
    # for what each engine assumes when they're left unset).
    inference_engine: str  # "lms" | "unsloth" | "openai" | "anthropic"
    inference_host: str  # host[:port], e.g. "localhost:1234", "api.anthropic.com"
    inference_scheme: str  # "http" | "https"
    inference_api_key: str  # bearer token / API key for the backend
    # Reuse HTTP connections between requests. Off by default: see the
    # comment in openai_engine.py:OpenAIEngine.create_client for why a pooled
    # connection is a liability against a streaming inference backend.
    inference_http_keepalive: bool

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
    # Applied at both ends of the same window: the context a model is loaded
    # with (`/admin load`), and the budget the conversation is trimmed to
    # before it goes out. They have to agree — see the note above
    # context.fit_messages_to_context for what claiming more than the backend
    # serves actually looks like.
    context_length: int
    # Models known to accept images, for backends that can't report it.
    # LM Studio and Anthropic detect this themselves; a generic
    # OpenAI-compatible server has no capability endpoint, so without this
    # the bot can't tell a vision model from a text one and an image request
    # is sent to whatever is loaded (see engines.discover_vision_models).
    vision_models: set[str]
    # Text-to-image checkpoints, for the generate_image tool to load when the
    # backend's image slot is empty. Only needed when name detection can't
    # find them (unsloth_engine._IMAGE_FAMILIES): the catalog is one flat
    # list, and nothing in an entry says whether it's an LLM or a diffusion
    # checkpoint. Set, this wins outright — first entry is the one loaded.
    image_models: set[str]

    # ── Prompts ───────────────────────────────────────────────────────────
    system_prompt: str
    tldr_prompt: str
    translate_prompt: str
    banana_reaction_prompt: str
    summary_reaction_prompt: str

    # ── Behaviour ─────────────────────────────────────────────────────────
    # Chat context, tool calling, MCP and the thinking trace are all per-request
    # decisions now — /ask exposes them as parameters and the defaults live at
    # the call sites, so there's nothing here to configure globally.
    #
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
    # Largest attachment that will be downloaded at all. Discord allows up to
    # 100 MB from boosted servers, and the cost of one is paid several times
    # over — the raw bytes, the base64 copy (+33%), and for images the
    # re-encoded copy prepare_image() makes — before the context fitter throws
    # nearly all of it away again.
    max_attachment_bytes: int

    # ── Rate limiting ─────────────────────────────────────────────────────
    rate_limit_requests: int
    rate_limit_window_seconds: int

    # LOG_LEVEL is deliberately absent: logging has to be configured before
    # anything can read this config (which logs while loading), so log.py
    # reads that one variable straight from the environment.

    # ── Squeeze preview (long code-block anti-spam, /ask + @mention + DM only) ──
    # The moment a streaming code block passes this size it collapses, for
    # good, to a one-line summary (live_view.py) instead of dumping raw
    # growing code into the channel, and the block itself streams into a
    # snippet file attached when the reply finishes. Paragraphs are never
    # squeezed — only code blocks.
    squeeze_code_chars: int

    # ── Constants ─────────────────────────────────────────────────────────
    max_discord_embed_length: int = 1000
    # Inline reasoning delimiters, one alternative per convention, each
    # capturing the thought itself. An unclosed block runs to the end of the
    # reply ($) — a generation cut off mid-thought still gets it lifted out
    # rather than shown. Add alternatives freely: engines._finalize takes the
    # first group that matched, so the count isn't fixed.
    #
    # The `<|channel>thought` form is Gemma 4's, and it is the one that most
    # needs catching: it only reaches the reply text at all when the server's
    # chat template is stale (llama.cpp says so — "detected an outdated gemma4
    # chat template"), and left in, it would be written to Discord and read
    # back next turn as our own prose. Google is explicit that prior thought
    # blocks must not re-enter the history.
    reasoning_regex: str = (
        r"(?i)"
        r"<\|channel>thought([\s\S]*?)(?:<channel\|>|$)"
        r"|<thought>([\s\S]*?)(?:</thought>|$)"
        r"|<think>([\s\S]*?)(?:</think>|$)"
        r"|(?:\[THOUGHT\]|\[REASONING\])([\s\S]*?)(?:\[/THOUGHT\]|\[/REASONING\]|$)"
    )

    @property
    def inference_root_url(self) -> str:
        """The backend's address, with no API path attached.

        For SDKs that own their own routes — the Anthropic client appends
        `/v1/messages` to whatever base URL it's given — appending `/v1`
        ourselves would send requests to `/v1/v1/messages`.
        """
        return f"{self.inference_scheme}://{self.inference_host}"

    @property
    def inference_base_url(self) -> str:
        """OpenAI-compatible base URL for the chat engine."""
        return f"{self.inference_root_url}/v1"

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
    engine = _get("INFERENCE_ENGINE", "openai").lower()
    host_default, scheme_default, key_default = _ENGINE_DEFAULTS.get(
        engine, _LOCAL_DEFAULTS
    )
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
        inference_engine=engine,
        inference_host=_get("INFERENCE_HOST") or host_default,
        inference_scheme=(_get("INFERENCE_SCHEME") or scheme_default).lower(),
        inference_api_key=_get("INFERENCE_API_KEY") or key_default,
        inference_http_keepalive=_get_bool("INFERENCE_HTTP_KEEPALIVE", False),
        embedding_model=_get("EMBEDDING_MODEL", "nomic-embed-text-v1.5"),
        embedding_host=_get("EMBEDDING_HOST"),
        embedding_scheme=_get("EMBEDDING_SCHEME").lower(),
        embedding_api_key=_get("EMBEDDING_API_KEY"),
        rag_db_path=_get("RAG_DB_PATH", "data/rag/knowledge.db"),
        context_length=_get_int("CONTEXT_LENGTH", 32 * 1024),
        vision_models=_get_set("VISION_MODELS"),
        image_models=_get_set("IMAGE_MODELS"),
        stream_idle_timeout_seconds=_get_int("STREAM_IDLE_TIMEOUT_SECONDS", 60),
        tool_timeout_seconds=_get_int("TOOL_TIMEOUT_SECONDS", 30),
        max_parallel_requests=_get_int("MAX_PARALLEL_REQUESTS", 1),
        max_attachment_bytes=_get_int("MAX_ATTACHMENT_BYTES", 8 * 1024 * 1024),
        rate_limit_requests=_get_int("RATE_LIMIT_REQUESTS", 5),
        rate_limit_window_seconds=_get_int("RATE_LIMIT_WINDOW_SECONDS", 60),
        squeeze_code_chars=_get_int("SQUEEZE_CODE_CHARS", 400),
    )


# Singleton — imported everywhere
config = load_config()
