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
    inference_engine: str  # "lms" | "openai"
    inference_host: str  # host:port, e.g. "localhost:1234"
    inference_scheme: str  # "http" | "https", used for the openai-compatible base URL
    inference_api_key: str  # sent as bearer token when inference_engine == "openai"

    # ── RAG / Knowledge base ──────────────────────────────────────────────
    # Embeddings are always fetched over the OpenAI-compatible REST API,
    # from the same inference_host, regardless of inference_engine.
    embedding_model: str
    rag_db_path: str

    # ── Model ────────────────────────────────────────────────────────────
    # No model is loaded automatically — an admin picks one at runtime via
    # /admin load. This is just the default context length used for that load.
    context_length: int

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
    response_timeout_minutes: int
    max_parallel_requests: int

    # ── Rate limiting ─────────────────────────────────────────────────────
    rate_limit_requests: int
    rate_limit_window_seconds: int

    # ── Logging ───────────────────────────────────────────────────────────
    log_level: str  # INFO | DEBUG | WARNING | ERROR

    # ── Squeeze preview (long code-block anti-spam, /ask + @mention + DM only) ──
    # A code block over this size collapses to a one-line summary while
    # streaming live (default_on_update, lms.py) instead of dumping raw
    # growing code into the channel; the same threshold applies again at
    # finalize (extract_oversized_code_blocks, helpers.py), where a block
    # that squeezed gets saved as a file attachment. Paragraphs are never
    # squeezed — only code blocks.
    squeeze_code_chars: int

    # ── Constants ─────────────────────────────────────────────────────────
    max_discord_embed_length: int = 1000
    reasoning_regex: str = r"(?i)<thought>([\s\S]*?)(?:</thought>|$)|(?:\[THOUGHT\]|\[REASONING\])([\s\S]*?)(?:\[/THOUGHT\]|\[/REASONING\]|$)"

    @property
    def response_timeout_seconds(self) -> float:
        return self.response_timeout_minutes * 60.0

    @property
    def inference_base_url(self) -> str:
        """OpenAI-compatible base URL derived from inference_host, for the openai engine and embeddings."""
        return f"{self.inference_scheme}://{self.inference_host}/v1"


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
        embedding_model=_get("EMBEDDING_MODEL", "nomic-embed-text-v1.5"),
        rag_db_path=_get("RAG_DB_PATH", "data/rag/knowledge.db"),
        context_length=_get_int("CONTEXT_LENGTH", 8192),
        load_chat_context=_get_bool("LOAD_CHAT_CONTEXT", True),
        enable_tools=_get_bool("ENABLE_TOOLS", True),
        enable_mcp=_get_bool("ENABLE_MCP", True),
        show_thinking=_get_bool("SHOW_THINKING", True),
        response_timeout_minutes=_get_int("RESPONSE_TIMEOUT_MINUTES", 10),
        max_parallel_requests=_get_int("MAX_PARALLEL_REQUESTS", 1),
        rate_limit_requests=_get_int("RATE_LIMIT_REQUESTS", 5),
        rate_limit_window_seconds=_get_int("RATE_LIMIT_WINDOW_SECONDS", 60),
        squeeze_code_chars=_get_int("SQUEEZE_CODE_CHARS", 400),
        log_level=_get("LOG_LEVEL", "INFO").upper(),
    )


# Singleton — imported everywhere
config = load_config()
