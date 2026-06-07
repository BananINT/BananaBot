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


# ── Config dataclass ──────────────────────────────────────────────────────────

@dataclass
class Config:
    # ── Discord ──────────────────────────────────────────────────────────
    discord_token: str

    # ── LM Studio ────────────────────────────────────────────────────────
    lms_host: str
    lms_executable: str  # Path to LM Studio exe; empty = auto-discover
    fast_model: str
    smart_model: str
    fast_ctx: int
    smart_ctx: int

    # ── Prompts ───────────────────────────────────────────────────────────
    system_prompt: str
    tldr_prompt: str
    translate_prompt: str
    banana_reaction_prompt: str
    summary_reaction_prompt: str

    # ── Behaviour ─────────────────────────────────────────────────────────
    load_chat_context: bool
    response_timeout_minutes: int
    max_parallel_requests: int

    # ── Rate limiting ─────────────────────────────────────────────────────
    rate_limit_requests: int
    rate_limit_window_seconds: int

    # ── Logging ───────────────────────────────────────────────────────────
    log_level: str  # INFO | DEBUG | WARNING | ERROR

    # ── Constants ─────────────────────────────────────────────────────────
    max_llm_input_length: int = 1000
    max_discord_embed_length: int = 1000
    reasoning_regex: str = r"(?i)<thought>([\s\S]*?)(?:</thought>|$)|(?:\[THOUGHT\]|\[REASONING\])([\s\S]*?)(?:\[/THOUGHT\]|\[/REASONING\]|$)"

    @property
    def response_timeout_seconds(self) -> float:
        return self.response_timeout_minutes * 60.0


# ── Factory ───────────────────────────────────────────────────────────────────

def load_config() -> Config:
    return Config(
        # Required
        discord_token=_require("DISCORD_TOKEN"),
        system_prompt=_require("SYSTEM_PROMPT"),
        tldr_prompt=_require("TLDR_PROMPT"),
        translate_prompt=_require("TRANSLATE_PROMPT"),
        banana_reaction_prompt=_require("BANANA_REACTION_PROMPT"),
        summary_reaction_prompt=_require("SUMMARY_REACTION_PROMPT"),
        fast_model=_require("FAST_MODEL"),
        smart_model=_require("SMART_MODEL"),

        # Optional with safe defaults
        lms_host=_get("LMS_HOST", "http://localhost:1234"),
        lms_executable=_get("LMS_EXECUTABLE", ""),
        fast_ctx=_get_int("FAST_CTX", 4096),
        smart_ctx=_get_int("SMART_CTX", 8192),
        load_chat_context=_get_bool("LOAD_CHAT_CONTEXT", True),
        response_timeout_minutes=_get_int("RESPONSE_TIMEOUT_MINUTES", 1),
        max_parallel_requests=_get_int("MAX_PARALLEL_REQUESTS", 1),
        rate_limit_requests=_get_int("RATE_LIMIT_REQUESTS", 5),
        rate_limit_window_seconds=_get_int("RATE_LIMIT_WINDOW_SECONDS", 60),
        log_level=_get("LOG_LEVEL", "INFO").upper(),
    )


# Singleton — imported everywhere
config = load_config()
