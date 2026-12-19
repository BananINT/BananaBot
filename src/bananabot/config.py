"""
config.py — Loads and validates all environment variables.
Exposes a single `config` singleton used across the bot.

Chat-platform tokens and admins are not required here: they are set on the
admin page (data/config.json). DISCORD_TOKEN and ADMIN_USER_ID are still read
as a fallback so a deployment that has them keeps working. See .env.example for
all recognised keys.

Prompts are not here, and are not configurable. Each one lives beside the code
that sends it — the /ask persona in cogs/ask.py, the summariser in cogs/tldr.py
next to the schema it has to agree with, and so on. As environment variables
they were five strings describing behaviour written down a long way from the
behaviour, and they drifted: the paragraph explaining the transcript format
lived in .env while context.py rendered it, and ended up describing a format
that no longer existed. A per-request override is still available where it
makes sense to have one (`/ask system_prompt:`).
"""
from __future__ import annotations

import os
import sys
from dataclasses import dataclass
from typing import Optional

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


def _get_float(key: str, default: float) -> float:
    raw = os.getenv(key, "").strip()
    if not raw:
        return default
    try:
        return float(raw)
    except ValueError:
        log.warning(f"{key} must be a number, got '{raw}'. Using default: {default}")
        return default


def _get_optional_int(key: str) -> Optional[int]:
    raw = os.getenv(key, "").strip()
    if not raw or raw.lower() in ("none", "unset", "null", "auto", "0"):
        return None
    try:
        val = int(raw)
        return val if val > 0 else None
    except ValueError:
        log.warning(f"{key} must be an integer or unset, got '{raw}'.")
        return None


def _legacy_admin_id() -> Optional[int]:
    """ADMIN_USER_ID if set (an older deployment's admin); not required."""
    raw = _get("ADMIN_USER_ID")
    if not raw:
        return None
    try:
        return int(raw)
    except ValueError:
        log.warning(f"ADMIN_USER_ID must be an integer Discord user ID, got '{raw}'. Ignoring it.")
        return None


def _require_log_level() -> str:
    level = _require("LOG_LEVEL").upper()
    valid_levels = ("DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL")
    if level not in valid_levels:
        log.error(f"LOG_LEVEL must be one of {', '.join(valid_levels)}, got '{level}'.")
        sys.exit(1)
    return level


# ── Endpoints ─────────────────────────────────────────────────────────────────
#
# One default for every engine — a local server on localhost, over http,
# behind a placeholder key nothing checks. A hosted engine (anthropic,
# gemini) has no special-cased default host: picking one means setting
# {PREFIX}_HOST (and usually {PREFIX}_API_KEY) yourself, the same as
# pointing "openai" at a remote server.
_DEFAULTS = ("localhost:1234", "http", "lm-studio")


def _is_container() -> bool:
    return os.path.exists("/.dockerenv") or os.path.exists("/app/config")


@dataclass(frozen=True)
class Endpoint:
    """One backend: which client speaks to it, and where it lives.

    Chat, embeddings and images are three of these. They are frequently the
    same server and occasionally not — Unsloth and Anthropic serve no
    embedding models at all, and a diffusion checkpoint may well live on
    whichever box has the spare VRAM — so each is configured the same way and
    each falls back to the chat endpoint when it says nothing.

    Frozen because two of them being equal is a fact worth being able to
    check: `config.embeddings == config.chat` is what used to be a
    hand-written `embeddings_are_separate`.
    """

    engine: str  # "lms" | "unsloth" | "openai" | "anthropic" | "gemini"
    host: str  # host[:port], e.g. "localhost:1234", "api.anthropic.com"
    scheme: str  # "http" | "https"
    api_key: str  # bearer token / API key
    model: Optional[str] = None

    @property
    def root_url(self) -> str:
        """The address with no API path attached.

        For SDKs that own their own routes — the Anthropic client appends
        `/v1/messages` to whatever base URL it's given — appending `/v1`
        ourselves would send requests to `/v1/v1/messages`.
        """
        return f"{self.scheme}://{self.host}"

    @property
    def base_url(self) -> str:
        """OpenAI-compatible base URL."""
        return f"{self.root_url}/v1"


def _split_scheme(host: str, default_scheme: str) -> tuple[str, str]:
    """`"https://api.anthropic.com"` -> `("https", "api.anthropic.com")`; a
    bare `"host[:port]"` keeps `default_scheme`."""
    scheme, sep, rest = host.partition("://")
    return (scheme.lower(), rest) if sep else (default_scheme, host)


def _endpoint(prefix: str, fallback: "Endpoint | None" = None) -> Endpoint:
    """Read one `{PREFIX}_ENGINE/HOST/API_KEY` group — `{PREFIX}_HOST` carries
    the scheme too (`"https://host:port"`), rather than a separate `_SCHEME`
    variable, since the two are never independent: nobody points a host at
    one scheme and means another.

    With no `fallback` this is the primary endpoint, and unset values come
    from `_DEFAULTS` — the same for every engine, see the comment above it.
    With one, an unset `{PREFIX}_HOST` means "same server as chat" and the
    fallback is returned unchanged — so the common case of one server doing
    everything needs no configuration, and `endpoint == config.chat` stays
    true rather than merely equivalent.
    """
    if fallback is None:
        default_engine = "omniroute" if _is_container() else "openai"
        engine = _get(f"{prefix}_ENGINE", default_engine).lower()
        default_host, default_scheme, key = (
            ("omniroute:20128", "http", "omniroute")
            if _is_container()
            else _DEFAULTS
        )
        scheme, host = _split_scheme(_get(f"{prefix}_HOST") or default_host, default_scheme)
        return Endpoint(
            engine=engine,
            host=host,
            scheme=scheme,
            api_key=_get(f"{prefix}_API_KEY") or key,
        )

    raw_host = _get(f"{prefix}_HOST")
    if not raw_host:
        return fallback

    # A separate box, so only the address is really required: scheme and key
    # are usually the same as chat's, and the engine almost always is too.
    scheme, host = _split_scheme(raw_host, fallback.scheme)
    return Endpoint(
        engine=_get(f"{prefix}_ENGINE", fallback.engine).lower(),
        host=host,
        scheme=scheme,
        api_key=_get(f"{prefix}_API_KEY") or fallback.api_key,
        model=fallback.model,
    )


# ── Config dataclass ──────────────────────────────────────────────────────────

@dataclass
class Config:
    # ── Discord ──────────────────────────────────────────────────────────
    admin_user_id: Optional[int]  # legacy: a Discord admin from ADMIN_USER_ID (see permissions)
    log_level: str

    # ── Backends ─────────────────────────────────────────────────────────
    # Three endpoints, configured identically (INFERENCE_*, EMBEDDING_*,
    # IMAGE_*), each defaulting to the chat one. One server usually does all
    # three; when it doesn't, only the address has to be said again.
    chat: Endpoint
    # Embeddings always go over an OpenAI-compatible /v1/embeddings, whatever
    # the chat engine is — but not necessarily the same server. Unsloth and
    # Anthropic serve no embedding models at all, so the knowledge base needs
    # somewhere else to go (LM Studio, Ollama, llama.cpp, OpenAI).
    embeddings: Endpoint
    # Text-to-image. A diffusion checkpoint is a second model in VRAM, so it
    # is often on whichever box has room rather than beside the LLM.
    images: Endpoint
    # Speech-to-text over an OpenAI-compatible /v1/audio/transcriptions, for
    # voice messages, audio files and video soundtracks (audio.py). Starts
    # out as the chat endpoint; the admin panel points it elsewhere.
    transcription: Endpoint
    transcription_model: str
    # Text-to-speech over an OpenAI-compatible /v1/audio/speech, used when
    # the admin panel's speech backend is "provider" rather than local Piper.
    speech: Endpoint
    speech_model: str
    # Text-to-music over /v1/music/generations (OmniRoute's shape). Starts
    # out as the chat endpoint; None leaves the pick to the catalog.
    music: Endpoint
    music_model: Optional[str]

    # ── RAG / Knowledge base ──────────────────────────────────────────────
    embedding_model: str
    rag_db_path: str

    # ── Reminders ─────────────────────────────────────────────────────────
    # A separate file from the knowledge base on purpose: this one is a queue
    # that empties itself, and it holds no vectors, so it has nothing to say
    # about EMBEDDING_MODEL and nothing to lose if it's deleted.
    reminder_db_path: str

    # ── Model ────────────────────────────────────────────────────────────
    # Applied at both ends of the same window: the context a model is loaded
    # with (`/admin load`), and the budget the conversation is trimmed to
    # before it goes out. They have to agree — see the note above
    # context.fit_messages_to_context for what claiming more than the backend
    # serves actually looks like. If None, context is left unbounded for the
    # backend to decide.
    context_length: Optional[int]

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
    # One image render, start to finish: the HTTP wait on the image endpoint
    # and generate_image's tool budget both come from this. Diffusion on a
    # local GPU can take many minutes, far past tool_timeout_seconds.
    image_timeout_seconds: int
    # The same for one generated track: a few minutes of audio can take as
    # long to compose as it does to play.
    music_timeout_seconds: int
    # How many messages per conversation the message record keeps (0 turns
    # recording off), and for how many days (platform/record.py).
    message_record_per_conversation: int
    message_record_retention_days: int
    # Tool calls one reply may make before tools are withdrawn and the model
    # has to answer with what it has: the backstop for a model that keeps
    # rotating between tools without converging (tool_guard.ToolGuard).
    max_tool_calls: int
    # How many times one model round is re-sent when the provider fails it
    # before producing anything at all (a gateway's "stream produced no
    # event" or a 502/503/504). Never after any output, so nothing is
    # replayed. 0 turns it off.
    stream_retry_attempts: int
    max_parallel_requests: int
    # Persisted runtime setting: largest attachment downloaded, in bytes;
    # zero disables the cap. Editable through the admin panel.
    max_attachment_bytes: int

    # ── Rate limiting ─────────────────────────────────────────────────────
    rate_limit_requests: int
    rate_limit_window_seconds: int

    # LOG_LEVEL is deliberately absent: logging has to be configured before
    # anything can read this config (which logs while loading), so log.py
    # reads that one variable straight from the environment.

    # ── Context window ───────────────────────────────────────────────────
    # Default number of chat messages imported into context. Strictly > 0 keeps
    # the rolling window active; 0 disables history import and rolling window.
    default_context_messages: int

    # ── Scroll-back attachments ───────────────────────────────────────────
    # How many of the newest history messages get their attachments read in
    # full, like the message being answered does. Zero — the default — is
    # "named, never fetched": the model is shown `<FILE spec.pdf></FILE>` and
    # knows to ask rather than invent, and a ping costs no downloads, no OCR
    # and no PDF extraction for files nobody mentioned. Raise it and the
    # newest N messages fill in, at N messages' worth of latency per request.
    scrollback_blob_messages: int

    # ── Squeeze preview (long code-block anti-spam, /ask + @mention + DM only) ──
    # The moment a streaming code block passes this size it collapses, for
    # good, to a one-line summary (live_view.py) instead of dumping raw
    # growing code into the channel, and the block itself streams into a
    # snippet file attached when the reply finishes. Paragraphs are never
    # squeezed — only code blocks.
    #
    # Near CHUNK_LIMIT rather than the 400 (~12 lines) it used to be: the
    # squeeze is a display decision, and most real answers crossed that line
    # for a block that would have fitted in the message perfectly well. A
    # block that stays in the message needs no recovery on the next read —
    # it is simply there — so only genuinely huge ones take the lossy path.
    squeeze_code_chars: int

    # ── Random pop-ins ───────────────────────────────────────────────────
    # The bot occasionally chiming into a guild channel unprompted, with a
    # short funny/weird line — see cogs/banter.py. Gated three ways so it
    # reads as "occasionally, in a channel that's actually alive" rather
    # than a metronome: a per-message coin flip, a floor on how many
    # messages must have passed since the last one, and a cooldown on top
    # of that so a suddenly-busy channel doesn't get several in a row.
    banter_chance: float
    banter_min_messages: int
    banter_cooldown_seconds: int

    # ── Audio ─────────────────────────────────────────────────────────────
    # Longest stretch of audio sent for transcription (audio.py), and
    # longest clip a voice channel will play (voice_player.py). Both are
    # provider or channel time that one upload shouldn't monopolise.
    max_transcription_seconds: int
    max_voice_playback_seconds: int
    # Voice channel playback volume, and how long the bot lingers in a voice
    # channel with nothing to play (0 = until told to leave).
    voice_volume_percent: int
    voice_idle_disconnect_seconds: int
    # Live voice (/voice live): how long a speaker must pause before their
    # turn counts as finished. Lower answers sooner and cuts people off more.
    live_silence_ms: int

    # ── Web admin ─────────────────────────────────────────────────────────
    # TCP port of the web admin page (admin/web/). Code default only; the
    # enable flag and login token live in persisted state.
    web_admin_port: int

    # ── Music ─────────────────────────────────────────────────────────────
    # The library the bot can pick tracks from and attach, as a JSON manifest
    # `{tracks: [{title, filename, url, bytes, mimeType}, ...]}`. `url` is
    # resolved against this same host, so a manifest generated for one
    music_manifest_url: str

    # ── Web Search & Browser ──────────────────────────────────────────────
    searxng_host: str
    sandbox_host: str

    # ── Model ─────────────────────────────────────────────────────────────
    # Active loaded model (persisted in data/config.json, None until loaded)
    model: Optional[str] = None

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



# ── Factory ───────────────────────────────────────────────────────────────────

# OpenAI's name, and the one most self-hosted Whisper servers alias too.
DEFAULT_TRANSCRIPTION_MODEL = "whisper-1"
# The banana music library. The admin panel can point it at another
# manifest, or at a folder of files in data/music (tools/music_tools.py).
DEFAULT_MUSIC_MANIFEST_URL = "https://bananint.fr/audio/manifest.json"
DEFAULT_SPEECH_MODEL = "tts-1"


def load_config() -> Config:
    chat = _endpoint("INFERENCE")
    is_cont = _is_container()

    if not _get("EMBEDDING_HOST") and is_cont:
        embeddings = Endpoint(
            engine=_get("EMBEDDING_ENGINE", "openai").lower(),
            host="llamacpp:8080",
            scheme="http",
            api_key=_get("EMBEDDING_API_KEY", "none"),
        )
    else:
        embeddings = _endpoint("EMBEDDING", chat)

    return Config(
        # Required
        admin_user_id=_legacy_admin_id(),
        log_level=_require_log_level(),

        # Optional with safe defaults
        chat=chat,
        embeddings=embeddings,
        images=_endpoint("IMAGE", chat),
        transcription=chat,
        transcription_model=DEFAULT_TRANSCRIPTION_MODEL,
        speech=chat,
        speech_model=DEFAULT_SPEECH_MODEL,
        music=chat,
        music_model=None,
        embedding_model=_get("EMBEDDING_MODEL", "embeddinggemma-2"),
        rag_db_path=_get("RAG_DB_PATH", "/app/data/rag/knowledge.db" if is_cont else "data/rag/knowledge.db"),
        reminder_db_path=_get("REMINDER_DB_PATH", "/app/data/reminders/reminders.db" if is_cont else "data/reminders/reminders.db"),
        context_length=_get_optional_int("CONTEXT_LENGTH"),
        model=None,
        stream_idle_timeout_seconds=_get_int("STREAM_IDLE_TIMEOUT_SECONDS", 180),
        tool_timeout_seconds=_get_int("TOOL_TIMEOUT_SECONDS", 30),
        image_timeout_seconds=900,
        music_timeout_seconds=600,
        message_record_per_conversation=200,
        message_record_retention_days=30,
        max_tool_calls=40,
        stream_retry_attempts=2,
        max_parallel_requests=_get_int("MAX_PARALLEL_REQUESTS", 1),
        max_attachment_bytes=100 * 1024 * 1024,
        rate_limit_requests=_get_int("RATE_LIMIT_REQUESTS", 5),
        rate_limit_window_seconds=_get_int("RATE_LIMIT_WINDOW_SECONDS", 60),
        default_context_messages=_get_int("DEFAULT_CONTEXT_MESSAGES", 12),
        scrollback_blob_messages=_get_int("SCROLLBACK_BLOB_MESSAGES", 0),
        squeeze_code_chars=_get_int("SQUEEZE_CODE_CHARS", 1500),
        music_manifest_url=DEFAULT_MUSIC_MANIFEST_URL,
        banter_chance=_get_float("BANTER_CHANCE", 0.015),
        banter_min_messages=_get_int("BANTER_MIN_MESSAGES", 8),
        banter_cooldown_seconds=_get_int("BANTER_COOLDOWN_SECONDS", 1800),
        max_transcription_seconds=600,
        max_voice_playback_seconds=900,
        voice_volume_percent=100,
        voice_idle_disconnect_seconds=300,
        live_silence_ms=700,
        web_admin_port=8090,
        searxng_host=_get("SEARXNG_HOST", "http://searxng:8080" if is_cont else "http://localhost:8080"),
        sandbox_host=_get("SANDBOX_HOST", "http://sandbox:8000" if is_cont else "http://localhost:8000"),
    )


# Singleton — imported everywhere
config = load_config()
