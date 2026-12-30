"""
The code default of every setting, as one `config` singleton.

Nothing here reads the environment. What an admin changes is persisted in
data/config.json and laid over these defaults: numbers by runtime_settings.py,
models and providers by model_targets.py, platform credentials by
platform/catalog.py. Clearing a setting restores the default below.

Prompts are not here, and are not configurable. Each one lives beside the code
that sends it — the summariser in platform/discord/cogs/tldr.py next to the schema it has to
agree with, and so on. A per-request override is available where it makes
sense to have one (`/ask system_prompt:`).
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Optional


# ── Endpoints ─────────────────────────────────────────────────────────────────

def _is_container() -> bool:
    return os.path.exists("/.dockerenv") or os.path.exists("/app/config")


class ServerAddress:
    """The URLs of a server known by `scheme` and `host`."""

    scheme: str
    host: str  # host[:port], e.g. "localhost:1234", "api.anthropic.com"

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


@dataclass(frozen=True)
class Endpoint(ServerAddress):
    """One backend: which client speaks to it, and where it lives.

    Chat, embeddings and images are three of these. They are frequently the
    same server and occasionally not — Unsloth and Anthropic serve no
    embedding models at all, and a diffusion checkpoint may well live on
    whichever box has the spare VRAM.

    Frozen because two of them being equal is a fact worth being able to
    check: `config.embeddings == config.chat`.
    """

    engine: str  # "lms" | "unsloth" | "openai" | "anthropic" | "gemini"
    host: str  # host[:port], e.g. "localhost:1234", "api.anthropic.com"
    scheme: str  # "http" | "https"
    api_key: str  # bearer token / API key
    model: Optional[str] = None


def _split_scheme(host: str, default_scheme: str) -> tuple[str, str]:
    """`"https://api.anthropic.com"` -> `("https", "api.anthropic.com")`; a
    bare `"host[:port]"` keeps `default_scheme`."""
    scheme, sep, rest = host.partition("://")
    return (scheme.lower(), rest) if sep else (default_scheme, host)


# ── Config dataclass ──────────────────────────────────────────────────────────

@dataclass
class Config:
    # ── Backends ─────────────────────────────────────────────────────────
    # One server usually does everything; the dashboard's Models page points
    # each job elsewhere when it doesn't.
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
    # about the embedding model and nothing to lose if it's deleted.
    reminder_db_path: str

    # ── Model ────────────────────────────────────────────────────────────
    # Applied at both ends of the same window: the context a model is loaded
    # with (`/admin load`), and the budget the conversation is trimmed to
    # before it goes out. They have to agree — see the note above
    # context.fit_messages_to_context for what claiming more than the backend
    # serves actually looks like. If None, context is left unbounded for the
    # backend to decide.
    context_length: Optional[int]
    # None leaves it to the server.
    temperature: Optional[float]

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
    # Requests answered at the same time, over all conversations. Read once,
    # when generation.py builds its semaphore: a change needs a restart.
    max_parallel_requests: int
    # Persisted runtime setting: largest attachment downloaded, in bytes;
    # zero disables the cap. Editable through the admin panel.
    max_attachment_bytes: int

    # ── Rate limiting ─────────────────────────────────────────────────────
    rate_limit_requests: int
    rate_limit_window_seconds: int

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
    # short funny/weird line — see platform/discord/cogs/banter.py. Gated three ways so it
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
    # enable flag and the admin account live in persisted state.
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
    # rather than shown. Add alternatives freely: BaseEngine._finalize takes the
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
    docker = _is_container()
    if docker:
        chat = Endpoint(engine="omniroute", host="omniroute:20128", scheme="http", api_key="omniroute")
        embeddings = Endpoint(engine="openai", host="llamacpp:8080", scheme="http", api_key="none")
    else:
        chat = embeddings = Endpoint(engine="openai", host="localhost:1234", scheme="http", api_key="lm-studio")

    return Config(
        chat=chat,
        embeddings=embeddings,
        images=chat,
        transcription=chat,
        transcription_model=DEFAULT_TRANSCRIPTION_MODEL,
        speech=chat,
        speech_model=DEFAULT_SPEECH_MODEL,
        music=chat,
        music_model=None,
        embedding_model="embeddinggemma-2",
        rag_db_path="/app/data/rag/knowledge.db" if docker else "data/rag/knowledge.db",
        reminder_db_path="/app/data/reminders/reminders.db" if docker else "data/reminders/reminders.db",
        context_length=None,
        temperature=None,
        model=None,
        stream_idle_timeout_seconds=180,
        tool_timeout_seconds=30,
        image_timeout_seconds=900,
        music_timeout_seconds=600,
        message_record_per_conversation=200,
        message_record_retention_days=30,
        max_tool_calls=40,
        stream_retry_attempts=2,
        max_parallel_requests=1,
        max_attachment_bytes=100 * 1024 * 1024,
        rate_limit_requests=5,
        rate_limit_window_seconds=60,
        default_context_messages=12,
        scrollback_blob_messages=0,
        squeeze_code_chars=1500,
        music_manifest_url=DEFAULT_MUSIC_MANIFEST_URL,
        banter_chance=0.015,
        banter_min_messages=8,
        banter_cooldown_seconds=1800,
        max_transcription_seconds=600,
        max_voice_playback_seconds=900,
        voice_volume_percent=100,
        voice_idle_disconnect_seconds=300,
        live_silence_ms=700,
        web_admin_port=8090,
        searxng_host="http://searxng:8080" if docker else "http://localhost:8080",
        sandbox_host="http://sandbox:8000" if docker else "http://localhost:8000",
    )


# Singleton — imported everywhere
config = load_config()
