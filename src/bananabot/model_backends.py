"""
model_backends.py — how one target's models are listed, loaded and unloaded.

A backend is built for one target *on that target's own endpoint*. That is
the whole point of this module: the image slot used to borrow the chat
engine's methods, so picking a separate image provider changed an address
that nothing listing or loading image models ever read, and a chat engine
that couldn't draw meant no image slot at all, whatever the image provider
was. Here every target gets a backend from its own provider's engine family
(`backend_for`), and nothing in it reaches for another target's config.

Backends are stateless about *which* model is active — that is the target's
(model_targets.Target). They only know how to talk to the server, and what
it says each of its models is for (model_kinds): a target lists only the
models of its kind, and `load` refuses one the server says is another kind
before anything is loaded.
"""
from __future__ import annotations

import asyncio
import base64
from typing import Any, Callable, Optional, Protocol

from bananabot.config import Endpoint, config
from bananabot.log import get_logger
from bananabot.model_kinds import OTHER, can_serve, is_kind, model_kinds, states_kinds

log = get_logger(__name__)

# Loading a large checkpoint can take minutes (download, mmap, GPU offload).
LOAD_TIMEOUT_SECONDS = 900.0
ADMIN_TIMEOUT_SECONDS = 30.0
LIST_TIMEOUT_SECONDS = 10.0

# Text-to-image families, for telling a diffusion checkpoint from an LLM in a
# catalog that doesn't say which is which. Kept in step with the families
# Unsloth keys its own sampler defaults off, plus the Stable Diffusion names
# it can load but has no default entry for, and the hosted APIs' own.
_IMAGE_FAMILIES = (
    "flux.1", "flux.2", "flux-1", "flux-2", "z-image", "qwen-image",
    "stable-diffusion", "sdxl", "sd3", "sd-3", "playground-v", "kandinsky",
    "dall-e", "gpt-image", "imagen",
)

EMBEDDING_HINTS = ("embed",)
TRANSCRIPTION_HINTS = ("whisper", "transcri", "stt", "asr", "parakeet", "voxtral", "canary")
SPEECH_HINTS = ("tts", "speech", "kokoro", "piper", "orpheus", "voice", "xtts", "chatterbox")
MUSIC_HINTS = ("music", "lyria", "suno", "udio", "stable-audio", "ace-step", "riffusion")
_HINTS = {
    "embedding": EMBEDDING_HINTS,
    "transcription": TRANSCRIPTION_HINTS,
    "speech": SPEECH_HINTS,
    "music": MUSIC_HINTS,
}

_NOUNS = {
    "chat": "a chat model",
    "image": "an image model",
    "embedding": "an embedding model",
    "transcription": "a transcription model",
    "speech": "a speech model",
    "music": "a music model",
    OTHER: "a kind of model this bot doesn't use",
}


def looks_like_image_model(model_id: str) -> bool:
    return any(family in model_id.lower() for family in _IMAGE_FAMILIES)


class ModelBackend(Protocol):
    """What a target needs from the server behind it.

    `client` is the bot's long-lived chat client. Only the chat backend uses
    it; it may be None (autocomplete, the panel), and every backend copes.
    """

    # Whether `list_loaded` is a real answer (models resident in VRAM) rather
    # than the catalog again.
    reports_loaded: bool
    # Whether the models listed are routes on a gateway rather than models.
    is_router: bool

    async def list_available(self, client: Any = None) -> list[str]: ...

    async def list_loaded(self, client: Any = None) -> list[str]: ...

    async def load(self, model: str, client: Any = None) -> None: ...

    async def unload(self, model: str, client: Any = None) -> Optional[str]:
        """Free the model. Returns a warning when it couldn't really be freed."""


class ImageBackend(ModelBackend, Protocol):
    async def generate(self, prompt: str, size: str) -> bytes:
        """Render `prompt`; raises engines.ImageModelNotLoaded when the slot is empty."""


# ── Shared REST helpers ───────────────────────────────────────────────────────

def _auth(endpoint: Endpoint) -> dict[str, str]:
    return {"Authorization": f"Bearer {endpoint.api_key or 'none'}"}


async def _request(
    endpoint: Endpoint, method: str, url: str, *, json: dict | None = None,
    params: dict | None = None, timeout: float = ADMIN_TIMEOUT_SECONDS,
) -> Any:
    """One REST call. A refusal raises with the server's own reason, which
    is what the admin needs to read — not httpx's generic status line."""
    import httpx

    from bananabot.engines.openai_engine import _error_detail

    async with httpx.AsyncClient(
        timeout=httpx.Timeout(timeout, connect=10.0), headers=_auth(endpoint)
    ) as http:
        response = await http.request(method, url, json=json, params=params)
    if response.status_code >= 400:
        raise RuntimeError(
            _error_detail(response) or f"{method} {url} failed ({response.status_code})."
        )
    return response.json()


def _entries(payload: Any) -> list[dict]:
    data = payload.get("data") if isinstance(payload, dict) else None
    return [entry for entry in (data or []) if isinstance(entry, dict)]


async def _catalog(endpoint: Endpoint) -> list[dict]:
    """The server's model entries as raw JSON, backend extras kept (`loaded`,
    `quant`, and whatever says what each model is — see model_kinds).

    `GET /v1/models`, except where the family has a richer listing: LM
    Studio's own `/api/v0/models` types each model, and Ollama says what a
    model does only through `/api/show`.
    """
    engine_name = (endpoint.engine or "openai").lower()
    if engine_name == "lms":
        try:
            return _entries(await _request(
                endpoint, "GET", f"{endpoint.root_url}/api/v0/models", timeout=LIST_TIMEOUT_SECONDS
            ))
        except Exception as exc:
            log.debug(f"LM Studio's /api/v0/models unavailable, using /v1/models: {exc}")
    entries = _entries(await _request(
        endpoint, "GET", f"{endpoint.base_url}/models", timeout=LIST_TIMEOUT_SECONDS
    ))
    if engine_name == "ollama":
        await _add_ollama_capabilities(endpoint, entries)
    return entries


async def _add_ollama_capabilities(endpoint: Endpoint, entries: list[dict]) -> None:
    """Each entry's `/api/show` capabilities, as `ollama_capabilities`.

    The first answer decides: a server that doesn't answer like Ollama costs
    that one request, and the catalog stays unlabelled. Then every entry,
    all at once — a model left out would read as a chat model beside
    labelled ones, and vanish from the embedding list.
    """
    async def show(entry: dict) -> bool:
        try:
            shown = await _request(
                endpoint, "POST", f"{endpoint.root_url}/api/show",
                json={"model": entry.get("id")}, timeout=LIST_TIMEOUT_SECONDS,
            )
        except Exception as exc:
            log.debug(f"Ollama capabilities unavailable for '{entry.get('id')}': {exc}")
            return False
        capabilities = shown.get("capabilities") if isinstance(shown, dict) else None
        if not isinstance(capabilities, list):
            return False
        entry["ollama_capabilities"] = capabilities
        return True

    if entries and await show(entries[0]):
        await asyncio.gather(*(show(entry) for entry in entries[1:]))


def _ids_of(
    kind: str, entries: list[dict], matches: Callable[[str], bool], *, fallback: bool = True
) -> list[str]:
    """The ids of `kind` in a catalog.

    Where the server says what its models are, exactly those it says are
    `kind` — none is a real answer, not a reason to offer everything.
    Where it says nothing, the names `matches` picks out, or (`fallback`)
    every id when no name does, as on a server dedicated to this kind.
    """
    if states_kinds(entries):
        return [mid for e in entries if (mid := e.get("id")) and is_kind(e, kind, reported=True)]
    ids = [mid for e in entries if (mid := e.get("id"))]
    named = [mid for mid in ids if matches(mid)]
    return named or (ids if fallback else [])


async def _refuse_other_kinds(endpoint: Endpoint, kind: str, model: str) -> None:
    """Raise when the server lists `model` as another kind than `kind`.

    For the targets with nothing to load, this is the only point where a
    wrong pick can be caught before the first request. An id the server
    doesn't list passes (a router's alias, a typed id), and so does every
    id when the catalog can't be read: choosing a model never needed the
    server up.
    """
    try:
        entries = await _catalog(endpoint)
    except Exception as exc:
        log.debug(f"Could not check '{model}' against the catalog: {exc}")
        return
    entry = next((e for e in entries if e.get("id") == model), None)
    if entry is None or not states_kinds(entries) or is_kind(entry, kind, reported=True):
        return
    stated = model_kinds(entry) or frozenset({"chat"})
    raise ValueError(
        f"`{model}` isn't {_NOUNS[kind]}: the server lists it as "
        f"{' and '.join(_NOUNS[k] for k in sorted(stated))}."
    )


# ── Chat ──────────────────────────────────────────────────────────────────────

class ChatBackend:
    """The LLM position: the active inference engine's own model methods,
    which is where the per-backend knowledge already lives."""

    def __init__(self, engine: Any) -> None:
        self._engine = engine

    @property
    def reports_loaded(self) -> bool:
        return self._engine.reports_loaded_status()

    @property
    def is_router(self) -> bool:
        return self._engine.is_router()

    async def list_available(self, client: Any = None) -> list[str]:
        return await self._engine.list_available_models(client)

    async def list_loaded(self, client: Any = None) -> list[str]:
        return await self._engine.list_loaded_models(client)

    async def load(self, model: str, client: Any = None) -> None:
        await self._engine.load_model(client, model)

    async def unload(self, model: str, client: Any = None) -> Optional[str]:
        return await self._engine.unload_model(client, model)


# ── Images ────────────────────────────────────────────────────────────────────

class OpenAIImageBackend:
    """`POST /v1/images/generations`, part of the OpenAI spec, so OpenAI
    itself and every local server that implements it. Nothing to load: the
    model is a name sent with each request."""

    reports_loaded = False
    is_router = False
    # Name the model in each request. Off where the server's own slot decides.
    sends_model = True

    def __init__(self, endpoint: Endpoint, model: Optional[str] = None, *, shares_chat: bool = False) -> None:
        self.endpoint = endpoint
        self.model = model
        self.shares_chat = shares_chat

    async def list_available(self, client: Any = None) -> list[str]:
        # Unlabelled, beside an LLM catalog, only what is named like a
        # diffusion model; a dedicated image server has nothing else to
        # confuse it with.
        matches = looks_like_image_model if self.shares_chat else (lambda _mid: True)
        return _ids_of("image", await _catalog(self.endpoint), matches)

    async def list_loaded(self, client: Any = None) -> list[str]:
        return [self.model] if self.model else []

    async def load(self, model: str, client: Any = None) -> None:
        """Nothing to load: the model is a name sent with each request. Only
        refuse one the server says isn't an image model."""
        await _refuse_other_kinds(self.endpoint, "image", model)

    async def unload(self, model: str, client: Any = None) -> Optional[str]:
        return None

    async def generate(self, prompt: str, size: str) -> bytes:
        """One image, as raw bytes.

        `b64_json` rather than the default `url`: a local backend hands back
        a URL into its own gallery, reachable only from wherever the bot is
        running — Discord could not fetch it, and it would rot as soon as the
        gallery was cleared. Bytes we can upload.
        """
        body: dict[str, Any] = {"prompt": prompt, "size": size, "n": 1, "response_format": "b64_json"}
        if self.sends_model and self.model:
            body["model"] = self.model
        payload = await self._post_generation(body)
        data = (payload or {}).get("data") or []
        b64 = data[0].get("b64_json") if data and isinstance(data[0], dict) else None
        if not b64:
            raise RuntimeError("The image endpoint returned no image.")
        return base64.b64decode(b64)

    async def _post_generation(self, body: dict[str, Any]) -> dict:
        """Raw httpx rather than the OpenAI SDK: the SDK's images client
        insists on its own model/param vocabulary, and local backends take
        neither."""
        import httpx

        from bananabot.engines import ImageModelNotLoaded
        from bananabot.engines.openai_engine import _error_detail

        async with httpx.AsyncClient(
            # Diffusion is slow, and slower still on the first call after a
            # load: the admin-set image timeout, not the web-fetch one.
            timeout=httpx.Timeout(float(config.image_timeout_seconds), connect=10.0),
            headers=_auth(self.endpoint),
        ) as http:
            response = await http.post(f"{self.endpoint.base_url}/images/generations", json=body)

        if response.status_code == 503:
            raise ImageModelNotLoaded(_error_detail(response) or "No image model loaded.")
        if response.status_code == 429:
            raise httpx.HTTPStatusError(
                f"Rate limit exceeded (429): {_error_detail(response)}",
                request=response.request,
                response=response,
            )
        if response.status_code >= 400:
            raise RuntimeError(
                _error_detail(response) or f"Image generation failed ({response.status_code})."
            )
        return response.json()


class UnslothImageBackend(OpenAIImageBackend):
    """Unsloth Studio's diffusion slot: a real load step, with its own
    endpoints — `POST /api/inference/images/{load,unload}` and
    `GET /api/inference/images/status`, mounted only under /api/inference.
    Generation is the inherited `/v1/images/generations`.

    Its loader takes only what Unsloth lists as text-to-image (`task`), the
    picks it has checked it can load, so `load` refuses anything else up
    front instead of letting the loader answer 400.
    """

    reports_loaded = True
    sends_model = False

    @property
    def _studio(self) -> str:
        return f"{self.endpoint.root_url}/api/inference/images"

    async def list_loaded(self, client: Any = None) -> list[str]:
        try:
            status = await _request(self.endpoint, "GET", f"{self._studio}/status")
        except Exception as exc:
            log.debug(f"Could not read the Unsloth image slot: {exc}")
            return []
        if not (status or {}).get("loaded"):
            return []
        repo = (status or {}).get("repo_id")
        return [repo] if repo else []

    async def load(self, model: str, client: Any = None) -> None:
        entry = await self._image_entry(model)
        body: dict[str, Any] = {"model_path": model}
        quant = entry.get("quant")
        if quant:
            # A GGUF checkpoint: without its file, the loader takes the repo
            # for a full diffusers pipeline, which it refuses for most repos.
            body["gguf_filename"] = await self._gguf_filename(model, str(quant))
            body["model_kind"] = "gguf"
        await _request(
            self.endpoint, "POST", f"{self._studio}/load", json=body, timeout=LOAD_TIMEOUT_SECONDS,
        )
        log.info(f"Unsloth loaded image model '{model}'.")

    async def _image_entry(self, model: str) -> dict:
        """`model`'s catalog entry, if Unsloth lists it as an image model."""
        entries = await _catalog(self.endpoint)
        images = _ids_of("image", entries, looks_like_image_model, fallback=False)
        if model not in images:
            listed = ", ".join(f"`{m}`" for m in images[:10])
            raise ValueError(
                f"`{model}` isn't an image model on this Unsloth server. "
                + (f"It lists: {listed}." if listed else
                   "It lists none; download one from Unsloth Studio's Images page.")
            )
        return next(e for e in entries if e.get("id") == model)

    async def _gguf_filename(self, model: str, quant: str) -> str:
        """The file of `model`'s `quant` variant, the one Unsloth listed."""
        payload = await _request(
            self.endpoint, "GET", f"{self.endpoint.root_url}/api/models/gguf-variants",
            params={"repo_id": model, "prefer_local_cache": "true"},
        )
        files = {
            str(v.get("quant", "")).lower(): v.get("filename")
            for v in (payload or {}).get("variants") or []
            if isinstance(v, dict)
        }
        filename = files.get(quant.lower()) or files.get(str((payload or {}).get("default_variant", "")).lower())
        if not filename:
            raise RuntimeError(f"Unsloth lists no `{quant}` file for `{model}`.")
        return filename

    async def unload(self, model: str, client: Any = None) -> Optional[str]:
        await _request(self.endpoint, "POST", f"{self._studio}/unload")
        return None


# ── Embeddings, transcription, speech ─────────────────────────────────────────

class CatalogBackend:
    """A model that is only a name sent with each request: embeddings,
    transcription and speech. Nothing to load or free; the catalog is the
    server's, narrowed to this kind — by what the server says, else by the
    entries named like it."""

    reports_loaded = False
    is_router = False

    def __init__(self, kind: str, endpoint: Endpoint, model: Optional[str], *, probe: bool = False) -> None:
        self.kind = kind
        self.endpoint = endpoint
        self.model = model
        self.hints = _HINTS[kind]
        self.probe = probe

    async def list_available(self, client: Any = None) -> list[str]:
        return _ids_of(
            self.kind, await _catalog(self.endpoint), lambda mid: any(h in mid.lower() for h in self.hints)
        )

    async def list_loaded(self, client: Any = None) -> list[str]:
        return [self.model] if self.model else []

    async def load(self, model: str, client: Any = None) -> None:
        """Refuse a model the server says is another kind. For embeddings,
        then one embedding, so a wrong name or a dead endpoint fails here,
        in front of the admin, rather than on the next query. The target
        has already pointed config at `model` when this runs."""
        await _refuse_other_kinds(self.endpoint, self.kind, model)
        if not self.probe:
            return
        from bananabot.rag import embed_text, embedding_status

        await embed_text("probe")
        stale = embedding_status().get("stale_chunks", 0)
        if stale:
            log.warning(
                f"🧠 Embedding model set to '{model}'. {stale} knowledge chunk(s) were "
                "embedded with a different model — run /knowledge reembed to backfill them."
            )

    async def unload(self, model: str, client: Any = None) -> Optional[str]:
        return None


# ── Music ─────────────────────────────────────────────────────────────────────

class MusicBackend(CatalogBackend):
    """`POST /v1/music/generations`, the OpenAI-style shape OmniRoute puts in
    front of ElevenLabs, Suno and the rest: `{model, prompt, duration,
    instrumental}` in, `{data: [{b64_json, format}]}` out. Like the image
    endpoint it isn't loaded, only named — so the catalog half is the same
    as speech's, and only generation is new."""

    def __init__(self, endpoint: Endpoint, model: Optional[str]) -> None:
        super().__init__("music", endpoint, model)

    async def generate(self, prompt: str, duration: int, instrumental: bool) -> tuple[bytes, str]:
        """One track, as raw bytes and its file extension.

        A server that answers with the audio itself rather than JSON (some
        local wrappers do, the way /v1/audio/speech does) is taken as is.
        """
        import httpx

        from bananabot.engines.openai_engine import _error_detail

        body: dict[str, Any] = {"prompt": prompt, "duration": duration, "instrumental": instrumental}
        if self.model:
            body["model"] = self.model
        async with httpx.AsyncClient(
            timeout=httpx.Timeout(float(config.music_timeout_seconds), connect=10.0),
            headers=_auth(self.endpoint),
        ) as http:
            response = await http.post(f"{self.endpoint.base_url}/music/generations", json=body)

        if response.status_code >= 400:
            raise RuntimeError(
                _error_detail(response) or f"Music generation failed ({response.status_code})."
            )
        content_type = response.headers.get("Content-Type", "").split(";")[0].strip().lower()
        if content_type.startswith("audio/"):
            return response.content, _AUDIO_EXTENSIONS.get(content_type, "mp3")

        data = (response.json() or {}).get("data") or []
        item = data[0] if data and isinstance(data[0], dict) else {}
        if not item.get("b64_json"):
            raise RuntimeError("The music endpoint returned no audio.")
        return base64.b64decode(item["b64_json"]), str(item.get("format") or "mp3").lower()


_AUDIO_EXTENSIONS = {
    "audio/mpeg": "mp3", "audio/mp3": "mp3", "audio/wav": "wav", "audio/x-wav": "wav",
    "audio/ogg": "ogg", "audio/opus": "opus", "audio/flac": "flac", "audio/aac": "aac",
}


# ── Factory ───────────────────────────────────────────────────────────────────

def backend_for(
    kind: str,
    endpoint: Endpoint,
    model: Optional[str],
    *,
    chat_engine: Any = None,
    shares_chat: bool = False,
) -> Optional[ModelBackend]:
    """The backend for `kind` on `endpoint`, or None when that engine family
    can't serve this kind at all (image generation on Anthropic)."""
    engine_name = (endpoint.engine or "openai").lower()
    if kind == "chat":
        return ChatBackend(chat_engine)
    if kind not in ("image", *_HINTS):
        raise ValueError(f"Unknown model target '{kind}'.")
    if not can_serve(engine_name, kind):
        return None
    if kind == "image":
        cls = UnslothImageBackend if engine_name == "unsloth" else OpenAIImageBackend
        return cls(endpoint, model, shares_chat=shares_chat)
    if kind == "music":
        return MusicBackend(endpoint, model)
    return CatalogBackend(kind, endpoint, model, probe=kind == "embedding")
