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
(model_targets.Target). They only know how to talk to the server.
"""
from __future__ import annotations

import base64
from typing import Any, Optional, Protocol

from bananabot.config import Endpoint
from bananabot.log import get_logger

log = get_logger(__name__)

# Diffusion is slow, and slower still on the first call after a load. Well
# past config.tool_timeout_seconds, which is sized for a web fetch.
IMAGE_TIMEOUT_SECONDS = 300.0
# Loading a large checkpoint can take minutes (download, mmap, GPU offload).
LOAD_TIMEOUT_SECONDS = 900.0
ADMIN_TIMEOUT_SECONDS = 30.0
LIST_TIMEOUT_SECONDS = 10.0

# Engine families with no image generation endpoint at all.
_NO_IMAGE_ENGINES = frozenset({"anthropic", "lms"})

# Text-to-image families, for telling a diffusion checkpoint from an LLM in a
# catalog that doesn't distinguish them. Kept in step with the families
# Unsloth keys its own sampler defaults off, plus the Stable Diffusion names
# it can load but has no default entry for.
_IMAGE_FAMILIES = (
    "flux.1", "flux.2", "flux-1", "flux-2", "z-image", "qwen-image",
    "stable-diffusion", "sdxl", "sd3", "sd-3", "playground-v", "kandinsky",
)

EMBEDDING_HINTS = ("embed",)
TRANSCRIPTION_HINTS = ("whisper", "transcri", "stt", "asr", "parakeet", "voxtral", "canary")
SPEECH_HINTS = ("tts", "speech", "kokoro", "piper", "orpheus", "voice", "xtts", "chatterbox")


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
    timeout: float = ADMIN_TIMEOUT_SECONDS,
) -> Any:
    import httpx

    async with httpx.AsyncClient(
        timeout=httpx.Timeout(timeout, connect=10.0), headers=_auth(endpoint)
    ) as http:
        response = await http.request(method, url, json=json)
        response.raise_for_status()
        return response.json()


async def _catalog(endpoint: Endpoint) -> list[dict]:
    """`GET /v1/models` as raw JSON entries, keeping backend extras (`loaded`)."""
    payload = await _request(endpoint, "GET", f"{endpoint.base_url}/models", timeout=LIST_TIMEOUT_SECONDS)
    data = payload.get("data") if isinstance(payload, dict) else None
    return [entry for entry in (data or []) if isinstance(entry, dict)]


async def _catalog_ids(endpoint: Endpoint) -> list[str]:
    return [mid for entry in await _catalog(endpoint) if (mid := entry.get("id"))]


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
        ids = await _catalog_ids(self.endpoint)
        if not self.shares_chat:
            return ids
        # Beside an LLM catalog, only what is named like a diffusion model.
        # A dedicated image server has nothing else to confuse it with.
        return [mid for mid in ids if looks_like_image_model(mid)] or ids

    async def list_loaded(self, client: Any = None) -> list[str]:
        return [self.model] if self.model else []

    async def load(self, model: str, client: Any = None) -> None:
        return None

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
            timeout=httpx.Timeout(IMAGE_TIMEOUT_SECONDS, connect=10.0),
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
    Generation is the inherited `/v1/images/generations`."""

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
        await _request(
            self.endpoint, "POST", f"{self._studio}/load",
            json={"model_path": model}, timeout=LOAD_TIMEOUT_SECONDS,
        )
        log.info(f"Unsloth loaded image model '{model}'.")

    async def unload(self, model: str, client: Any = None) -> Optional[str]:
        await _request(self.endpoint, "POST", f"{self._studio}/unload")
        return None


# ── Embeddings, transcription, speech ─────────────────────────────────────────

class CatalogBackend:
    """A model that is only a name sent with each request: embeddings,
    transcription and speech. Nothing to load or free; the catalog is
    `/v1/models`, narrowed to the entries named like this kind of model."""

    reports_loaded = False
    is_router = False

    def __init__(self, endpoint: Endpoint, model: Optional[str], hints: tuple[str, ...], *, probe: bool = False) -> None:
        self.endpoint = endpoint
        self.model = model
        self.hints = hints
        self.probe = probe

    async def list_available(self, client: Any = None) -> list[str]:
        ids = await _catalog_ids(self.endpoint)
        matching = [m for m in ids if any(h in m.lower() for h in self.hints)]
        return matching or ids

    async def list_loaded(self, client: Any = None) -> list[str]:
        return [self.model] if self.model else []

    async def load(self, model: str, client: Any = None) -> None:
        """For embeddings: one embedding, so a wrong name or a dead endpoint
        fails here, in front of the admin, rather than on the next query.
        The target has already pointed config at `model` when this runs."""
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
    if kind == "image":
        if engine_name in _NO_IMAGE_ENGINES:
            return None
        cls = UnslothImageBackend if engine_name == "unsloth" else OpenAIImageBackend
        return cls(endpoint, model, shares_chat=shares_chat)
    if kind == "embedding":
        return CatalogBackend(endpoint, model, EMBEDDING_HINTS, probe=True)
    if kind == "transcription":
        return CatalogBackend(endpoint, model, TRANSCRIPTION_HINTS)
    if kind == "speech":
        return CatalogBackend(endpoint, model, SPEECH_HINTS)
    raise ValueError(f"Unknown model target '{kind}'.")
