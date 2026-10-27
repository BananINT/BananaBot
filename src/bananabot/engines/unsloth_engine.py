"""
unsloth_engine.py — Unsloth Studio, which is more than an OpenAI clone.

Unsloth speaks the OpenAI chat-completions API exactly, so the whole streaming
/ tool-calling / degrade machinery is inherited from `OpenAIEngine` unchanged.
What this subclass adds is everything Unsloth offers *beyond* that spec, which
`OpenAIEngine` has to assume away because a generic llama.cpp or vLLM server
doesn't have it.

The key structural fact (studio/backend/main.py) is that Unsloth mounts one
router twice:

    app.include_router(inference_router, prefix = "/api/inference", ...)
    app.include_router(inference_router, prefix = "/v1", ...)

So `/v1` is not just chat completions — `POST /v1/load`, `POST /v1/unload` and
`GET /v1/status` are all real endpoints. That turns three of `OpenAIEngine`'s
honest-but-pessimistic compromises into proper implementations:

  - **load** stops being a dummy one-token completion used to JIT-warm a model,
    and becomes an actual load with the configured context length.
  - **unload** stops being a warning that says VRAM may or may not be freed,
    and actually frees it.
  - **loaded vs. available** stop being the same list: `/v1/models` marks each
    entry with a `loaded` flag.

Cancellation improves too, via a different base path. `ChatCompletionRequest`
accepts a `cancel_id`, and `POST /api/inference/cancel` (mounted only under
/api/inference, not /v1) stops that specific run server-side — so /ftg can free
the GPU immediately instead of only hanging up the socket and hoping the
backend notices.

Those admin endpoints are plain REST rather than OpenAI-shaped, so they go
through a small httpx client of this engine's own rather than being forced
through the OpenAI SDK.
"""
from __future__ import annotations

import asyncio
import uuid
from typing import Any, Optional

from bananabot.config import config
from bananabot.engines import GenerationRequest, StreamAccumulator
from bananabot.log import get_logger
from bananabot.engines.openai_engine import OpenAIEngine

log = get_logger(__name__)

# Loading a large GGUF can take minutes (download, mmap, GPU offload), and the
# admin who asked for it is waiting on an ephemeral Discord reply either way.
LOAD_TIMEOUT_SECONDS = 900.0
ADMIN_TIMEOUT_SECONDS = 30.0

# Text-to-image families, for telling a diffusion checkpoint from an LLM in a
# catalog that doesn't distinguish them. Kept in step with the families
# Unsloth keys its own sampler defaults off, plus the Stable Diffusion names
# it can load but has no default entry for.
_IMAGE_FAMILIES = (
    "flux.1", "flux.2", "flux-1", "flux-2", "z-image", "qwen-image",
    "stable-diffusion", "sdxl", "sd3", "sd-3", "playground-v", "kandinsky",
)


def _looks_like_image_model(model_id: str) -> bool:
    return any(family in model_id.lower() for family in _IMAGE_FAMILIES)


class _CancelHandle:
    """What /ftg cancels for an Unsloth generation.

    Does both halves deliberately. The POST tells Unsloth to stop generating,
    which is the part that frees the GPU now rather than whenever the client
    disconnect is noticed. Cancelling the task is what the rest of the bot
    keys off: generation.py renders the cancellation notice and sends the DMs
    from `asyncio.CancelledError`, so a server-side stop that merely ended the
    stream cleanly would look like a normal short answer and the user would be
    told nothing.
    """

    def __init__(self, engine: "UnslothEngine", cancel_id: str) -> None:
        self._engine = engine
        self._cancel_id = cancel_id
        self._task = asyncio.current_task()

    async def cancel(self) -> None:
        try:
            await self._engine.cancel_run(self._cancel_id)
        except Exception as exc:
            log.debug(f"Server-side cancel failed for {self._cancel_id}: {exc}")
        finally:
            if self._task is not None and not self._task.done():
                self._task.cancel()


class UnslothEngine(OpenAIEngine):
    """Unsloth Studio: the OpenAI-compatible API plus its own admin endpoints."""

    def reports_loaded_status(self) -> bool:
        return True

    def __init__(self) -> None:
        # Opened alongside the OpenAI client in create_client(). One per
        # process, same lifetime as the bot.
        self._admin: Any = None

    # ── Endpoints ─────────────────────────────────────────────────────────

    @staticmethod
    def _studio(endpoint) -> str:
        """Base for the endpoints Unsloth mounts only under /api/inference."""
        return f"{endpoint.root_url}/api/inference"

    @property
    def _studio_root(self) -> str:
        return self._studio(config.chat)

    @property
    def _image_studio_root(self) -> str:
        """The image slot's studio base, which is a different server whenever
        IMAGE_HOST says so. Reading config.images rather than config.chat is
        the whole of what makes a separate diffusion box work: unset, the two
        are the same object and this is the line above."""
        return self._studio(config.images)

    @property
    def _v1_root(self) -> str:
        return config.chat.base_url

    # ── Lifecycle ─────────────────────────────────────────────────────────

    async def create_client(self) -> Any:
        import httpx

        client = await super().create_client()
        self._admin = httpx.AsyncClient(
            timeout=httpx.Timeout(ADMIN_TIMEOUT_SECONDS, connect=10.0),
            headers={"Authorization": f"Bearer {config.chat.api_key}"},
        )
        return client

    async def close_client(self, client: Any) -> None:
        if self._admin is not None:
            try:
                await self._admin.aclose()
            finally:
                self._admin = None
        await super().close_client(client)

    async def _request(
        self, method: str, url: str, *, json: dict | None = None, timeout: float | None = None
    ) -> Any:
        """One call against Unsloth's REST admin API.

        Opens a throwaway client when the long-lived one isn't up yet — the admin panel
        and model listings are reachable from paths (autocomplete, panel)
        that don't hold the bot's client.
        """
        import httpx

        client = self._admin
        owned = None
        if client is None:
            owned = httpx.AsyncClient(
                timeout=httpx.Timeout(ADMIN_TIMEOUT_SECONDS, connect=10.0),
                headers={"Authorization": f"Bearer {config.chat.api_key}"},
            )
            client = owned
        try:
            response = await client.request(method, url, json=json, timeout=timeout)
            response.raise_for_status()
            return response.json()
        finally:
            if owned is not None:
                await owned.aclose()

    # ── Models ────────────────────────────────────────────────────────────

    @property
    def _image_v1_root(self) -> str:
        return config.images.base_url

    async def _catalog(self, root: str | None = None) -> list[dict]:
        """`GET /v1/models`, keeping the per-entry `loaded` flag.

        Read as raw JSON rather than through the OpenAI SDK: `loaded` is an
        Unsloth addition to the model object, and going through the SDK's
        typed model would mean digging it back out of the extras.

        `root` defaults to the chat endpoint; the image slot passes its own,
        which differs only when IMAGE_HOST is set.
        """
        try:
            payload = await self._request("GET", f"{root or self._v1_root}/models")
        except Exception as exc:
            log.error(f"Could not list Unsloth models: {exc}")
            return []
        data = payload.get("data") if isinstance(payload, dict) else None
        return [entry for entry in (data or []) if isinstance(entry, dict)]

    async def list_available_models(self, client: Any) -> list[str]:
        # Everything the server can serve: resident models plus the local GGUFs
        # it could load on request.
        return [mid for entry in await self._catalog() if (mid := entry.get("id"))]

    async def list_loaded_models(self, client: Any) -> list[str]:
        # Genuinely different from the list above here, unlike on a plain
        # OpenAI-compatible server where /v1/models only reports what's live.
        return [
            mid
            for entry in await self._catalog()
            if entry.get("loaded") and (mid := entry.get("id"))
        ]

    # No `default_model` override: `list_loaded_models` above is the honest
    # answer, and it is the one generation.resolve_model asks for. Unsloth
    # has a real load step, so nominating an unloaded GGUF off the catalog
    # would have meant loading it — which is now `/admin load` and nothing
    # else.

    async def load_model(self, client: Any, model: str) -> None:
        payload: dict[str, Any] = {"model_path": model}
        if config.context_length is not None:
            payload["max_seq_length"] = config.context_length
        result = await self._request(
            "POST",
            f"{self._v1_root}/load",
            json=payload,
            timeout=LOAD_TIMEOUT_SECONDS,
        )
        status = (result or {}).get("status", "")
        log.info(f"Unsloth loaded '{model}' (status: {status or 'ok'}).")

    async def unload_model(self, client: Any, model: str) -> Optional[str]:
        await self._request(
            "POST", f"{self._v1_root}/unload", json={"model_path": model}
        )
        # None means "really unloaded" — no caveat for the admin to read,
        # unlike the generic OpenAI-compatible path.
        return None

    # ── Image models ──────────────────────────────────────────────────────
    #
    # A slot of its own, with its own endpoints — `POST /api/inference/images/
    # {load,unload}` and `GET /api/inference/images/status`. Only the
    # generation call (`/v1/images/generations`, inherited from OpenAIEngine)
    # is mounted under /v1 as well; these three are studio-only, same as
    # /cancel.

    async def loaded_image_model(self, client: Any) -> Optional[str]:
        try:
            status = await self._request(
                "GET", f"{self._image_studio_root}/images/status"
            )
        except Exception as exc:
            log.debug(f"Could not read the Unsloth image slot: {exc}")
            return None
        if not (status or {}).get("loaded"):
            return None
        return (status or {}).get("repo_id")

    async def list_image_models(self, client: Any) -> list[str]:
        """Diffusion checkpoints the image endpoint could load.

        Unsloth has no "list me the diffusion checkpoints" call: the catalog
        is one list, and the diffusion slot is a different subsystem from the
        LLM one, so nothing in an entry says which it belongs to.

        On a dedicated image server that doesn't matter — there are no LLMs in
        that catalog to confuse it with, so everything it lists is a
        candidate. Sharing a server with chat is the case that needs a filter,
        and the family names Unsloth keys its own sampler defaults off
        (diffusion_families.default_generation_params) are the signal
        available. A checkpoint named something else entirely won't be found,
        which is what `/admin load` is for.
        """
        catalog = await self._catalog(self._image_v1_root)
        ids = [mid for entry in catalog if (mid := entry.get("id"))]
        if config.images != config.chat:
            return ids
        return [mid for mid in ids if _looks_like_image_model(mid)]

    async def load_image_model(self, client: Any, model: str) -> None:
        await self._request(
            "POST",
            f"{self._image_studio_root}/images/load",
            json={"model_path": model},
            timeout=LOAD_TIMEOUT_SECONDS,
        )
        log.info(f"Unsloth loaded image model '{model}'.")

    async def unload_image_model(self, client: Any) -> None:
        await self._request("POST", f"{self._image_studio_root}/images/unload")

    async def cancel_run(self, cancel_id: str) -> int:
        """Stop one in-flight generation server-side. Returns how many it hit."""
        result = await self._request(
            "POST", f"{self._studio_root}/cancel", json={"cancel_id": cancel_id}
        )
        cancelled = int((result or {}).get("cancelled", 0))
        log.debug(f"Unsloth cancelled {cancelled} run(s) for {cancel_id}.")
        return cancelled

    # ── Presentation ──────────────────────────────────────────────────────

    def connection_error_hint(self) -> str:
        return (
            f"⚠️ Can't reach Unsloth Studio at `{config.chat.base_url}`. "
            "Is it running, and is `INFERENCE_API_KEY` a valid `sk-unsloth-…` key?"
        )

    def describe(self) -> str:
        return f"Unsloth Studio ({config.chat.base_url})"

    # ── Generation ────────────────────────────────────────────────────────

    def thinking_fields(self, enable_thinking: bool | None) -> dict[str, Any]:
        """Unsloth takes `enable_thinking` as a first-class request field.

        No need for the `chat_template_kwargs` indirection the base class
        falls back to — Unsloth in fact lifts that form *onto* this same field
        for clients that only know the OpenAI shape, so this is the direct
        route to the same place, and it also covers the safetensors/MLX
        backends rather than only the Jinja template path.
        """
        if enable_thinking is None:
            return {}
        return {"enable_thinking": enable_thinking}

    async def _generate(
        self, request: GenerationRequest, acc: StreamAccumulator
    ) -> None:
        # Tag the run so /ftg has something specific to cancel. Every round of
        # a tool-calling generation reuses the id, so cancelling reaches
        # whichever round is currently streaming.
        cancel_id = f"bananabot-{uuid.uuid4().hex}"
        request.extra_body.setdefault("cancel_id", cancel_id)
        self._set_cancel_handle(request.channel_id, _CancelHandle(self, cancel_id))

        try:
            await super()._generate(request, acc)
        finally:
            self._clear_cancel_handle(request.channel_id)
