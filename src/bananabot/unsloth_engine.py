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
from bananabot.openai_engine import OpenAIEngine

log = get_logger(__name__)

# Loading a large GGUF can take minutes (download, mmap, GPU offload), and the
# admin who asked for it is waiting on an ephemeral Discord reply either way.
LOAD_TIMEOUT_SECONDS = 900.0
ADMIN_TIMEOUT_SECONDS = 30.0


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

    def __init__(self) -> None:
        # Opened alongside the OpenAI client in create_client(). One per
        # process, same lifetime as the bot.
        self._admin: Any = None

    # ── Endpoints ─────────────────────────────────────────────────────────

    @property
    def _studio_root(self) -> str:
        """Base for the endpoints Unsloth mounts only under /api/inference."""
        return f"{config.inference_scheme}://{config.inference_host}/api/inference"

    @property
    def _v1_root(self) -> str:
        return config.inference_base_url

    # ── Lifecycle ─────────────────────────────────────────────────────────

    async def create_client(self) -> Any:
        import httpx

        client = await super().create_client()
        self._admin = httpx.AsyncClient(
            timeout=httpx.Timeout(ADMIN_TIMEOUT_SECONDS, connect=10.0),
            headers={"Authorization": f"Bearer {config.inference_api_key}"},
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

        Opens a throwaway client when the long-lived one isn't up yet — /status
        and the model listings are reachable from paths (autocomplete, /status)
        that don't hold the bot's client.
        """
        import httpx

        client = self._admin
        owned = None
        if client is None:
            owned = httpx.AsyncClient(
                timeout=httpx.Timeout(ADMIN_TIMEOUT_SECONDS, connect=10.0),
                headers={"Authorization": f"Bearer {config.inference_api_key}"},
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

    async def _catalog(self) -> list[dict]:
        """`GET /v1/models`, keeping the per-entry `loaded` flag.

        Read as raw JSON rather than through the OpenAI SDK: `loaded` is an
        Unsloth addition to the model object, and going through the SDK's
        typed model would mean digging it back out of the extras.
        """
        try:
            payload = await self._request("GET", f"{self._v1_root}/models")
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

    async def default_model(self, client: Any) -> Optional[str]:
        # Unlike a generic OpenAI-compatible server, Unsloth says which model
        # is resident — so adopt that rather than the first one listed, which
        # may well be a GGUF sitting on disk that nothing has loaded. With
        # nothing resident there's nothing to prefer, so take the first one
        # listed instead of refusing.
        loaded = await self.list_loaded_models(client)
        if loaded:
            return loaded[0]

        model = await super().default_model(client)
        if model:
            # Unsloth has a real load step, so unlike an OpenAI-compatible
            # server naming the model isn't enough — generating against an
            # unloaded one just fails. A failed load is worth reporting but
            # not fatal: the model id is still the best answer available.
            try:
                await self.load_model(client, model)
            except Exception as exc:
                log.warning(f"Could not load '{model}' to answer with: {exc}")
        return model

    async def load_model(self, client: Any, model: str) -> None:
        result = await self._request(
            "POST",
            f"{self._v1_root}/load",
            json={"model_path": model, "max_seq_length": config.context_length},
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
            f"⚠️ Can't reach Unsloth Studio at `{config.inference_base_url}`. "
            "Is it running, and is `INFERENCE_API_KEY` a valid `sk-unsloth-…` key?"
        )

    def describe(self) -> str:
        return f"Unsloth Studio ({config.inference_base_url})"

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
