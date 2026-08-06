"""
engines.py — Pluggable inference-engine abstraction.

Every engine-specific concern — which client object to hold, how to open/close
it, how to check reachability, list/load/unload models, and stream a chat
response — lives behind the `InferenceEngine` protocol below. The rest of the
bot (main.py, lms.py, the cogs) only ever calls through the `engine` singleton,
so swapping the backend or adding a new one means writing one class here and
registering it in `_ENGINES` — nothing else in the codebase changes.
"""
from __future__ import annotations

from typing import Any, Awaitable, Callable, Optional, Protocol

from bananabot.config import config
from bananabot.log import get_logger

log = get_logger(__name__)


class InferenceEngine(Protocol):
    """Everything the rest of the bot needs from an inference backend."""

    def configure(self) -> None:
        """One-time, process-wide setup performed before the bot connects."""
        ...

    async def create_client(self) -> Any:
        """Build and open the long-lived client used for the whole bot lifetime."""
        ...

    async def close_client(self, client: Any) -> None:
        ...

    async def is_reachable(self, client: Any) -> bool:
        ...

    async def list_available_models(self, client: Any) -> list[str]:
        ...

    async def list_loaded_models(self, client: Any) -> list[str]:
        ...

    async def refresh_model_capabilities(self, client: Any) -> None:
        """Refresh the shared vision-capable model set (bananabot.model_state)."""
        ...

    async def load_model(self, client: Any, model: str) -> None:
        """Load/JIT-warm `model`. Raise on failure."""
        ...

    async def unload_model(self, client: Any, model: str) -> Optional[str]:
        """Unload `model` if the backend supports it. Returns an optional
        warning message to surface to the user when it can't actually unload."""
        ...

    def connection_error_hint(self) -> str:
        """User-facing hint shown when a request fails to connect."""
        ...

    def describe(self) -> str:
        """One-line human-readable description of the endpoint in use, for logs/UI."""
        ...

    async def generate_response(
        self,
        *,
        client: Any,
        system_prompt: str,
        messages: list[Any],
        username: str,
        force_model: str | None = None,
        on_update: Callable[[str, str, str], Awaitable[None]] | None = None,
        channel_id: int | None = None,
        response_format: dict | None = None,
        tools: list[Callable] | None = None,
    ) -> tuple[str, str, bool, int, float, str, list[dict]]:
        """Stream a chat completion. Returns (reply, model_used, used_vision,
        token_count, tokens_per_second, reasoning, tool_events)."""
        ...


class OpenAIEngine:
    """OpenAI-compatible REST backend (e.g. Unsloth Studio, vLLM, LM Studio's own
    OpenAI-compatible server). Talks over HTTP only — no SDK-specific handles."""

    def configure(self) -> None:
        return None

    async def create_client(self) -> Any:
        import httpx
        from openai import AsyncOpenAI

        # Per-operation HTTP timeout, kept above the idle budget so the stall
        # detection in openai_client.py is what actually decides when a quiet
        # generation is over, not httpx.
        timeout = httpx.Timeout(config.stream_idle_timeout_seconds + 30.0, connect=10.0)

        # Connection reuse is off by default. Every request shares one client,
        # so with keep-alive the connection that just carried an SSE stream is
        # the one the next request gets — including round 2 of a tool call,
        # issued immediately after round 1's stream closed. A backend that
        # doesn't cleanly serve a second request on such a connection accepts
        # the socket and never answers, which is indistinguishable from a hung
        # model. Against a local endpoint a fresh TCP handshake per request
        # costs nothing worth measuring.
        limits = (
            httpx.Limits(max_connections=100, max_keepalive_connections=20)
            if config.inference_http_keepalive
            else httpx.Limits(max_connections=100, max_keepalive_connections=0)
        )

        return AsyncOpenAI(
            api_key=config.inference_api_key,
            base_url=config.inference_base_url,
            http_client=httpx.AsyncClient(timeout=timeout, limits=limits),
        )

    async def close_client(self, client: Any) -> None:
        await client.close()

    async def is_reachable(self, client: Any) -> bool:
        try:
            await client.with_options(timeout=5.0).models.list()
            return True
        except Exception:
            return False

    async def list_available_models(self, client: Any) -> list[str]:
        from bananabot.openai_client import list_openai_models

        return await list_openai_models(client)

    async def list_loaded_models(self, client: Any) -> list[str]:
        from bananabot.openai_client import list_openai_models

        return await list_openai_models(client)

    async def refresh_model_capabilities(self, client: Any) -> None:
        # No standard capability-discovery endpoint over the OpenAI-compatible
        # API — vision support is left to the model, not tracked here.
        return None

    async def load_model(self, client: Any, model: str) -> None:
        # No standard "load" endpoint — a minimal completion forces the
        # backend to JIT-load it.
        await client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": "hi"}],
            max_tokens=1,
        )

    async def unload_model(self, client: Any, model: str) -> Optional[str]:
        return (
            f"Cleared `{model}` as the active model, but the OpenAI-compatible backend has no "
            "standard unload endpoint — whether VRAM is actually freed depends on your "
            "server. Check its own UI/API if it needs a manual unload."
        )

    def connection_error_hint(self) -> str:
        return f"⚠️ Can't reach API endpoint at `{config.inference_base_url}`. Please check your network or credentials."

    def describe(self) -> str:
        return f"OpenAI API ({config.inference_base_url})"

    async def generate_response(self, **kwargs) -> tuple[str, str, bool, int, float, str, list[dict]]:
        from bananabot.openai_client import generate_openai_response

        return await generate_openai_response(**kwargs)


class LMStudioEngine:
    """Native LM Studio backend via the `lmstudio` async SDK."""

    def configure(self) -> None:
        from lmstudio import configure_default_client

        configure_default_client(config.inference_host)

    async def create_client(self) -> Any:
        import lmstudio as lms

        client = lms.AsyncClient(api_host=config.inference_host)
        await client.__aenter__()
        return client

    async def close_client(self, client: Any) -> None:
        await client.__aexit__(None, None, None)

    async def is_reachable(self, client: Any) -> bool:
        import lmstudio as lms

        try:
            return await lms.AsyncClient.is_valid_api_host(config.inference_host)
        except Exception:
            return False

    async def list_available_models(self, client: Any) -> list[str]:
        import lmstudio as lms
        from bananabot.model_state import set_vision_capable_models

        try:
            if client:
                models = await client.llm.list_downloaded()
            else:
                async with lms.AsyncClient(api_host=config.inference_host) as c:
                    models = await c.llm.list_downloaded()

            identifiers = []
            new_vision_capable = set()
            for m in models:
                mid = getattr(m, "identifier", getattr(m, "model_key", getattr(m, "path", "")))
                if mid:
                    identifiers.append(mid)
                    if getattr(m, "vision", False):
                        new_vision_capable.add(mid)

            set_vision_capable_models(new_vision_capable)
            return identifiers
        except Exception as exc:
            log.error(f"Could not list available models: {exc}")
            return []

    async def list_loaded_models(self, client: Any) -> list[str]:
        import lmstudio as lms

        try:
            if client:
                models = await client.llm.list_loaded()
            else:
                async with lms.AsyncClient(api_host=config.inference_host) as c:
                    models = await c.llm.list_loaded()
            return [m.identifier for m in models]
        except Exception as exc:
            log.error(f"Could not list loaded models: {exc}")
            return []

    async def refresh_model_capabilities(self, client: Any) -> None:
        import lmstudio as lms
        from bananabot.model_state import set_vision_capable_models

        try:
            if client:
                models = await client.llm.list_downloaded()
            else:
                async with lms.AsyncClient(api_host=config.inference_host) as c:
                    models = await c.llm.list_downloaded()

            new_vision_capable = set()
            for m in models:
                if getattr(m, "vision", False):
                    mid = getattr(m, "identifier", getattr(m, "model_key", getattr(m, "path", "")))
                    if mid:
                        new_vision_capable.add(mid)
            set_vision_capable_models(new_vision_capable)
            log.info(f"Refreshed vision models. Vision capable: {list(new_vision_capable)}")
        except Exception as exc:
            log.warning(f"Could not refresh model capabilities: {exc}")

    async def load_model(self, client: Any, model: str) -> None:
        handle = await client.llm.model(model, config={"contextLength": config.context_length})
        del handle

    async def unload_model(self, client: Any, model: str) -> Optional[str]:
        handle = await client.llm.model(model)
        await handle.unload()
        return None

    def connection_error_hint(self) -> str:
        return f"⚠️ Can't reach LM Studio at `{config.inference_host}`. Is it running with the local server enabled?"

    def describe(self) -> str:
        return f"LM Studio ({config.inference_host})"

    async def generate_response(self, **kwargs) -> tuple[str, str, bool, int, float, str, list[dict]]:
        from bananabot.lms_engine import generate_lms_response

        return await generate_lms_response(**kwargs)


_ENGINES: dict[str, type] = {
    "openai": OpenAIEngine,
    "lms": LMStudioEngine,
}


def get_engine() -> InferenceEngine:
    engine_cls = _ENGINES.get(config.inference_engine, OpenAIEngine)
    return engine_cls()


# Singleton — imported everywhere in place of engine-name branching
engine: InferenceEngine = get_engine()
