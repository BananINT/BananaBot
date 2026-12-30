from __future__ import annotations

import base64
from typing import Any, Optional

from bananabot.interfaces.engine import ChatClient, ImageModelNotLoaded
from bananabot.models import server_api
from bananabot.models.named_model_backend import NamedModelBackend
from bananabot.settings.config import Endpoint, config

# Text-to-image families, for telling a diffusion checkpoint from an LLM in a
# catalog that doesn't say which is which. Kept in step with the families
# Unsloth keys its own sampler defaults off, plus the Stable Diffusion names
# it can load but has no default entry for, and the hosted APIs' own.
_IMAGE_FAMILIES = (
    "flux.1", "flux.2", "flux-1", "flux-2", "z-image", "qwen-image",
    "stable-diffusion", "sdxl", "sd3", "sd-3", "playground-v", "kandinsky",
    "dall-e", "gpt-image", "imagen",
)


def looks_like_image_model(model_id: str) -> bool:
    return any(family in model_id.lower() for family in _IMAGE_FAMILIES)


class OpenAIImageBackend(NamedModelBackend):
    """`POST /v1/images/generations`, part of the OpenAI spec, so OpenAI
    itself and every local server that implements it. Nothing to load: the
    model is a name sent with each request."""

    # Name the model in each request. Off where the server's own slot decides.
    sends_model = True

    def __init__(self, endpoint: Endpoint, model: Optional[str] = None, *, shares_chat: bool = False) -> None:
        super().__init__(endpoint, model)
        self.shares_chat = shares_chat

    async def list_available(self, client: ChatClient = None) -> list[str]:
        # Unlabelled, beside an LLM catalog, only what is named like a
        # diffusion model; a dedicated image server has nothing else to
        # confuse it with.
        matches = looks_like_image_model if self.shares_chat else (lambda _mid: True)
        return server_api.ids_of("image", await server_api.catalog(self.endpoint), matches)

    async def load(self, model: str, client: ChatClient = None) -> None:
        """Nothing to load: the model is a name sent with each request. Only
        refuse one the server says isn't an image model."""
        await server_api.refuse_other_kinds(self.endpoint, "image", model)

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

        from bananabot.engines.openai_engine import _error_detail

        async with httpx.AsyncClient(
            # Diffusion is slow, and slower still on the first call after a
            # load: the admin-set image timeout, not the web-fetch one.
            timeout=httpx.Timeout(float(config.image_timeout_seconds), connect=10.0),
            headers=server_api.auth(self.endpoint),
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
