from __future__ import annotations

from typing import Any, Optional

from bananabot.interfaces.engine import ChatClient
from bananabot.log import get_logger
from bananabot.models import server_api
from bananabot.models.image_backend import OpenAIImageBackend, looks_like_image_model

log = get_logger(__name__)

# Loading a large checkpoint can take minutes (download, mmap, GPU offload).
LOAD_TIMEOUT_SECONDS = 900.0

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

    async def list_loaded(self, client: ChatClient = None) -> list[str]:
        try:
            status = await server_api.request(self.endpoint, "GET", f"{self._studio}/status")
        except Exception as exc:
            log.debug(f"Could not read the Unsloth image slot: {exc}")
            return []
        if not (status or {}).get("loaded"):
            return []
        repo = (status or {}).get("repo_id")
        return [repo] if repo else []

    async def load(self, model: str, client: ChatClient = None) -> None:
        entry = await self._image_entry(model)
        body: dict[str, Any] = {"model_path": model}
        quant = entry.get("quant")
        if quant:
            # A GGUF checkpoint: without its file, the loader takes the repo
            # for a full diffusers pipeline, which it refuses for most repos.
            body["gguf_filename"] = await self._gguf_filename(model, str(quant))
            body["model_kind"] = "gguf"
        await server_api.request(
            self.endpoint, "POST", f"{self._studio}/load", json=body, timeout=LOAD_TIMEOUT_SECONDS,
        )
        log.info(f"Unsloth loaded image model '{model}'.")

    async def _image_entry(self, model: str) -> dict:
        """`model`'s catalog entry, if Unsloth lists it as an image model."""
        entries = await server_api.catalog(self.endpoint)
        images = server_api.ids_of("image", entries, looks_like_image_model, fallback=False)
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
        payload = await server_api.request(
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

    async def unload(self, model: str, client: ChatClient = None) -> Optional[str]:
        await server_api.request(self.endpoint, "POST", f"{self._studio}/unload")
        return None
