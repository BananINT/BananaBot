from __future__ import annotations

import base64
from typing import Any, Optional

from bananabot.models import server_api
from bananabot.models.catalog_backend import CatalogBackend
from bananabot.settings.config import Endpoint, config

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
            headers=server_api.auth(self.endpoint),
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
