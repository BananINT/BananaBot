from __future__ import annotations

from typing import Optional

from bananabot.interfaces.engine import ChatClient
from bananabot.log import get_logger
from bananabot.models import server_api
from bananabot.models.named_model_backend import NamedModelBackend
from bananabot.settings.config import Endpoint

log = get_logger(__name__)

EMBEDDINGHINTS = ("embed",)
TRANSCRIPTIONHINTS = ("whisper", "transcri", "stt", "asr", "parakeet", "voxtral", "canary")
SPEECHHINTS = ("tts", "speech", "kokoro", "piper", "orpheus", "voice", "xtts", "chatterbox")
MUSICHINTS = ("music", "lyria", "suno", "udio", "stable-audio", "ace-step", "riffusion")
HINTS = {
    "embedding": EMBEDDINGHINTS,
    "transcription": TRANSCRIPTIONHINTS,
    "speech": SPEECHHINTS,
    "music": MUSICHINTS,
}


class CatalogBackend(NamedModelBackend):
    """A model that is only a name sent with each request: embeddings,
    transcription and speech. Nothing to load or free; the catalog is the
    server's, narrowed to this kind — by what the server says, else by the
    entries named like it."""

    def __init__(self, kind: str, endpoint: Endpoint, model: Optional[str], *, probe: bool = False) -> None:
        super().__init__(endpoint, model)
        self.kind = kind
        self.hints = HINTS[kind]
        self.probe = probe

    async def list_available(self, client: ChatClient = None) -> list[str]:
        return server_api.ids_of(
            self.kind, await server_api.catalog(self.endpoint), lambda mid: any(h in mid.lower() for h in self.hints)
        )

    async def load(self, model: str, client: ChatClient = None) -> None:
        """Refuse a model the server says is another kind. For embeddings,
        then one embedding, so a wrong name or a dead endpoint fails here,
        in front of the admin, rather than on the next query. The target
        has already pointed config at `model` when this runs."""
        await server_api.refuse_other_kinds(self.endpoint, self.kind, model)
        if not self.probe:
            return
        from bananabot.knowledge.rag import embed_text, embedding_status

        await embed_text("probe")
        stale = embedding_status().get("stale_chunks", 0)
        if stale:
            log.warning(
                f"🧠 Embedding model set to '{model}'. {stale} knowledge chunk(s) were "
                "embedded with a different model — run /knowledge reembed to backfill them."
            )
