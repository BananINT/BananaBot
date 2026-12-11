"""
model_kinds.py — what a provider says each of its models is for.

A catalog is not all one kind of model. Unsloth lists its diffusion and
speech models beside its LLMs, OmniRoute its embedding, image and audio
routes beside its chat ones, and picking one for the wrong target fails
only once it's sent: a FLUX checkpoint handed to an LLM loader, an LLM to
the diffusion loader. Several servers say what each entry is, each in its
own shape; this reads all of them, so every target lists (and accepts) only
what its provider says it can serve.

  Unsloth            `task`: text-to-image, automatic-speech-recognition, …
  OmniRoute          `type` (+ `subtype` for audio): embedding, image, music, …
  LM Studio /api/v0  `type`: llm, vlm, embeddings
  OpenRouter-style   `architecture.output_modalities`: ["image", "text"]
  Ollama /api/show   `capabilities`: completion, embedding (fetched per model
                     by model_backends and kept as `ollama_capabilities`)

An entry none of these cover is left unknown, and so is a catalog where no
entry states anything: the caller falls back to its name hints there.

Also here: which kinds an engine family can serve at all (`can_serve`),
because a hosted API with no embeddings or audio endpoints shouldn't be
offered for them in the first place.
"""
from __future__ import annotations

from typing import Any, Optional

# A kind no target serves (video, rerank…): stated, just not ours.
OTHER = "other"

_TASKS = {
    "text-to-image": "image",
    "automatic-speech-recognition": "transcription",
    "text-to-speech": "speech",
    # Hugging Face's word for MusicGen, Stable Audio and ACE-Step alike.
    "text-to-audio": "music",
}
_TYPES = {
    "embedding": "embedding",
    "embeddings": "embedding",
    "image": "image",
    "music": "music",
    "llm": "chat",
    "vlm": "chat",
}
_AUDIO_SUBTYPES = {"transcription": "transcription", "speech": "speech"}
_OUTPUT_MODALITIES = {"text": "chat", "image": "image"}
# Only Ollama's words: elsewhere a `capabilities` list describes inputs
# (llama.cpp's "multimodal"), which says nothing about the kind.
_CAPABILITIES = {"completion": "chat", "embedding": "embedding"}

# Engine families that can't serve every kind. Any family not listed can:
# a generic OpenAI-compatible server may implement any of the endpoints.
_SERVES: dict[str, frozenset[str]] = {
    "anthropic": frozenset({"chat"}),
    "lms": frozenset({"chat", "embedding"}),
    "groq": frozenset({"chat", "transcription", "speech"}),
    "gemini": frozenset({"chat", "image", "embedding"}),
}


def can_serve(engine: Optional[str], kind: str) -> bool:
    """Whether an engine family has an endpoint for this kind of model."""
    serves = _SERVES.get((engine or "openai").lower())
    return serves is None or kind in serves


def model_kinds(entry: dict[str, Any]) -> Optional[frozenset[str]]:
    """The kinds a catalog entry says it is, or None when it says nothing.

    A set because one model can be two things: an OpenRouter model that
    outputs both text and images is a chat model and an image model.
    """
    task = entry.get("task")
    if isinstance(task, str) and task:
        return frozenset({_TASKS.get(task.lower(), OTHER)})

    kind_type = entry.get("type")
    if isinstance(kind_type, str) and kind_type and kind_type.lower() != "model":
        kind_type = kind_type.lower()
        if kind_type == "audio":
            # No subtype: OmniRoute's word for a model that does both.
            subtype = str(entry.get("subtype") or "").lower()
            if not subtype:
                return frozenset(_AUDIO_SUBTYPES.values())
            return frozenset({_AUDIO_SUBTYPES.get(subtype, OTHER)})
        return frozenset({_TYPES.get(kind_type, OTHER)})

    for place in (entry, entry.get("architecture")):
        outputs = place.get("output_modalities") if isinstance(place, dict) else None
        if isinstance(outputs, list) and outputs:
            return frozenset(_OUTPUT_MODALITIES.get(str(o).lower(), OTHER) for o in outputs)

    capabilities = entry.get("ollama_capabilities")
    if isinstance(capabilities, list):
        found = {_CAPABILITIES[c] for c in map(str, capabilities) if c in _CAPABILITIES}
        if found:
            return frozenset(found)
    return None


def states_kinds(entries: list[dict[str, Any]]) -> bool:
    """Whether the server reports kinds at all. Then an entry that states
    nothing is a plain chat model, the way Unsloth and OmniRoute tag only
    their non-chat rows."""
    return any(model_kinds(e) is not None for e in entries)


def is_kind(entry: dict[str, Any], kind: str, *, reported: bool) -> bool:
    """Whether `entry` serves `kind`, in a catalog that does (`reported`)
    report kinds. Only meaningful when it does."""
    kinds = model_kinds(entry)
    if kinds is None:
        return reported and kind == "chat"
    return kind in kinds


def chat_ids(entries: list[dict[str, Any]]) -> list[str]:
    """The ids a chat target may list: every entry, less those that state
    another kind and not chat."""
    reported = states_kinds(entries)
    return [
        mid for e in entries
        if (mid := e.get("id")) and (not reported or is_kind(e, "chat", reported=True))
    ]
