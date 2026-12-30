"""
Tests for model_kinds and model_backends — every target lists, and accepts,
only what its provider says it can serve.

The bug behind them: Unsloth listed an LLM GGUF beside its diffusion models,
the image slot offered it (no name matched, so it offered everything), and
the diffusion loader answered `400 Bad Request` — with only a bare repo id
to go on, even a real image GGUF would have been refused the same way.

Each provider says what a model is in its own shape; the catalogs below are
trimmed copies of what each one answers. No network: `server_api.request` is patched.
"""
from __future__ import annotations

from unittest.mock import patch

import httpx
import pytest

from bananabot.settings.config import Endpoint
from bananabot.engines.openai_engine import list_openai_models
from bananabot.engines.unsloth_engine import UnslothEngine
from bananabot.models.model_backends import (
    CatalogBackend,
    OpenAIImageBackend,
    UnslothImageBackend,
    backend_for,
)
from bananabot.models import server_api
from bananabot.models.model_kinds import OTHER, can_serve, chat_ids, model_kinds

UNSLOTH_CATALOG = [
    {"id": "unsloth/Qwen3-8B-GGUF", "loaded": True, "quant": "Q4_K_M"},
    {"id": "unsloth/MOSS-Image-SFT-GGUF", "loaded": False, "quant": "Q8_0"},
    {"id": "unsloth/FLUX.1-schnell-GGUF", "task": "text-to-image", "loaded": False, "quant": "Q4_K_S"},
    {"id": "black-forest-labs/FLUX.1-dev", "task": "text-to-image", "loaded": False},
    {"id": "openai/whisper-large-v3", "task": "automatic-speech-recognition", "loaded": False},
    {"id": "Wan-AI/Wan2.2-T2V", "task": "text-to-video", "loaded": False},
]

OMNIROUTE_CATALOG = [
    {"id": "openai/gpt-4o", "owned_by": "openai"},
    {"id": "openai/text-embedding-3-small", "type": "embedding"},
    {"id": "openai/gpt-image-1", "type": "image", "output_modalities": ["image"]},
    {"id": "openai/whisper-1", "type": "audio", "subtype": "transcription"},
    {"id": "openai/tts-1", "type": "audio", "subtype": "speech"},
    {"id": "cohere/rerank-v3", "type": "rerank"},
]


def _fake_catalog(catalog, calls=None, responses=None):
    """A `server_api.request` that answers `/models` with `catalog`, records every call,
    and answers anything in `responses` (keyed by URL suffix) from there."""
    responses = responses or {}

    async def fake(endpoint, method, url, **kwargs):
        if calls is not None:
            calls.append((method, url, kwargs.get("json"), kwargs.get("params")))
        for suffix, answer in responses.items():
            if url.endswith(suffix):
                if isinstance(answer, Exception):
                    raise answer
                return answer(kwargs) if callable(answer) else answer
        if url.endswith("/models"):
            return {"data": catalog}
        return {}

    return patch("bananabot.models.server_api.request", fake)


# ── What an entry says it is ──────────────────────────────────────────────────

@pytest.mark.parametrize("entry, kinds", [
    ({"id": "a", "task": "text-to-image"}, {"image"}),
    ({"id": "a", "task": "automatic-speech-recognition"}, {"transcription"}),
    ({"id": "a", "task": "text-to-speech"}, {"speech"}),
    ({"id": "a", "task": "text-to-video"}, {OTHER}),
    ({"id": "a", "type": "embedding"}, {"embedding"}),
    ({"id": "a", "type": "audio", "subtype": "speech"}, {"speech"}),
    ({"id": "a", "type": "audio"}, {"transcription", "speech"}),
    ({"id": "a", "type": "rerank"}, {OTHER}),
    ({"id": "a", "type": "embeddings"}, {"embedding"}),  # LM Studio
    ({"id": "a", "type": "vlm"}, {"chat"}),
    ({"id": "a", "architecture": {"output_modalities": ["image", "text"]}}, {"image", "chat"}),
    ({"id": "a", "architecture": {"output_modalities": ["text"]}}, {"chat"}),
    ({"id": "a", "ollama_capabilities": ["embedding"]}, {"embedding"}),
    ({"id": "a", "ollama_capabilities": ["completion", "vision", "tools"]}, {"chat"}),
])
def test_model_kinds_reads_every_provider_shape(entry, kinds) -> None:
    assert model_kinds(entry) == frozenset(kinds)


@pytest.mark.parametrize("entry", [
    {"id": "gpt-4o", "object": "model", "owned_by": "openai"},
    {"id": "m", "type": "model"},
    # llama.cpp's `capabilities` describe inputs, not what the model is for
    {"id": "m", "capabilities": ["completion", "multimodal"]},
])
def test_an_entry_that_says_nothing_is_unknown(entry) -> None:
    assert model_kinds(entry) is None


def test_chat_ids_drop_only_stated_non_chat_rows() -> None:
    assert chat_ids(UNSLOTH_CATALOG) == ["unsloth/Qwen3-8B-GGUF", "unsloth/MOSS-Image-SFT-GGUF"]
    assert chat_ids(OMNIROUTE_CATALOG) == ["openai/gpt-4o"]
    plain = [{"id": "gpt-4o"}, {"id": "dall-e-3"}]
    assert chat_ids(plain) == ["gpt-4o", "dall-e-3"]  # says nothing: listed whole


# ── What a family can serve ───────────────────────────────────────────────────

def test_families_without_an_endpoint_get_no_backend() -> None:
    anthropic = Endpoint("anthropic", "api.anthropic.com", "https", "k")
    for kind in ("image", "embedding", "transcription", "speech"):
        assert not can_serve("anthropic", kind)
        assert backend_for(kind, anthropic, None) is None
    assert backend_for("image", Endpoint("groq", "api.groq.com", "https", "k"), None) is None
    assert backend_for("speech", Endpoint("lms", "localhost:1234", "http", ""), None) is None
    assert isinstance(backend_for("embedding", Endpoint("lms", "localhost:1234", "http", ""), None), CatalogBackend)
    assert isinstance(backend_for("image", Endpoint("vllm", "box:8000", "http", ""), None), OpenAIImageBackend)


# ── Each target lists its own kind ────────────────────────────────────────────

def _unsloth_image() -> UnslothImageBackend:
    return UnslothImageBackend(Endpoint("unsloth", "gpu-box:8888", "http", "k"), shares_chat=True)


async def test_unsloth_image_slot_lists_only_its_image_models() -> None:
    with _fake_catalog(UNSLOTH_CATALOG):
        assert await _unsloth_image().list_available() == [
            "unsloth/FLUX.1-schnell-GGUF", "black-forest-labs/FLUX.1-dev",
        ]


async def test_a_labelled_catalog_with_none_of_a_kind_lists_none() -> None:
    """Not the whole catalog as a fallback: the server said there are none."""
    catalog = [{"id": "unsloth/Qwen3-8B-GGUF"}, {"id": "openai/whisper-large-v3", "task": "automatic-speech-recognition"}]
    with _fake_catalog(catalog):
        assert await _unsloth_image().list_available() == []


async def test_an_unlabelled_catalog_keeps_the_name_hints() -> None:
    backend = OpenAIImageBackend(Endpoint("openai", "api.openai.com", "https", "k"), shares_chat=True)
    with _fake_catalog([{"id": "gpt-4o"}, {"id": "dall-e-3"}, {"id": "gpt-image-1"}]):
        assert await backend.list_available() == ["dall-e-3", "gpt-image-1"]
    with _fake_catalog([{"id": "gpt-4o"}]):
        assert await backend.list_available() == ["gpt-4o"]  # nothing named like one: everything


async def test_omniroute_targets_each_list_their_type() -> None:
    endpoint = Endpoint("omniroute", "omniroute:20128", "http", "k")
    expected = {
        "image": ["openai/gpt-image-1"],
        "embedding": ["openai/text-embedding-3-small"],
        "transcription": ["openai/whisper-1"],
        "speech": ["openai/tts-1"],
    }
    with _fake_catalog(OMNIROUTE_CATALOG):
        for kind, ids in expected.items():
            assert await backend_for(kind, endpoint, None, shares_chat=True).list_available() == ids


async def test_lm_studio_types_come_from_its_own_listing() -> None:
    calls: list = []
    v0 = {"data": [{"id": "qwen3-8b", "type": "llm"}, {"id": "nomic-embed-text-v1.5", "type": "embeddings"}]}
    backend = backend_for("embedding", Endpoint("lms", "localhost:1234", "http", ""), None)
    with _fake_catalog([], calls, {"/api/v0/models": v0}):
        assert await backend.list_available() == ["nomic-embed-text-v1.5"]
    assert calls[0][1] == "http://localhost:1234/api/v0/models"


async def test_ollama_capabilities_narrow_the_embedding_list() -> None:
    shows = {"llama3.1": ["completion", "tools"], "bge-m3": ["embedding"]}
    backend = backend_for("embedding", Endpoint("ollama", "localhost:11434", "http", ""), None)
    with _fake_catalog(
        [{"id": "llama3.1"}, {"id": "bge-m3"}], None,
        {"/api/show": lambda kwargs: {"capabilities": shows[kwargs["json"]["model"]]}},
    ):
        assert await backend.list_available() == ["bge-m3"]


async def test_a_server_that_is_not_ollama_costs_one_show() -> None:
    calls: list = []
    backend = backend_for("embedding", Endpoint("ollama", "box:11434", "http", ""), None)
    with _fake_catalog(
        [{"id": "a"}, {"id": "b-embed"}], calls, {"/api/show": RuntimeError("404")},
    ):
        assert await backend.list_available() == ["b-embed"]  # back to the hints
    assert sum(1 for c in calls if c[1].endswith("/api/show")) == 1


async def test_chat_lists_drop_media_rows() -> None:
    async def fake_catalog(self):
        return UNSLOTH_CATALOG

    with patch.object(UnslothEngine, "_catalog", fake_catalog):
        engine = UnslothEngine()
        assert await engine.list_available_models(None) == ["unsloth/Qwen3-8B-GGUF", "unsloth/MOSS-Image-SFT-GGUF"]
        assert await engine.list_loaded_models(None) == ["unsloth/Qwen3-8B-GGUF"]


async def test_openai_compatible_chat_list_drops_gateway_media_routes() -> None:
    class _Models:
        async def list(self):
            class _Page:
                data = [type("M", (), {"to_dict": lambda self, e=e: e})() for e in OMNIROUTE_CATALOG]
            return _Page()

    client = type("Client", (), {"models": _Models()})()
    assert await list_openai_models(client) == ["openai/gpt-4o"]


# ── Refused before anything is sent ───────────────────────────────────────────

async def test_a_model_of_another_kind_is_refused() -> None:
    endpoint = Endpoint("omniroute", "omniroute:20128", "http", "k")
    with _fake_catalog(OMNIROUTE_CATALOG):
        with pytest.raises(ValueError, match="isn't an image model.*a speech model"):
            await backend_for("image", endpoint, None).load("openai/tts-1")
        with pytest.raises(ValueError, match="isn't a transcription model.*a chat model"):
            await backend_for("transcription", endpoint, None).load("openai/gpt-4o")


async def test_unlisted_or_unlabelled_ids_pass_where_nothing_loads() -> None:
    endpoint = Endpoint("omniroute", "omniroute:20128", "http", "k")
    with _fake_catalog(OMNIROUTE_CATALOG):
        await backend_for("image", endpoint, None).load("combos/my-images")  # a router alias
    with _fake_catalog([{"id": "gpt-4o"}]):
        await backend_for("image", endpoint, None).load("gpt-4o")  # the server says nothing
    with _fake_catalog([], None, {"/models": RuntimeError("down")}):
        await backend_for("image", endpoint, None).load("dall-e-3")  # picking needs no server


async def test_unsloth_refuses_what_it_does_not_list_as_an_image_model() -> None:
    """The reported bug: an LLM GGUF never reaches the diffusion loader."""
    calls: list = []
    with _fake_catalog(UNSLOTH_CATALOG, calls):
        with pytest.raises(ValueError, match="isn't an image model on this Unsloth server.*FLUX.1-schnell"):
            await _unsloth_image().load("unsloth/MOSS-Image-SFT-GGUF")
    assert [c[0] for c in calls] == ["GET"]


# ── Unsloth's load request ────────────────────────────────────────────────────

async def test_unsloth_gguf_load_names_its_file() -> None:
    calls: list = []
    variants = {
        "default_variant": "Q4_K_M",
        "variants": [
            {"quant": "Q4_K_M", "filename": "flux1-schnell-Q4_K_M.gguf"},
            {"quant": "Q4_K_S", "filename": "flux1-schnell-Q4_K_S.gguf"},
        ],
    }
    with _fake_catalog(UNSLOTH_CATALOG, calls, {"/api/models/gguf-variants": variants}):
        await _unsloth_image().load("unsloth/FLUX.1-schnell-GGUF")
    lookup, load = calls[1], calls[2]
    assert lookup[1] == "http://gpu-box:8888/api/models/gguf-variants"
    assert lookup[3]["repo_id"] == "unsloth/FLUX.1-schnell-GGUF"
    assert load[1] == "http://gpu-box:8888/api/inference/images/load"
    assert load[2] == {
        "model_path": "unsloth/FLUX.1-schnell-GGUF",
        "gguf_filename": "flux1-schnell-Q4_K_S.gguf",
        "model_kind": "gguf",
    }


async def test_unsloth_pipeline_load_is_the_repo_alone() -> None:
    calls: list = []
    with _fake_catalog(UNSLOTH_CATALOG, calls):
        await _unsloth_image().load("black-forest-labs/FLUX.1-dev")
    assert calls[-1][2] == {"model_path": "black-forest-labs/FLUX.1-dev"}


async def test_a_refusal_reads_as_the_server_wrote_it(monkeypatch) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(400, json={"detail": "Pipeline loads are restricted to unsloth/* repos."})

    real_client = httpx.AsyncClient
    monkeypatch.setattr(
        httpx, "AsyncClient", lambda **kwargs: real_client(transport=httpx.MockTransport(handler), **kwargs)
    )
    endpoint = Endpoint("unsloth", "gpu-box:8888", "http", "k")
    with pytest.raises(RuntimeError, match=r"^Pipeline loads are restricted to unsloth/\* repos\.$"):
        await server_api.request(endpoint, "POST", "http://gpu-box:8888/api/inference/images/load", json={})
