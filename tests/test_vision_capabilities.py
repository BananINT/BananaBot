"""
Vision capability: read from what backends report, learned from refusals,
never guessed from a model's name.
"""
from __future__ import annotations

import os
os.environ.setdefault("DISCORD_TOKEN", "x")
os.environ.setdefault("ADMIN_USER_ID", "1")

from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest
from openai import APIStatusError, BadRequestError

from bananabot import model_state
from bananabot.context import ChatMessage, ImageSegment, TextSegment
from bananabot.engines import GenerationRequest, StreamAccumulator
from bananabot.engines import openai_engine
from bananabot.engines.openai_engine import (
    OpenAIEngine,
    _Payload,
    _probe_server_vision,
    _vision_from_entry,
    discover_openai_model_vision,
)

# A 4×4 red PNG, so prepare_image accepts it.
PNG = "iVBORw0KGgoAAAANSUhEUgAAAAQAAAAECAIAAAAmkwkpAAAAEElEQVR4nGP8z4AATAxEcQAz0QEHOoQ+uAAAAABJRU5ErkJggg=="


@pytest.fixture(autouse=True)
def _clean_state():
    model_state.set_model_vision({})
    yield
    model_state.set_model_vision({})


@pytest.mark.parametrize("entry, expected", [
    ({"architecture": {"input_modalities": ["text", "image"]}}, True),
    ({"architecture": {"input_modalities": ["text"]}}, False),
    ({"architecture": {"modality": "text+image->text"}}, True),
    ({"architecture": {"modality": "text->text"}}, False),
    ({"capabilities": ["completion", "multimodal"]}, True),
    ({"capabilities": ["completion", "tools"]}, False),
    ({"capabilities": {"vision": True}}, True),
    ({"supports_vision": False}, False),
    ({"model_info": {"supports_vision": True}}, True),
    ({"input_modalities": ["image", "text"]}, True),
    ({"id": "qwen2.5-vl-7b", "object": "model"}, None),
])
def test_vision_from_entry(entry, expected):
    assert _vision_from_entry(entry) is expected


def test_name_alone_proves_nothing():
    assert _vision_from_entry({"id": "llava-gemma-3-vision"}) is None
    assert not hasattr(openai_engine, "_looks_like_vision")


def _patched_http(monkeypatch, handler):
    real = httpx.AsyncClient

    def factory(*args, **kwargs):
        return real(*args, transport=httpx.MockTransport(handler), **kwargs)

    monkeypatch.setattr(httpx, "AsyncClient", factory)


async def test_probe_llama_cpp_props_single_model(monkeypatch):
    seen = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request.url.path)
        if request.url.path == "/props":
            return httpx.Response(200, json={"modalities": {"vision": True, "audio": False}})
        return httpx.Response(404)

    _patched_http(monkeypatch, handler)
    found = await _probe_server_vision("http://llama:8080/v1/", None, ["my-finetune.gguf"], 1)
    assert found == {"my-finetune.gguf": True}
    assert seen == ["/props"]


async def test_probe_ollama_show_and_gives_up_on_foreign_server(monkeypatch):
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/show":
            import json
            model = json.loads(request.content)["model"]
            caps = ["completion", "vision"] if model == "llava:latest" else ["completion"]
            return httpx.Response(200, json={"capabilities": caps})
        return httpx.Response(404, text="not found")

    _patched_http(monkeypatch, handler)
    found = await _probe_server_vision(
        "http://ollama:11434/v1", None, ["llava:latest", "llama3:8b"], 2
    )
    assert found == {"llava:latest": True, "llama3:8b": False}


async def test_probe_stops_after_first_unrecognised_answer(monkeypatch):
    calls = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request.url.path)
        return httpx.Response(404, text="nope")

    _patched_http(monkeypatch, handler)
    found = await _probe_server_vision("https://api.example/v1", "k", ["a", "b", "c"], 3)
    assert found == {}
    assert calls == ["/props", "/api/show"]


async def test_discover_merges_metadata_then_probes(monkeypatch):
    entries = [
        {"id": "listed", "capabilities": ["multimodal"]},
        {"id": "unlisted"},
    ]
    client = MagicMock()
    client.base_url = "http://server/v1/"
    client.api_key = "k"
    client.models.list = AsyncMock(return_value=MagicMock(data=[
        MagicMock(to_dict=MagicMock(return_value=e)) for e in entries
    ]))
    probe = AsyncMock(return_value={"unlisted": False})
    monkeypatch.setattr(openai_engine, "_probe_server_vision", probe)

    report = await discover_openai_model_vision(client)

    assert report == {"listed": True, "unlisted": False}
    probe.assert_awaited_once_with("http://server/v1/", "k", ["unlisted"], 2)


def test_model_state_precedence():
    model_state.set_model_vision({"sees": True, "blind": False})

    assert model_state.model_supports_vision("sees") is True
    assert model_state.model_supports_vision("blind") is False
    with patch("bananabot.engines.get_active_engine", return_value=OpenAIEngine()):
        assert model_state.model_supports_vision("never-reported") is True

    model_state.mark_text_only("sees")
    assert model_state.model_supports_vision("sees") is False
    assert model_state.get_vision_capable_models() == set()

    model_state.set_model_vision({"sees": True})
    assert model_state.model_supports_vision("sees") is True


def test_unknown_stays_on_ocr_without_a_fallback(monkeypatch):
    from bananabot.engines.lmstudio_engine import LMStudioEngine

    with patch("bananabot.engines.get_active_engine", return_value=LMStudioEngine()):
        assert model_state.model_supports_vision("never-reported") is False


def _image_request(client) -> GenerationRequest:
    message = ChatMessage(role="user", segments=[
        TextSegment("<M 1 Alice>look <IMAGE shot.png id=1>\n"),
        ImageSegment(PNG),
        TextSegment("</IMAGE></M>"),
    ])
    return GenerationRequest(
        client=client, system_prompt="System", messages=[message],
        username="Tester", model_id="renamed-model",
    )


def _refusal(status: int, text: str) -> APIStatusError:
    response = httpx.Response(status, request=httpx.Request("POST", "http://server/v1/chat"))
    cls = BadRequestError if status == 400 else APIStatusError
    return cls(text, response=response, body={"error": {"message": text}})


@pytest.mark.parametrize("status, text", [
    (500, "image input is not supported - hint: you may need to provide the mmproj"),
    (400, "renamed-model is not a multimodal model"),
    (400, "Invalid content type. image_url is only supported by certain models."),
])
async def test_image_refusal_resends_once_with_ocr_text(status, text):
    stream = object()
    client = MagicMock()
    client.chat.completions.create = AsyncMock(side_effect=[_refusal(status, text), stream])
    payload = _Payload(_image_request(client))
    acc = StreamAccumulator("renamed-model", None)
    acc.used_vision = True

    with patch("bananabot.attachments._ocr_text", return_value="SALE -50%"):
        result = await OpenAIEngine()._open_stream(acc, payload)

    assert result is stream
    assert client.chat.completions.create.await_count == 2
    resent = client.chat.completions.create.await_args_list[1].kwargs["messages"]
    assert resent[1]["content"] == "<M 1 Alice>look <IMAGE shot.png id=1>\nSALE -50%</IMAGE></M>"
    assert payload.has_images is False
    assert acc.used_vision is False
    assert model_state.known_vision("renamed-model") is False


async def test_unrelated_error_with_images_is_not_resent():
    error = _refusal(400, "context length exceeded")
    client = MagicMock()
    client.chat.completions.create = AsyncMock(side_effect=error)
    payload = _Payload(_image_request(client))

    with pytest.raises(BadRequestError):
        await OpenAIEngine()._open_stream(StreamAccumulator("renamed-model", None), payload)
    client.chat.completions.create.assert_awaited_once()
    assert model_state.known_vision("renamed-model") is None


async def test_image_refusal_twice_propagates():
    client = MagicMock()
    client.chat.completions.create = AsyncMock(side_effect=[
        _refusal(500, "image input is not supported"),
        _refusal(500, "image input is not supported"),
    ])
    payload = _Payload(_image_request(client))

    with patch("bananabot.attachments._ocr_text", return_value=""), pytest.raises(APIStatusError):
        await OpenAIEngine()._open_stream(StreamAccumulator("renamed-model", None), payload)
    assert client.chat.completions.create.await_count == 2
    resent = client.chat.completions.create.await_args_list[1].kwargs["messages"]
    assert "Image not shown" in resent[1]["content"]
