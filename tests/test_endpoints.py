"""
Tests for config.Endpoint and the three-endpoint fallback.

The rule is small and the consequences of getting it wrong are not: a
misresolved endpoint sends embeddings to a server with no embedding model, or
draws on the box that is busy answering. What's worth pinning is the identity
case — an unset secondary must resolve to the *same object* as chat, because
code asks `config.images == config.chat` to decide whether it's talking to a
dedicated server.
"""
from __future__ import annotations

import os

import pytest

# config.py exits the process on a missing variable, and it's imported
# transitively by nearly everything. Satisfy it before the first import.
os.environ.setdefault("DISCORD_TOKEN", "x")
os.environ.setdefault("ADMIN_USER_ID", "1")

from bananabot.config import Endpoint, _endpoint, _split_scheme, load_config  # noqa: E402


@pytest.fixture
def env(monkeypatch):
    """A clean slate for every endpoint variable this module touches."""
    for prefix in ("INFERENCE", "EMBEDDING", "IMAGE"):
        for suffix in ("ENGINE", "HOST", "API_KEY"):
            monkeypatch.delenv(f"{prefix}_{suffix}", raising=False)
    return monkeypatch


def test_urls(env) -> None:
    endpoint = Endpoint(engine="openai", host="localhost:1234", scheme="http", api_key="k")
    assert endpoint.root_url == "http://localhost:1234"
    assert endpoint.base_url == "http://localhost:1234/v1"


def test_engine_choice_does_not_change_the_default_host(env) -> None:
    """One default for every engine — picking "anthropic" or "gemini" with no
    HOST set still resolves to the local placeholder, not a special-cased
    real API host. Reaching the real API requires setting INFERENCE_HOST."""
    env.setenv("INFERENCE_ENGINE", "anthropic")
    endpoint = _endpoint("INFERENCE")
    assert endpoint.host == "localhost:1234"
    assert endpoint.scheme == "http"


def test_primary_defaults_to_a_local_server(env) -> None:
    endpoint = _endpoint("INFERENCE")
    assert endpoint.engine == "openai"
    assert endpoint.base_url == "http://localhost:1234/v1"


def test_unset_secondary_is_the_chat_endpoint_itself(env) -> None:
    """Identity, not equality. `config.images == config.chat` is how the code
    decides there is no dedicated image server, and a copy that merely looked
    the same would work until someone compared field by field."""
    chat = _endpoint("INFERENCE")
    assert _endpoint("IMAGE", chat) is chat


def test_a_host_alone_is_enough_to_split_a_backend(env) -> None:
    """The point of the fallback: a second box usually differs only in
    address, so scheme, key and engine carry over — an unscheme'd HOST keeps
    the fallback's scheme rather than reverting to a default."""
    env.setenv("INFERENCE_HOST", "https://chat-box:1234")
    env.setenv("INFERENCE_API_KEY", "shared-key")
    env.setenv("INFERENCE_ENGINE", "unsloth")
    env.setenv("IMAGE_HOST", "192.168.1.50:1234")

    chat = _endpoint("INFERENCE")
    images = _endpoint("IMAGE", chat)

    assert images != chat
    assert images.host == "192.168.1.50:1234"
    assert images.scheme == "https"
    assert images.api_key == "shared-key"
    assert images.engine == "unsloth"


def test_a_split_backend_can_override_everything(env) -> None:
    env.setenv("INFERENCE_ENGINE", "anthropic")
    env.setenv("IMAGE_HOST", "http://gpu-box:7000")
    env.setenv("IMAGE_API_KEY", "sk-unsloth-abc")
    env.setenv("IMAGE_ENGINE", "unsloth")

    images = _endpoint("IMAGE", _endpoint("INFERENCE"))

    assert images == Endpoint(
        engine="unsloth", host="gpu-box:7000", scheme="http", api_key="sk-unsloth-abc"
    )


def test_split_scheme() -> None:
    assert _split_scheme("https://api.anthropic.com", "http") == ("https", "api.anthropic.com")
    assert _split_scheme("localhost:1234", "http") == ("http", "localhost:1234")


def test_the_three_endpoints_resolve_independently(env) -> None:
    env.setenv("INFERENCE_ENGINE", "unsloth")
    env.setenv("INFERENCE_HOST", "localhost:1234")
    env.setenv("EMBEDDING_HOST", "localhost:5678")

    loaded = load_config()

    assert loaded.chat.host == "localhost:1234"
    assert loaded.embeddings.host == "localhost:5678"
    assert loaded.images is loaded.chat  # unset: draws where it chats
    assert loaded.embeddings != loaded.chat


def test_no_model_name_is_configurable(env) -> None:
    """VISION_MODELS and IMAGE_MODELS are gone: which model answers, draws or
    can see is the engine's business or /admin load's, never config's."""
    loaded = load_config()
    assert not hasattr(loaded, "vision_models")
    assert not hasattr(loaded, "image_models")
