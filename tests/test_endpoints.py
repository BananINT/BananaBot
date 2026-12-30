"""
Tests for config.Endpoint and the default endpoints.

`config.images == config.chat` is how the code decides there is no dedicated
image server, so by default they must be the same object.
"""
from __future__ import annotations

from bananabot.settings import config as config_module
from bananabot.settings.config import Endpoint, _split_scheme, load_config


def test_urls() -> None:
    endpoint = Endpoint(engine="openai", host="localhost:1234", scheme="http", api_key="k")
    assert endpoint.root_url == "http://localhost:1234"
    assert endpoint.base_url == "http://localhost:1234/v1"


def test_split_scheme() -> None:
    assert _split_scheme("https://api.anthropic.com", "http") == ("https", "api.anthropic.com")
    assert _split_scheme("localhost:1234", "http") == ("http", "localhost:1234")


def test_outside_docker_one_local_server_does_everything(monkeypatch) -> None:
    monkeypatch.setattr(config_module, "_is_container", lambda: False)
    loaded = load_config()
    assert loaded.chat.engine == "openai" and loaded.chat.base_url == "http://localhost:1234/v1"
    assert loaded.embeddings is loaded.chat and loaded.images is loaded.chat


def test_in_docker_the_stack_s_own_services_are_the_default(monkeypatch) -> None:
    monkeypatch.setattr(config_module, "_is_container", lambda: True)
    loaded = load_config()
    assert (loaded.chat.engine, loaded.chat.host) == ("omniroute", "omniroute:20128")
    assert loaded.embeddings.host == "llamacpp:8080"
    assert loaded.images is loaded.chat
