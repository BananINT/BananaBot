"""
tests/test_provider_manager.py — Unit tests for the Provider Manager.
"""
from __future__ import annotations

import pytest

from bananabot.provider_manager import (
    BUILTIN_PROVIDERS,
    delete_custom_provider,
    get_provider,
    list_providers,
    save_custom_provider,
)


def test_builtin_providers_loaded() -> None:
    """Core built-in providers are present and marked is_builtin=True."""
    assert "omniroute" in BUILTIN_PROVIDERS
    assert "openai" in BUILTIN_PROVIDERS
    assert "anthropic" in BUILTIN_PROVIDERS
    assert "gemini" in BUILTIN_PROVIDERS
    assert "llamacpp" in BUILTIN_PROVIDERS

    # Legacy aliases resolve
    assert get_provider("omniroute_local") is not None
    assert get_provider("omnirouter") is None
    assert get_provider("anthropic_cloud") is not None

    # Default hosts use container networking
    assert BUILTIN_PROVIDERS["omniroute"].host == "omniroute:20128"
    assert "9router" not in BUILTIN_PROVIDERS
    assert BUILTIN_PROVIDERS["llamacpp"].host == "llamacpp:8080"

    for p in BUILTIN_PROVIDERS.values():
        assert p.is_builtin is True
        assert p.id
        assert p.name
        assert p.engine
        assert p.host


def test_list_providers_includes_builtins() -> None:
    """list_providers includes all built-in providers."""
    providers = list_providers()
    ids = {p.id for p in providers}
    for b_id in BUILTIN_PROVIDERS:
        assert b_id in ids


def test_save_and_retrieve_custom_provider(tmp_path, monkeypatch) -> None:
    """Saving a custom provider persists it and makes it retrievable."""
    custom = save_custom_provider(
        id="runpod_fast",
        name="RunPod vLLM",
        engine="openai",
        host="my-pod.runpod.io:8000",
        scheme="https",
        api_key="secret-token",
        default_model="meta-llama/Llama-3-70B-Instruct",
        icon="🚀",
    )
    assert custom.id == "runpod_fast"
    assert custom.name == "RunPod vLLM"
    assert custom.engine == "openai"
    assert custom.host == "my-pod.runpod.io:8000"
    assert custom.scheme == "https"
    assert custom.api_key == "secret-token"
    assert custom.default_model == "meta-llama/Llama-3-70B-Instruct"
    assert custom.icon == "🚀"
    assert custom.is_builtin is False

    retrieved = get_provider("runpod_fast")
    assert retrieved is not None
    assert retrieved.name == "RunPod vLLM"

    all_p = list_providers()
    assert any(p.id == "runpod_fast" for p in all_p)


def test_delete_custom_provider() -> None:
    """Deleting a custom provider removes it from the list (targets bound to
    it are rebound by model_targets — see test_model_targets)."""
    save_custom_provider(
        id="temp_provider",
        name="Temporary Provider",
        engine="openai",
        host="localhost:9999",
    )
    assert any(p.id == "temp_provider" for p in list_providers())

    delete_custom_provider("temp_provider")
    assert get_provider("temp_provider") is None
    assert all(p.id != "temp_provider" for p in list_providers())


def test_cannot_delete_or_override_builtin() -> None:
    """Built-in providers cannot be deleted or overwritten with custom IDs."""
    with pytest.raises(ValueError, match="Cannot delete built-in provider"):
        delete_custom_provider("omniroute_local")

    with pytest.raises(ValueError, match="built-in provider"):
        save_custom_provider(
            id="omniroute_local",
            name="Imposter",
            engine="openai",
            host="localhost:1234",
        )


def test_empty_slug_validation() -> None:
    """Saving with an empty or invalid slug raises ValueError."""
    with pytest.raises(ValueError, match="Enter an ID"):
        save_custom_provider(id="", name="Invalid", engine="openai", host="localhost:1234")

    with pytest.raises(ValueError, match="Enter an ID"):
        save_custom_provider(id="---", name="Invalid", engine="openai", host="localhost:1234")


@pytest.mark.parametrize("host", ["not a url", "", "http://", "ftp://x", "http://h:port", "http://a b:1"])
def test_an_address_that_cannot_work_is_refused_and_names_its_field(host):
    from bananabot.field_error import FieldError

    with pytest.raises(FieldError) as error:
        save_custom_provider(id="box", name="Box", engine="openai", host=host)
    assert error.value.field == "host" and get_provider("box") is None


@pytest.mark.parametrize("host", ["localhost:1234", "http://my_box:8080", "https://api.x.io/v1", "http://[::1]:1", "10.0.0.5"])
def test_usual_addresses_are_accepted(host):
    assert save_custom_provider(id="box", name="Box", engine="openai", host=host)
