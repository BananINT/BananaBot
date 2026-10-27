"""
provider_manager.py — Central registry and manager for BananaBot providers.

A Provider is a complete endpoint configuration:
  - id: unique slug (e.g. 'omniroute_local', 'ollama_local')
  - name: friendly display name
  - icon: visual emoji
  - engine: engine driver ('omniroute', 'openai', 'anthropic', 'gemini', 'unsloth', 'g4f', 'llamacpp')
  - host: hostname with port or base URL
  - scheme: 'http' or 'https'
  - api_key: token/key
  - default_model: optional default route/model
  - is_builtin: whether it is a core built-in template

Managed directly via /admin panel (Providers tab) and persisted in data/config.json.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Optional

from bananabot.config import _split_scheme
from bananabot.log import get_logger
from bananabot.persisted_state import load_dict, save_dict

log = get_logger(__name__)

_CUSTOM_PROVIDERS_KEY = "custom_providers"
_ACTIVE_PROVIDERS_KEY = "active_providers"


@dataclass
class Provider:
    id: str
    name: str
    icon: str
    engine: str
    host: str
    scheme: str = "http"
    api_key: str = ""
    default_model: Optional[str] = None
    is_builtin: bool = False

    @property
    def display_label(self) -> str:
        return f"{self.icon} {self.name}"

    @property
    def root_url(self) -> str:
        return f"{self.scheme}://{self.host}"

    @property
    def base_url(self) -> str:
        return f"{self.root_url}/v1"

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "name": self.name,
            "icon": self.icon,
            "engine": self.engine,
            "host": self.host,
            "scheme": self.scheme,
            "api_key": self.api_key,
            "default_model": self.default_model,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any], is_builtin: bool = False) -> Provider:
        scheme, host = _split_scheme(data.get("host", "localhost:1234"), data.get("scheme", "http"))
        return cls(
            id=data["id"],
            name=data.get("name", data["id"]),
            icon=data.get("icon", "🔌"),
            engine=data.get("engine", "openai").lower(),
            host=host,
            scheme=scheme,
            api_key=data.get("api_key", ""),
            default_model=data.get("default_model"),
            is_builtin=is_builtin,
        )


# ── Built-in Providers ────────────────────────────────────────────────────────

BUILTIN_PROVIDERS: dict[str, Provider] = {
    "omniroute": Provider(
        id="omniroute",
        name="OmniRoute Gateway (:20128)",
        icon="🔀",
        engine="omniroute",
        host="omniroute:20128",
        scheme="http",
        api_key="omniroute",
        default_model=None,
        is_builtin=True,
    ),
    "9router": Provider(
        id="9router",
        name="9Router Gateway (:20128)",
        icon="🔀",
        engine="ninerouter",
        host="9router:20128",
        scheme="http",
        api_key="9router",
        default_model=None,
        is_builtin=True,
    ),
    "openai": Provider(
        id="openai",
        name="OpenAI API",
        icon="🤖",
        engine="openai",
        host="api.openai.com",
        scheme="https",
        api_key="",
        default_model="gpt-4o",
        is_builtin=True,
    ),
    "anthropic": Provider(
        id="anthropic",
        name="Anthropic Claude API",
        icon="⚡",
        engine="anthropic",
        host="api.anthropic.com",
        scheme="https",
        api_key="",
        default_model="claude-3-7-sonnet-20250219",
        is_builtin=True,
    ),
    "gemini": Provider(
        id="gemini",
        name="Google Gemini API",
        icon="✨",
        engine="gemini",
        host="generativelanguage.googleapis.com",
        scheme="https",
        api_key="",
        default_model="gemini-2.5-flash",
        is_builtin=True,
    ),
    "llamacpp": Provider(
        id="llamacpp",
        name="Llama.cpp (:8080)",
        icon="🧠",
        engine="openai",
        host="llamacpp:8080",
        scheme="http",
        api_key="none",
        default_model=None,
        is_builtin=True,
    ),
}

LEGACY_PROVIDER_ALIASES: dict[str, str] = {
    "omniroute_local": "omniroute",
    "omnirouter": "omniroute",
    "lms_local": "openai",
    "ollama_local": "llamacpp",
    "anthropic_cloud": "anthropic",
    "llamacpp_local": "llamacpp",
}

DEFAULT_CHAT_PROVIDER_ID = "omniroute"


# ── Registry Operations ───────────────────────────────────────────────────────

def list_providers() -> list[Provider]:
    """Return all built-in and user-defined custom providers."""
    providers: list[Provider] = list(BUILTIN_PROVIDERS.values())
    custom = load_dict(_CUSTOM_PROVIDERS_KEY)
    for p_id, p_data in custom.items():
        if isinstance(p_data, dict):
            p_data_copy = dict(p_data)
            p_data_copy["id"] = p_id
            providers.append(Provider.from_dict(p_data_copy, is_builtin=False))
    return sorted(providers, key=lambda p: (not p.is_builtin, p.name.lower()))


def get_provider(provider_id: str) -> Optional[Provider]:
    """Retrieve a provider by ID (built-in, alias, or custom)."""
    if provider_id in BUILTIN_PROVIDERS:
        return BUILTIN_PROVIDERS[provider_id]
    if provider_id in LEGACY_PROVIDER_ALIASES:
        return BUILTIN_PROVIDERS[LEGACY_PROVIDER_ALIASES[provider_id]]
    custom = load_dict(_CUSTOM_PROVIDERS_KEY)
    p_data = custom.get(provider_id)
    if isinstance(p_data, dict):
        p_data_copy = dict(p_data)
        p_data_copy["id"] = provider_id
        return Provider.from_dict(p_data_copy, is_builtin=False)
    return None


def save_custom_provider(
    id: str,
    name: str,
    engine: str,
    host: str,
    scheme: str = "http",
    api_key: str = "",
    default_model: str | None = None,
    icon: str = "🔌",
) -> Provider:
    """Save or update a custom provider in data/config.json."""
    clean_id = re.sub(r"[^a-zA-Z0-9_\-]", "_", id.lower().strip()).strip("_-")
    if not clean_id:
        raise ValueError("Provider ID cannot be empty.")
    if clean_id in BUILTIN_PROVIDERS or clean_id in LEGACY_PROVIDER_ALIASES:
        raise ValueError(f"'{clean_id}' is a reserved built-in provider ID.")

    clean_scheme, clean_host = _split_scheme(host.strip(), scheme)

    provider = Provider(
        id=clean_id,
        name=name.strip() or clean_id,
        icon=icon.strip() or "🔌",
        engine=engine.strip().lower(),
        host=clean_host,
        scheme=clean_scheme,
        api_key=api_key.strip(),
        default_model=default_model.strip() if default_model else None,
        is_builtin=False,
    )

    custom = load_dict(_CUSTOM_PROVIDERS_KEY)
    custom[clean_id] = provider.to_dict()
    save_dict(_CUSTOM_PROVIDERS_KEY, custom)
    log.info(f"Saved custom provider '{provider.name}' (`{clean_id}`)")
    return provider


def delete_custom_provider(provider_id: str) -> None:
    """Delete a custom provider and clear any active references."""
    if provider_id in BUILTIN_PROVIDERS or provider_id in LEGACY_PROVIDER_ALIASES:
        raise ValueError(f"Cannot delete built-in provider '{provider_id}'.")

    custom = load_dict(_CUSTOM_PROVIDERS_KEY)
    if provider_id in custom:
        del custom[provider_id]
        save_dict(_CUSTOM_PROVIDERS_KEY, custom)
        log.info(f"Deleted custom provider `{provider_id}`")

    # Clear from active assignments if pointed to
    active = load_dict(_ACTIVE_PROVIDERS_KEY)
    changed = False
    for target, active_id in list(active.items()):
        if active_id == provider_id:
            active[target] = DEFAULT_CHAT_PROVIDER_ID
            changed = True
    if changed:
        save_dict(_ACTIVE_PROVIDERS_KEY, active)


def get_active_provider_for_target(target: str = "chat") -> Provider:
    """Resolve the currently assigned provider for a target."""
    active = load_dict(_ACTIVE_PROVIDERS_KEY)
    p_id = active.get(target)
    if p_id:
        p = get_provider(p_id)
        if p:
            return p
    return BUILTIN_PROVIDERS.get(DEFAULT_CHAT_PROVIDER_ID, next(iter(BUILTIN_PROVIDERS.values())))


def set_active_provider_for_target(target: str, provider_id: str) -> None:
    """Record the active provider for a target in config.json."""
    active = load_dict(_ACTIVE_PROVIDERS_KEY)
    active[target] = provider_id
    save_dict(_ACTIVE_PROVIDERS_KEY, active)
