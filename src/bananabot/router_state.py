"""
router_state.py — Manages dynamic provider/inference engine switching on the fly.

Allows an admin to configure providers, hosts, keys, and models for:
  - 💬 Chat & Reasoning (config.chat)
  - 🎨 Image Generation (config.images)
  - 🧠 Embeddings & Knowledge RAG (config.embeddings)
  - 🎧 Speech-to-text transcription (config.transcription)
  - 🗣️ Text-to-speech (config.speech)

All overrides and active models persist to `data/config.json` so they survive
process restarts while allowing clean reversion back to `.env` or Chat fallback.
"""
from __future__ import annotations

import os
from dataclasses import replace
from typing import Any, Optional
from urllib.parse import urlparse

import httpx

from bananabot.config import Endpoint, _split_scheme, config
from bananabot.engines import (
    _ENGINES,
    engine,
    get_engine,
    set_active_engine,
)
from bananabot.log import get_logger
from bananabot.persisted_state import (
    load_dict,
    load_persisted_model,
    save_dict,
    save_persisted_model,
)

log = get_logger(__name__)

_KEY = "router"
_PROVIDERS_KEY = "providers"

def _resolve_llamacpp_default() -> tuple[str, str, str]:
    llamacpp_env = os.getenv("LLAMACPP_HOST") or os.getenv("LLAMACPP_URL")
    if llamacpp_env:
        p = urlparse(llamacpp_env)
        host = f"{p.hostname}:{p.port}" if p.port else (p.hostname or "llamacpp:8080")
        return (host, p.scheme or "http", "none")
    return ("llamacpp:8080", "http", "none")


# Sensible out-of-the-box defaults for each engine family
ENGINE_DEFAULTS: dict[str, tuple[str, str, str]] = {
    "omniroute": ("omniroute:20128", "http", "omniroute"),
    "openai": ("localhost:1234", "http", "lm-studio"),
    "lms": ("localhost:1234", "http", "lm-studio"),
    "unsloth": ("localhost:8000", "http", "unsloth"),
    "anthropic": ("api.anthropic.com", "https", ""),
    "gemini": ("generativelanguage.googleapis.com", "https", ""),
    "llamacpp": _resolve_llamacpp_default(),
}

SUPPORTED_TARGETS = ("chat", "image", "embedding", "transcription", "speech")


# ── Audio targets ─────────────────────────────────────────────────────────────
#
# Transcription and speech are the same shape as embeddings: one
# OpenAI-compatible endpoint, one model name, no load RPC, inheriting chat
# until told otherwise. Written once over this table rather than once each.

class _AudioTarget:
    def __init__(self, name: str, endpoint_attr: str, model_attr: str, label: str, route: str) -> None:
        self.name = name
        self.endpoint_attr = endpoint_attr
        self.model_attr = model_attr
        self.label = label
        self.route = route

    @property
    def endpoint(self) -> Endpoint:
        return getattr(config, self.endpoint_attr)

    @endpoint.setter
    def endpoint(self, value: Endpoint) -> None:
        setattr(config, self.endpoint_attr, value)

    @property
    def default_model(self) -> str:
        from bananabot.config import DEFAULT_SPEECH_MODEL, DEFAULT_TRANSCRIPTION_MODEL

        return DEFAULT_TRANSCRIPTION_MODEL if self.name == "transcription" else DEFAULT_SPEECH_MODEL

    def reset_client(self) -> None:
        from bananabot import audio

        if self.name == "transcription":
            audio.reset_transcription_client()
        else:
            audio.reset_speech_client()


AUDIO_TARGETS: dict[str, _AudioTarget] = {
    "transcription": _AudioTarget(
        "transcription", "transcription", "transcription_model", "Transcription", "/v1/audio/transcriptions"
    ),
    "speech": _AudioTarget("speech", "speech", "speech_model", "Speech", "/v1/audio/speech"),
}


# ── Persistence & Startup ─────────────────────────────────────────────────────

def _apply_persisted() -> None:
    """Apply persisted router and provider overrides onto config and active engines.

    Runs at import time so BananaBot.setup_hook() builds its initial
    clients using the persisted configuration.
    """
    from bananabot.provider_manager import get_active_provider_for_target

    # 1. Resolve persisted model overrides
    persisted_chat_model = load_persisted_model("chat")
    persisted_img_model = load_persisted_model("image")
    persisted_emb_model = load_persisted_model("embedding")

    if persisted_emb_model:
        config.embedding_model = persisted_emb_model
    for audio_target in AUDIO_TARGETS.values():
        persisted_audio_model = load_persisted_model(audio_target.name)
        if persisted_audio_model:
            setattr(config, audio_target.model_attr, persisted_audio_model)

    # 2. Restore Chat endpoint (from active_providers, "providers.chat", or legacy "router")
    providers = load_dict(_PROVIDERS_KEY)
    chat_saved = providers.get("chat") if isinstance(providers.get("chat"), dict) else load_dict(_KEY)
    active_providers_dict = load_dict("active_providers")
    active_chat_id = active_providers_dict.get("chat")
    active_chat_prov = get_active_provider_for_target("chat") if active_chat_id else None

    prov_engine = active_chat_prov.engine if active_chat_prov else (chat_saved.get("engine") if chat_saved else None)
    prov_host = active_chat_prov.host if active_chat_prov else (chat_saved.get("host") if chat_saved else None)
    prov_scheme = active_chat_prov.scheme if active_chat_prov else (chat_saved.get("scheme", "http") if chat_saved else "http")
    prov_key = active_chat_prov.api_key if active_chat_prov else (chat_saved.get("api_key", "") if chat_saved else "")

    active_chat_model = (
        persisted_chat_model
        or (active_chat_prov.default_model if active_chat_prov else None)
        or (chat_saved.get("model") if isinstance(chat_saved, dict) else None)
        or config.model
    )

    if prov_engine and prov_host:
        persisted_engine = str(prov_engine).lower()
        if persisted_engine not in _ENGINES:
            persisted_engine = "openai"

        new_endpoint = Endpoint(
            engine=persisted_engine,
            host=str(prov_host),
            scheme=str(prov_scheme),
            api_key=str(prov_key),
            model=active_chat_model,
        )
        old_chat = config.chat
        config.chat = new_endpoint
        if config.images is old_chat or config.images == old_chat:
            config.images = new_endpoint
        if config.embeddings is old_chat or config.embeddings == old_chat:
            config.embeddings = new_endpoint
        for audio_target in AUDIO_TARGETS.values():
            if audio_target.endpoint == old_chat:
                audio_target.endpoint = new_endpoint

        set_active_engine(get_engine(persisted_engine))
        log.info(f"Overlayed persisted chat router: {config.chat.engine} @ {config.chat.base_url}")
    elif active_chat_model and config.chat:
        config.chat = replace(config.chat, model=active_chat_model)

    # Apply resolved active model to slot and config exactly once
    if active_chat_model:
        config.model = active_chat_model
        if "chat" in engine.slots:
            engine.slots["chat"].set_active(active_chat_model)
    else:
        config.model = None
        if "chat" in engine.slots:
            engine.slots["chat"].set_active(None)

    # 3. Restore Image endpoint
    img_saved = providers.get("image") if isinstance(providers.get("image"), dict) else None
    if img_saved and not img_saved.get("inherit", False) and "host" in img_saved:
        img_engine = str(img_saved.get("engine", "openai")).lower()
        img_host = str(img_saved["host"])
        img_scheme = str(img_saved.get("scheme", "http"))
        img_key = str(img_saved.get("api_key", ""))
        img_model = (
            persisted_img_model
            or img_saved.get("model")
            or (engine.slots["image"].active if "image" in engine.slots else None)
        )

        config.images = Endpoint(
            engine=img_engine,
            host=img_host,
            scheme=img_scheme,
            api_key=img_key,
            model=img_model,
        )
        log.info(f"Overlayed persisted image endpoint: {config.images.engine} @ {config.images.base_url}")

    if persisted_img_model and "image" in engine.slots:
        engine.slots["image"].set_active(persisted_img_model)

    # 4. Restore Embedding endpoint
    emb_saved = providers.get("embedding") if isinstance(providers.get("embedding"), dict) else None
    if emb_saved and not emb_saved.get("inherit", False) and "host" in emb_saved:
        emb_engine = str(emb_saved.get("engine", "openai")).lower()
        emb_host = str(emb_saved["host"])
        emb_scheme = str(emb_saved.get("scheme", "http"))
        emb_key = str(emb_saved.get("api_key", ""))

        config.embeddings = Endpoint(
            engine=emb_engine,
            host=emb_host,
            scheme=emb_scheme,
            api_key=emb_key,
        )
        log.info(f"Overlayed persisted embedding endpoint: {config.embeddings.engine} @ {config.embeddings.base_url}")

    # 5. Restore Transcription and Speech endpoints
    for audio_target in AUDIO_TARGETS.values():
        saved = providers.get(audio_target.name)
        if isinstance(saved, dict) and not saved.get("inherit", False) and "host" in saved:
            audio_target.endpoint = Endpoint(
                engine=str(saved.get("engine", "openai")).lower(),
                host=str(saved["host"]),
                scheme=str(saved.get("scheme", "http")),
                api_key=str(saved.get("api_key", "")),
            )
            log.info(
                f"Overlayed persisted {audio_target.name} endpoint: "
                f"{audio_target.endpoint.engine} @ {audio_target.endpoint.base_url}"
            )


# ── Model Persistence Helper ──────────────────────────────────────────────────

def set_persisted_model(slot_name: str, model_id: str | None) -> None:
    """Save active model for a slot to data/config.json and update slot/config."""
    slot = slot_name.lower()
    save_persisted_model(slot, model_id)
    if slot == "chat":
        config.model = model_id
        if "chat" in engine.slots:
            engine.slots["chat"].set_active(model_id)
    elif slot == "image":
        if "image" in engine.slots:
            engine.slots["image"].set_active(model_id)
    elif slot == "embedding":
        if model_id:
            config.embedding_model = model_id
        if "embedding" in engine.slots:
            engine.slots["embedding"].set_active(model_id)
    elif slot in AUDIO_TARGETS:
        if slot in engine.slots:
            engine.slots[slot].set_active(model_id)
        elif model_id:
            setattr(config, AUDIO_TARGETS[slot].model_attr, model_id)


# ── Provider Inspection ───────────────────────────────────────────────────────

def is_local_speech() -> bool:
    """Whether the Speech target is Piper, on this machine, rather than a provider."""
    from bananabot.audio_state import get_speech_backend

    return get_speech_backend() == "piper"


def is_target_inherited(target: str) -> bool:
    """Check if secondary target is currently inheriting from chat."""
    if target == "chat":
        return False
    if target == "image":
        return config.images == config.chat
    if target == "embedding":
        return config.embeddings == config.chat
    if target in AUDIO_TARGETS:
        return AUDIO_TARGETS[target].endpoint == config.chat
    return False


def get_provider_info(target: str) -> dict[str, Any]:
    """Retrieve diagnostic details and configuration for a generation target."""
    target = target.lower()
    if target == "chat":
        endpoint = config.chat
        active_model = engine.slots["chat"].active or config.model or "(none loaded)"
        is_inherited = False
        desc = engine.describe()
        is_gateway = endpoint.engine.lower() == "omniroute" or engine.is_router()
        dashboard_url = getattr(engine, "dashboard_url", None) if is_gateway else None
    elif target == "image":
        endpoint = config.images
        is_inherited = is_target_inherited("image")
        active_model = (
            engine.slots["image"].active
            if "image" in engine.slots and engine.slots["image"].active
            else (endpoint.model or "(none loaded)")
        )
        desc = f"{endpoint.engine.upper()} @ {endpoint.base_url}"
        dashboard_url = None
    elif target == "embedding":
        endpoint = config.embeddings
        is_inherited = is_target_inherited("embedding")
        active_model = config.embedding_model or "(none set)"
        desc = f"{endpoint.engine.upper()} @ {endpoint.base_url}"
        dashboard_url = None
    elif target in AUDIO_TARGETS:
        endpoint = AUDIO_TARGETS[target].endpoint
        is_inherited = is_target_inherited(target)
        active_model = getattr(config, AUDIO_TARGETS[target].model_attr) or "(none set)"
        desc = f"{endpoint.engine.upper()} @ {endpoint.base_url}"
        dashboard_url = None
        if target == "speech" and is_local_speech():
            from bananabot.audio_state import get_default_voice

            is_inherited = False
            active_model = get_default_voice()
            desc = "Piper (local voices)"
    else:
        raise ValueError(f"Unknown generation target: {target}")

    return {
        "target": target,
        "endpoint": endpoint,
        "engine": endpoint.engine,
        "host": endpoint.host,
        "scheme": endpoint.scheme,
        "root_url": endpoint.root_url,
        "base_url": endpoint.base_url,
        "api_key": endpoint.api_key,
        "model": active_model,
        "is_inherited": is_inherited,
        "describe": desc,
        "dashboard_url": dashboard_url,
    }


# ── Provider Switching ────────────────────────────────────────────────────────

async def switch_provider(
    bot: Any,
    target: str = "chat",
    *,
    engine_name: Optional[str] = None,
    host: Optional[str] = None,
    api_key: Optional[str] = None,
    model: Optional[str] = None,
    inherit: Optional[bool] = None,
) -> tuple[bool, str]:
    """Switch or update the provider configuration for a specific generation target.

    Targets: 'chat', 'image', 'embedding', 'transcription', 'speech'.
    """
    target = target.lower()
    if target not in SUPPORTED_TARGETS:
        return False, f"Unknown generation target '{target}'. Supported: {', '.join(SUPPORTED_TARGETS)}."

    try:
        from bananabot.model_cache import model_cache
        model_cache.invalidate(target)
        if target == "chat":
            if is_target_inherited("image"):
                model_cache.invalidate("image")
            if is_target_inherited("embedding"):
                model_cache.invalidate("embedding")
            for audio_name in AUDIO_TARGETS:
                if is_target_inherited(audio_name):
                    model_cache.invalidate(audio_name)
    except Exception:
        pass

    # ── 1. CHAT TARGET ────────────────────────────────────────────────────────
    if target == "chat":
        target_engine = (engine_name or config.chat.engine or "openai").lower()
        if target_engine not in _ENGINES:
            return False, f"Unknown engine '{target_engine}'. Valid: {', '.join(sorted(_ENGINES))}."

        # Determine host and scheme
        if host is not None and host.strip():
            scheme, host_str = _split_scheme(host.strip(), default_scheme=config.chat.scheme)
        elif engine_name is not None and target_engine in ENGINE_DEFAULTS:
            default_host, default_scheme, default_key = ENGINE_DEFAULTS[target_engine]
            host_str = default_host
            scheme = default_scheme
            if api_key is None:
                api_key = default_key
        else:
            host_str = config.chat.host
            scheme = config.chat.scheme

        # Determine API key
        if api_key is not None:
            key = api_key.strip()
        elif target_engine != config.chat.engine and target_engine in ENGINE_DEFAULTS:
            key = ENGINE_DEFAULTS[target_engine][2]
        else:
            key = config.chat.api_key

        if target_engine == "omniroute" and not key:
            key = "omniroute"

        # Determine Model
        if model is not None:
            target_model = model.strip() if model.strip() else None
        elif engine_name is not None:
            # Explicitly switching engine/provider resets previous active model
            target_model = None
        else:
            target_model = config.model

        new_endpoint = Endpoint(
            engine=target_engine,
            host=host_str,
            scheme=scheme,
            api_key=key,
            model=target_model,
        )

        old_chat = config.chat
        old_engine_desc = engine.describe()

        # Check inheritance BEFORE updating config.chat
        image_inherited = is_target_inherited("image")
        embedding_inherited = is_target_inherited("embedding")
        audio_inherited = [t for t in AUDIO_TARGETS.values() if is_target_inherited(t.name)]

        config.chat = new_endpoint

        # Cascade updates to targets that inherit from chat
        if image_inherited:
            config.images = new_endpoint
        if embedding_inherited:
            config.embeddings = new_endpoint
            from bananabot.rag import reset_embedding_client
            reset_embedding_client()
        for audio_target in audio_inherited:
            audio_target.endpoint = new_endpoint
            audio_target.reset_client()

        new_engine = get_engine(target_engine)

        try:
            new_client = await new_engine.create_client()
        except Exception as exc:
            config.chat = old_chat
            if image_inherited:
                config.images = old_chat
            if embedding_inherited:
                config.embeddings = old_chat
            for audio_target in audio_inherited:
                audio_target.endpoint = old_chat
            log.error(f"Failed to create client for {target_engine}: {exc}")
            return False, f"Could not create client for `{target_engine}`: {exc}"

        # Cancel in-flight operations
        try:
            from bananabot.generation import active_ops

            for op in list(active_ops.values()):
                if op.stream:
                    try:
                        await op.stream.cancel()
                    except Exception:
                        pass
                elif op.task:
                    op.task.cancel()
        except Exception as exc:
            log.debug(f"Error cancelling active operations during router switch: {exc}")

        # Swap bot client
        if bot is not None and getattr(bot, "client", None) is not None:
            old_client = bot.client
            try:
                await engine.close_client(old_client)
            except Exception as exc:
                log.warning(f"Error closing old inference client: {exc}")
            bot.client = new_client

        # Switch active engine proxy target
        set_active_engine(new_engine)
        config.model = target_model
        if "chat" in engine.slots:
            engine.slots["chat"].set_active(target_model)
        save_persisted_model("chat", target_model)

        # Persist to data/config.json
        save_payload: dict[str, Any] = {
            "engine": new_endpoint.engine,
            "host": new_endpoint.host,
            "scheme": new_endpoint.scheme,
            "api_key": new_endpoint.api_key,
        }
        if target_model:
            save_payload["model"] = target_model
        save_dict(_KEY, save_payload)

        try:
            from bananabot.model_cache import model_cache
            model_cache.invalidate("chat")
            if image_inherited:
                model_cache.invalidate("image")
            if embedding_inherited:
                model_cache.invalidate("embedding")
            for audio_target in audio_inherited:
                model_cache.invalidate(audio_target.name)
        except Exception:
            pass

        reachable = False
        try:
            reachable = await new_engine.is_reachable(new_client)
        except Exception as exc:
            log.debug(f"Reachability check failed for {new_engine.describe()}: {exc}")

        if bot is not None and getattr(bot, "loop", None):
            bot.loop.create_task(new_engine.refresh_model_capabilities(new_client))

        log.info(f"🔀 Admin switched chat router: {old_engine_desc} → {new_engine.describe()} (reachable: {reachable})")
        status_note = "🟢 Connected & verified." if reachable else "⚠️ Switched, but endpoint is unreachable. Ensure the service is running."
        return True, f"Switched Chat router to **{new_engine.describe()}**.\n{status_note}"

    # ── 2. IMAGE TARGET ───────────────────────────────────────────────────────
    if target == "image":
        providers_data = load_dict(_PROVIDERS_KEY)

        if inherit is True or engine_name == "inherit":
            config.images = config.chat
            providers_data["image"] = {"inherit": True}
            save_dict(_PROVIDERS_KEY, providers_data)
            if model is not None:
                set_persisted_model("image", model.strip() if model.strip() else None)
            return True, "Set Image generation to **Inherit from Chat** (same server as chat)."

        img_engine = (engine_name or config.images.engine).lower()
        if host is not None and host.strip():
            scheme, host_str = _split_scheme(host.strip(), default_scheme=config.images.scheme)
        elif engine_name is not None and img_engine in ENGINE_DEFAULTS:
            host_str, scheme, default_key = ENGINE_DEFAULTS[img_engine]
            if api_key is None:
                api_key = default_key
        else:
            host_str = config.images.host
            scheme = config.images.scheme

        key = api_key.strip() if api_key is not None else config.images.api_key
        target_model = model.strip() if model is not None else (engine.slots["image"].active if "image" in engine.slots else config.images.model)

        new_endpoint = Endpoint(
            engine=img_engine,
            host=host_str,
            scheme=scheme,
            api_key=key,
            model=target_model,
        )
        config.images = new_endpoint

        if "image" in engine.slots and target_model:
            engine.slots["image"].set_active(target_model)

        img_payload: dict[str, Any] = {
            "inherit": False,
            "engine": img_engine,
            "host": host_str,
            "scheme": scheme,
            "api_key": key,
        }
        if target_model:
            img_payload["model"] = target_model
        providers_data["image"] = img_payload
        save_dict(_PROVIDERS_KEY, providers_data)

        if target_model is not None:
            save_persisted_model("image", target_model)

        log.info(f"🎨 Admin configured dedicated image provider: {img_engine} @ {new_endpoint.base_url}")
        return True, f"Configured dedicated Image provider: **{img_engine}** (`{new_endpoint.base_url}`)."

    # ── 3. EMBEDDING TARGET ───────────────────────────────────────────────────
    if target == "embedding":
        from bananabot.rag import reset_embedding_client
        providers_data = load_dict(_PROVIDERS_KEY)

        if inherit is True or engine_name == "inherit":
            config.embeddings = config.chat
            reset_embedding_client()
            providers_data["embedding"] = {"inherit": True}
            save_dict(_PROVIDERS_KEY, providers_data)
            if model is not None and model.strip():
                set_persisted_model("embedding", model.strip())
            return True, "Set Embeddings to **Inherit from Chat** (OpenAI-compatible /v1/embeddings)."

        emb_engine = (engine_name or config.embeddings.engine).lower()
        if host is not None and host.strip():
            scheme, host_str = _split_scheme(host.strip(), default_scheme=config.embeddings.scheme)
        elif engine_name is not None and emb_engine in ENGINE_DEFAULTS:
            host_str, scheme, default_key = ENGINE_DEFAULTS[emb_engine]
            if api_key is None:
                api_key = default_key
        else:
            host_str = config.embeddings.host
            scheme = config.embeddings.scheme

        key = api_key.strip() if api_key is not None else config.embeddings.api_key
        target_model = model.strip() if model is not None and model.strip() else config.embedding_model

        new_endpoint = Endpoint(
            engine=emb_engine,
            host=host_str,
            scheme=scheme,
            api_key=key,
        )
        config.embeddings = new_endpoint
        config.embedding_model = target_model
        reset_embedding_client()

        emb_payload: dict[str, Any] = {
            "inherit": False,
            "engine": emb_engine,
            "host": host_str,
            "scheme": scheme,
            "api_key": key,
            "model": target_model,
        }
        providers_data["embedding"] = emb_payload
        save_dict(_PROVIDERS_KEY, providers_data)
        save_persisted_model("embedding", target_model)

        log.info(f"🧠 Admin configured dedicated embeddings provider: {emb_engine} @ {new_endpoint.base_url}")
        return True, f"Configured dedicated Embeddings provider: **{emb_engine}** (`{new_endpoint.base_url}`)."

    # ── 4. TRANSCRIPTION & SPEECH TARGETS ─────────────────────────────────────
    if target in AUDIO_TARGETS:
        return _switch_audio_target(
            AUDIO_TARGETS[target], engine_name=engine_name, host=host,
            api_key=api_key, model=model, inherit=inherit,
        )

    return False, f"Unhandled target '{target}'."


def _switch_audio_target(
    audio_target: _AudioTarget,
    *,
    engine_name: Optional[str],
    host: Optional[str],
    api_key: Optional[str],
    model: Optional[str],
    inherit: Optional[bool],
) -> tuple[bool, str]:
    providers_data = load_dict(_PROVIDERS_KEY)
    name, label = audio_target.name, audio_target.label

    if inherit is True or engine_name == "inherit":
        audio_target.endpoint = config.chat
        audio_target.reset_client()
        providers_data[name] = {"inherit": True}
        save_dict(_PROVIDERS_KEY, providers_data)
        if model is not None and model.strip():
            set_persisted_model(name, model.strip())
        return True, f"Set {label} to **Inherit from Chat** (OpenAI-compatible {audio_target.route})."

    current = audio_target.endpoint
    target_engine = (engine_name or current.engine).lower()
    if host is not None and host.strip():
        scheme, host_str = _split_scheme(host.strip(), default_scheme=current.scheme)
    elif engine_name is not None and target_engine in ENGINE_DEFAULTS:
        host_str, scheme, default_key = ENGINE_DEFAULTS[target_engine]
        if api_key is None:
            api_key = default_key
    else:
        host_str = current.host
        scheme = current.scheme

    key = api_key.strip() if api_key is not None else current.api_key
    target_model = (
        model.strip() if model is not None and model.strip()
        else getattr(config, audio_target.model_attr)
    )

    new_endpoint = Endpoint(engine=target_engine, host=host_str, scheme=scheme, api_key=key)
    audio_target.endpoint = new_endpoint
    set_persisted_model(name, target_model)
    audio_target.reset_client()

    providers_data = load_dict(_PROVIDERS_KEY)
    providers_data[name] = {
        "inherit": False,
        "engine": target_engine,
        "host": host_str,
        "scheme": scheme,
        "api_key": key,
        "model": target_model,
    }
    save_dict(_PROVIDERS_KEY, providers_data)

    log.info(f"🎧 Admin configured dedicated {name} provider: {target_engine} @ {new_endpoint.base_url}")
    return True, f"Configured dedicated {label} provider: **{target_engine}** (`{new_endpoint.base_url}`)."


# ── Provider Reset ────────────────────────────────────────────────────────────

async def reset_provider(bot: Any, target: str = "chat") -> tuple[bool, str]:
    """Revert provider configuration for a target to .env defaults or Chat inheritance."""
    target = target.lower()
    try:
        from bananabot.model_cache import model_cache
        model_cache.invalidate(target)
    except Exception:
        pass
    from bananabot.config import _endpoint, _get

    if target == "chat":
        env_endpoint = _endpoint("INFERENCE")
        success, _ = await switch_provider(
            bot,
            "chat",
            engine_name=env_endpoint.engine,
            host=f"{env_endpoint.scheme}://{env_endpoint.host}",
            api_key=env_endpoint.api_key,
            model=None,
        )

        try:
            data = load_dict(_KEY)
            if data:
                save_dict(_KEY, {})
            save_persisted_model("chat", None)
            from bananabot.provider_manager import DEFAULT_CHAT_PROVIDER_ID, set_active_provider_for_target
            set_active_provider_for_target("chat", DEFAULT_CHAT_PROVIDER_ID)
        except Exception as exc:
            log.warning(f"Error clearing persisted chat router override: {exc}")

        desc = engine.describe()
        log.info(f"🔄 Reverted router configuration to default ({desc})")
        return success, f"Reverted router to `.env` default: **{desc}**"

    if target == "image":
        env_image = _endpoint("IMAGE", config.chat)
        is_inherited = (env_image == config.chat)

        success, msg = await switch_provider(
            bot,
            "image",
            engine_name=env_image.engine,
            host=f"{env_image.scheme}://{env_image.host}",
            api_key=env_image.api_key,
            model=None,
            inherit=is_inherited,
        )

        try:
            providers = load_dict(_PROVIDERS_KEY)
            providers.pop("image", None)
            save_dict(_PROVIDERS_KEY, providers)
            save_persisted_model("image", None)
        except Exception as exc:
            log.warning(f"Error clearing persisted image override: {exc}")

        return success, f"Reverted Image provider to default: {msg}"

    if target == "embedding":
        from bananabot.rag import reset_embedding_client
        env_emb = _endpoint("EMBEDDING", config.chat)
        env_model = _get("EMBEDDING_MODEL", "embeddinggemma-2")
        is_inherited = (env_emb == config.chat)

        success, msg = await switch_provider(
            bot,
            "embedding",
            engine_name=env_emb.engine,
            host=f"{env_emb.scheme}://{env_emb.host}",
            api_key=env_emb.api_key,
            model=env_model,
            inherit=is_inherited,
        )

        try:
            providers = load_dict(_PROVIDERS_KEY)
            providers.pop("embedding", None)
            save_dict(_PROVIDERS_KEY, providers)
            save_persisted_model("embedding", env_model)
        except Exception as exc:
            log.warning(f"Error clearing persisted embedding override: {exc}")

        reset_embedding_client()
        return success, f"Reverted Embeddings provider to default: {msg}"

    if target in AUDIO_TARGETS:
        audio_target = AUDIO_TARGETS[target]
        default_model = audio_target.default_model
        success, msg = await switch_provider(bot, target, model=default_model, inherit=True)
        try:
            providers = load_dict(_PROVIDERS_KEY)
            providers.pop(target, None)
            save_dict(_PROVIDERS_KEY, providers)
            set_persisted_model(target, None)
            setattr(config, audio_target.model_attr, default_model)
            if target in engine.slots:
                engine.slots[target].set_active(default_model)
        except Exception as exc:
            log.warning(f"Error clearing persisted {target} override: {exc}")
        return success, f"Reverted {audio_target.label} provider to default: {msg}"

    return False, f"Unknown target '{target}'."


# ── Provider Testing ──────────────────────────────────────────────────────────

async def test_provider(bot: Any = None, target: str = "chat") -> tuple[bool, str]:
    """Run an active reachability and diagnostic probe for the specified provider target."""
    if isinstance(bot, str) and target == "chat" and bot in SUPPORTED_TARGETS:
        target = bot
        bot = None
    target = target.lower()
    client = getattr(bot, "client", None) if bot else None

    if target == "chat":
        try:
            ok = await engine.is_reachable(client)
            if ok:
                try:
                    available = await engine.list_available_models(client)
                except Exception:
                    available = []
                try:
                    loaded = await engine.list_loaded_models(client)
                except Exception:
                    loaded = []

                active_model = (
                    engine.slots["chat"].active
                    or (config.chat.model if getattr(config, "chat", None) else None)
                    or config.model
                )
                if not active_model and loaded:
                    active_model = loaded[0]

                if not active_model:
                    return (
                        True,
                        f"🟢 **Chat Gateway Reachable**: `{engine.describe()}` is reachable, but no chat model is loaded or configured.\n"
                        f"• Available models in catalog: **{len(available)}**\n"
                        f"• Hint: Select a model in this panel or run `/admin load`.",
                    )

                if "chat" in engine.slots:
                    engine.slots["chat"].set_active(active_model)

                import time
                from bananabot.context import ChatMessage

                start = time.perf_counter()
                try:
                    probe = await engine.generate_response(
                        client=client,
                        system_prompt="You are a connection diagnostic probe. Respond with 'PONG' and nothing else.",
                        messages=[ChatMessage(role="user", content="PING")],
                        username="AdminProbe",
                        show_artifacts=False,
                        show_tools=False,
                        show_thinking=False,
                    )
                    latency_ms = (time.perf_counter() - start) * 1000.0
                    reply_preview = probe.reply.strip()
                    if len(reply_preview) > 60:
                        reply_preview = reply_preview[:57] + "..."
                    if not reply_preview:
                        reply_preview = "(empty reply)"

                    speed_info = (
                        f" ({probe.tokens_per_second:.1f} tok/s)"
                        if getattr(probe, "tokens_per_second", 0) > 0
                        else ""
                    )
                    model_used = getattr(probe, "model", None) or getattr(probe, "model_used", None) or active_model

                    return (
                        True,
                        f"🟢 **Chat Connection & Inference OK**: `{engine.describe()}` responded in {latency_ms:.0f}ms{speed_info}.\n"
                        f"• Active route / model: `{model_used}`\n"
                        f"• Probe response: `{reply_preview}`\n"
                        f"• Available models in catalog: **{len(available)}**",
                    )
                except Exception as exc:
                    latency_ms = (time.perf_counter() - start) * 1000.0
                    return (
                        False,
                        f"🔴 **Chat Inference Failed**: Router `{engine.describe()}` is reachable, but model `{active_model}` failed inference probe ({latency_ms:.0f}ms).\n"
                        f"• Error: {exc}\n"
                        f"{engine.connection_error_hint()}",
                    )
            return (
                False,
                f"🔴 **Chat Connection Failed**: Could not reach `{engine.describe()}`.\n"
                f"{engine.connection_error_hint()}",
            )
        except Exception as exc:
            return (
                False,
                f"🔴 **Error probing Chat engine**: {exc}\n{engine.connection_error_hint()}",
            )

    if target == "image":
        endpoint = config.images
        try:
            headers = {"Authorization": f"Bearer {endpoint.api_key}"} if endpoint.api_key else {}
            async with httpx.AsyncClient(timeout=8.0) as http:
                # Probe base URL or models endpoint
                resp = await http.get(f"{endpoint.base_url}/models", headers=headers)
                status_code = resp.status_code
                if status_code in (200, 401, 403, 404):
                    active_model = (
                        engine.slots["image"].active
                        if "image" in engine.slots and engine.slots["image"].active
                        else (endpoint.model or "Default")
                    )
                    reachable_str = "🟢 Reachable" if status_code == 200 else f"🟡 Endpoint responded with HTTP {status_code}"
                    return (
                        status_code == 200,
                        f"{reachable_str}: Image provider `{endpoint.engine}` at `{endpoint.base_url}`.\n"
                        f"• Active image model: `{active_model}`\n"
                        f"• Mode: `{'Inherited from Chat' if is_target_inherited('image') else 'Dedicated'}`",
                    )
                return (
                    False,
                    f"🔴 **Image Endpoint Probe Failed**: HTTP {status_code} returned from `{endpoint.base_url}/models`.",
                )
        except Exception as exc:
            return (
                False,
                f"🔴 **Error probing Image endpoint** `{endpoint.base_url}`: {exc}",
            )

    if target == "embedding":
        from bananabot.rag import test_embedding_probe
        return await test_embedding_probe()

    if target == "transcription":
        from bananabot.audio import test_transcription_probe
        return await test_transcription_probe()

    if target == "speech":
        if is_local_speech():
            from bananabot.tools.speech_tools import test_piper_probe
            return await test_piper_probe()
        from bananabot.audio import test_speech_probe
        return await test_speech_probe()

    return False, f"Unknown target: {target}"


test_provider.__test__ = False


# ── Backward Compatibility Aliases ────────────────────────────────────────────

async def switch_router(
    bot: Any,
    *,
    engine_name: Optional[str] = None,
    host: Optional[str] = None,
    api_key: Optional[str] = None,
    model: Optional[str] = None,
) -> tuple[bool, str]:
    """Legacy wrapper for switch_provider(target='chat')."""
    return await switch_provider(
        bot,
        "chat",
        engine_name=engine_name,
        host=host,
        api_key=api_key,
        model=model,
    )


async def reset_router(bot: Any) -> tuple[bool, str]:
    """Legacy wrapper for reset_provider(target='chat')."""
    return await reset_provider(bot, "chat")


# Automatically overlay persisted overrides at import time
_apply_persisted()
