"""
model_targets.py — which provider and which model serve each kind of request.

A *target* is one model position: chat, image, embedding, transcription,
speech or music. Each is bound to a provider (provider_manager) and a model, and that
binding is the only thing persisted — under one key, `model_targets`, in
data/config.json:

    {"chat":  {"provider": "omniroute", "model": "openai/gpt-4o"},
     "image": {"provider": "inherit",   "model": null}, ...}

Everything else is derived from it, here and nowhere else:

  - `config.chat/images/embeddings/transcription/speech/music` and the model
    names beside them are mirrors that `_apply()` writes, so the engines,
    rag.py and audio.py keep reading config as they always have;
  - each target's backend (model_backends) is built on that target's own
    endpoint — never borrowed from chat;
  - the active chat engine, swapped when the chat provider changes.

This replaces router_state's five near-copies of "switch a provider", the
per-slot model keys in persisted_state, `active_providers` in
provider_manager and the image slot that lived on the chat engine. Those
held the same fact in four places, and the admin panel's image provider
stopped registering the day two of them disagreed.

Provider ids, plus two that aren't providers:

  - `inherit` — follow chat, whatever it becomes. Stored, never inferred
    from two endpoints happening to be equal: picking the same provider as
    chat is a real choice and stays one when chat moves.
  - `default` — the endpoint the bot booted with (config.load_config), the
    code default a cleared binding falls back to. For a non-chat target
    that booted on the chat endpoint, that means following chat.
"""
from __future__ import annotations

import asyncio
from dataclasses import dataclass, replace
from typing import Any, Optional

from bananabot.config import (
    DEFAULT_SPEECH_MODEL,
    DEFAULT_TRANSCRIPTION_MODEL,
    Endpoint,
    _split_scheme,
    config,
)
from bananabot.log import get_logger
from bananabot.model_backends import ModelBackend, backend_for
from bananabot.model_kinds import can_serve
from bananabot.persisted_state import has_key, load_dict, replace_keys, save_dict
from bananabot.provider_manager import (
    Provider,
    get_provider,
    list_providers,
    save_custom_provider,
)

log = get_logger(__name__)

TARGET_KINDS = ("chat", "image", "embedding", "transcription", "speech", "music")
INHERIT = "inherit"
DEFAULT = "default"

_KEY = "model_targets"
# What model_targets replaced; read once by `_migrate_legacy`, then dropped.
_LEGACY_KEYS = ("router", "providers", "active_providers", "model", "image_model", "embedding_model")

# How long a provider change waits for the new catalog before the panel
# re-renders. A slow server still shows up — on the next render.
REFRESH_TIMEOUT_SECONDS = 5.0


@dataclass(frozen=True)
class Binding:
    provider: str = DEFAULT  # provider id, INHERIT or DEFAULT
    model: Optional[str] = None  # None: the target's default model


@dataclass(frozen=True)
class _Spec:
    kind: str
    label: str
    title: str
    endpoint_attr: str  # where the endpoint is mirrored on config
    model_attr: Optional[str]  # where the model name is mirrored, if anywhere

    @property
    def default_model(self) -> Optional[str]:
        return _BOOT_MODELS.get(self.kind)


SPECS: dict[str, _Spec] = {
    "chat": _Spec("chat", "Model", "💬 Chat & Reasoning", "chat", "model"),
    "image": _Spec("image", "Image model", "🎨 Image Generation", "images", None),
    "embedding": _Spec("embedding", "Embedding model", "🧠 Embeddings & Knowledge RAG", "embeddings", "embedding_model"),
    "transcription": _Spec("transcription", "Transcription model", "🎧 Speech-to-Text Transcription", "transcription", "transcription_model"),
    "speech": _Spec("speech", "Speech model", "🗣️ Text-to-Speech", "speech", "speech_model"),
    "music": _Spec("music", "Music model", "🎼 Music Generation", "music", "music_model"),
}

# What config.load_config produced, before any binding was applied: the code
# defaults that `default` and a cleared model fall back to.
_BOOT_ENDPOINTS: dict[str, Endpoint] = {k: getattr(config, s.endpoint_attr) for k, s in SPECS.items()}
_BOOT_MODELS: dict[str, Optional[str]] = {
    "chat": None,
    "image": None,
    "embedding": config.embedding_model,
    "transcription": DEFAULT_TRANSCRIPTION_MODEL,
    "speech": DEFAULT_SPEECH_MODEL,
    "music": None,
}


@dataclass(frozen=True)
class Result:
    ok: bool
    message: str

    def __iter__(self):  # `ok, msg = await targets.…`
        return iter((self.ok, self.message))


@dataclass(frozen=True)
class TargetInfo:
    """What the admin panel and /admin show about a target."""

    kind: str
    title: str
    selection: str  # INHERIT, DEFAULT or the bound provider id
    provider: Provider  # the provider actually serving (chat's when inherited)
    endpoint: Endpoint
    model: Optional[str]
    inherited: bool
    describe: str
    dashboard_url: Optional[str] = None


def is_local_speech() -> bool:
    """Whether speech is Piper, on this machine, rather than a provider."""
    from bananabot.audio_state import get_speech_backend

    return get_speech_backend() == "piper"


def _provider_from_endpoint(endpoint: Endpoint) -> Provider:
    return Provider(
        id=DEFAULT,
        name=f"Default ({endpoint.host})",
        icon="⚙️",
        engine=endpoint.engine,
        host=endpoint.host,
        scheme=endpoint.scheme,
        api_key=endpoint.api_key,
        is_builtin=True,
    )


def _endpoint_of(provider: Provider) -> Endpoint:
    from bananabot.engines import _ENGINES

    engine_name = provider.engine.lower()
    if engine_name not in _ENGINES:
        log.warning(f"Provider '{provider.id}' names unknown engine '{engine_name}'; using 'openai'.")
        engine_name = "openai"
    return Endpoint(engine=engine_name, host=provider.host, scheme=provider.scheme, api_key=provider.api_key)


class Target:
    """One model position, read through its binding."""

    def __init__(self, owner: "ModelTargets", spec: _Spec) -> None:
        self._owner = owner
        self.spec = spec

    @property
    def kind(self) -> str:
        return self.spec.kind

    @property
    def label(self) -> str:
        return self.spec.label

    @property
    def binding(self) -> Binding:
        return self._owner._bindings.get(self.kind, Binding())

    @property
    def inherited(self) -> bool:
        """Following chat: bound to `inherit`, or to a default that booted on chat."""
        if self.kind == "chat":
            return False
        provider = self.binding.provider
        if provider == INHERIT:
            return True
        return provider == DEFAULT and self._default_follows_chat()

    def _default_follows_chat(self) -> bool:
        return self.kind != "chat" and _BOOT_ENDPOINTS[self.kind] == _BOOT_ENDPOINTS["chat"]

    @property
    def default_provider(self) -> Optional[Provider]:
        """The boot endpoint as a pickable provider; None when the default
        is simply to follow chat (then `inherit` is the same choice)."""
        if self._default_follows_chat():
            return None
        return _provider_from_endpoint(_BOOT_ENDPOINTS[self.kind])

    @property
    def provider(self) -> Provider:
        if self.inherited:
            return self._owner["chat"].provider
        provider_id = self.binding.provider
        if provider_id not in (DEFAULT, INHERIT):
            found = get_provider(provider_id)
            if found is not None:
                return found
            log.warning(f"{self.kind} is bound to unknown provider '{provider_id}'; using the default.")
        return _provider_from_endpoint(_BOOT_ENDPOINTS[self.kind])

    @property
    def endpoint(self) -> Endpoint:
        if self.inherited:
            return self._owner["chat"].endpoint
        if self.binding.provider == DEFAULT or get_provider(self.binding.provider) is None:
            return replace(_BOOT_ENDPOINTS[self.kind], model=None)
        return _endpoint_of(self.provider)

    @property
    def active(self) -> Optional[str]:
        """The model this target serves: the bound one, else the default."""
        return self.binding.model or self.spec.default_model

    @property
    def backend(self) -> Optional[ModelBackend]:
        """A backend on this target's own endpoint; None when its engine
        family can't serve this kind at all (images on Anthropic)."""
        from bananabot.engines import engine

        endpoint = self.endpoint
        return backend_for(
            self.kind,
            endpoint,
            self.active,
            chat_engine=engine,
            shares_chat=(self.kind != "chat" and endpoint.root_url == config.chat.root_url),
        )

    def info(self) -> TargetInfo:
        from bananabot.engines import engine

        endpoint = self.endpoint
        provider = self.provider
        dashboard_url = None
        if self.kind == "chat":
            describe = engine.describe()
            if engine.is_router():
                dashboard_url = getattr(engine, "dashboard_url", None)
        else:
            describe = f"{endpoint.engine.upper()} @ {endpoint.base_url}"
        selection = INHERIT if self.inherited else self.binding.provider
        return TargetInfo(
            kind=self.kind,
            title=self.spec.title,
            selection=selection,
            provider=provider,
            endpoint=endpoint,
            model=self.active,
            inherited=self.inherited,
            describe=describe,
            dashboard_url=dashboard_url,
        )


class ModelTargets:
    """Every target, its persisted binding, and the only code that changes either."""

    def __init__(self) -> None:
        self._bindings: dict[str, Binding] = {}
        self._targets = {kind: Target(self, spec) for kind, spec in SPECS.items()}

    def __getitem__(self, kind: str) -> Target:
        try:
            return self._targets[kind.lower()]
        except KeyError:
            raise KeyError(f"Unknown model target '{kind}'. Known: {', '.join(TARGET_KINDS)}.") from None

    def __iter__(self):
        return iter(self._targets.values())

    def info(self, kind: str) -> TargetInfo:
        return self[kind].info()

    # ── Persistence ───────────────────────────────────────────────────────

    def load(self) -> None:
        """Read the bindings (migrating the old keys once) and apply them."""
        if not has_key(_KEY) and any(has_key(k) for k in _LEGACY_KEYS):
            _migrate_legacy()
        raw = load_dict(_KEY)
        self._bindings = {}
        for kind in TARGET_KINDS:
            entry = raw.get(kind)
            if isinstance(entry, dict):
                provider = str(entry.get("provider") or DEFAULT)
                if kind == "chat" and provider == INHERIT:
                    provider = DEFAULT
                model = entry.get("model")
                self._bindings[kind] = Binding(provider, str(model).strip() if model else None)
        self._apply(reset_clients=False)

        from bananabot.engines import get_engine, set_active_engine

        set_active_engine(get_engine(config.chat.engine))

    def _save(self) -> None:
        save_dict(_KEY, {
            kind: {"provider": b.provider, "model": b.model}
            for kind, b in self._bindings.items()
        })

    # ── Applying ──────────────────────────────────────────────────────────

    def _apply(self, *, reset_clients: bool = True) -> list[str]:
        """Write every target's mirrors onto config. Returns the kinds whose
        endpoint or model changed, so callers reset and re-list only those."""
        changed: list[str] = []
        for target in self:
            spec = target.spec
            endpoint = target.endpoint
            model = target.active
            if target.inherited:
                # The very object, so `config.embeddings == config.chat` and
                # friends keep meaning "same server as chat".
                endpoint = config.chat
            elif target.kind in ("chat", "image"):
                endpoint = replace(endpoint, model=model)
            before = (getattr(config, spec.endpoint_attr), getattr(config, spec.model_attr) if spec.model_attr else None)
            setattr(config, spec.endpoint_attr, endpoint)
            if spec.model_attr:
                setattr(config, spec.model_attr, model)
            if before != (endpoint, model if spec.model_attr else None):
                changed.append(target.kind)

        if reset_clients:
            if "embedding" in changed:
                from bananabot.rag import reset_embedding_client

                reset_embedding_client()
            if "transcription" in changed or "speech" in changed:
                from bananabot import audio

                if "transcription" in changed:
                    audio.reset_transcription_client()
                if "speech" in changed:
                    audio.reset_speech_client()

            from bananabot.model_cache import model_cache

            for kind in changed:
                model_cache.invalidate(kind)
        return changed

    def _set(self, kind: str, binding: Binding) -> None:
        if binding == Binding():
            self._bindings.pop(kind, None)
        else:
            self._bindings[kind] = binding

    # ── Changing ──────────────────────────────────────────────────────────

    async def assign_provider(self, kind: str, provider_id: str) -> Result:
        """Point `kind` at a provider, `inherit` or `default`.

        The model becomes the provider's default (chat) or the target's own
        default: a model name means nothing on another server, so the old one
        never carries over. Returns once the new catalog is cached (or
        REFRESH_TIMEOUT_SECONDS passed), so a re-render right after shows it.
        """
        target = self[kind]
        if provider_id == INHERIT and kind == "chat":
            return Result(False, "Chat can't inherit from itself.")
        # A provider's default model is a chat model; other targets start on theirs.
        default_model = None
        if provider_id not in (INHERIT, DEFAULT):
            provider = get_provider(provider_id)
            if provider is None:
                return Result(False, f"Provider `{provider_id}` not found.")
            if not can_serve(provider.engine, kind):
                return Result(False, f"{provider.display_label} can't serve {target.spec.title}.")
            if kind == "chat":
                default_model = provider.default_model
        return await self._rebind(kind, Binding(provider_id, default_model), verb=f"Set {target.spec.title}")

    async def reset(self, kind: str) -> Result:
        """Back to the code default: the boot endpoint and default model."""
        return await self._rebind(kind, Binding(), verb=f"Reset {self[kind].spec.title}")

    async def on_provider_saved(self, provider_id: str, *, previous_id: Optional[str] = None) -> None:
        """A provider was created or edited (renamed from `previous_id`):
        targets bound to it follow the rename and pick up its new address."""
        previous = dict(self._bindings)
        chat_before = replace(config.chat, model=None)
        if previous_id and previous_id != provider_id:
            for kind, binding in previous.items():
                if binding.provider == previous_id:
                    self._bindings[kind] = replace(binding, provider=provider_id)
        await self._commit(previous, chat_before)

    async def on_provider_deleted(self, provider_id: str) -> None:
        """Targets bound to a deleted provider go back to their default."""
        previous = dict(self._bindings)
        chat_before = replace(config.chat, model=None)
        for kind, binding in previous.items():
            if binding.provider == provider_id:
                self._set(kind, Binding())
        await self._commit(previous, chat_before)

    async def _rebind(self, kind: str, binding: Binding, *, verb: str) -> Result:
        previous = dict(self._bindings)
        chat_before = replace(config.chat, model=None)
        self._set(kind, binding)
        error = await self._commit(previous, chat_before, focus=kind)
        if error:
            return Result(False, error)

        info = self[kind].info()
        log.info(f"🔀 {verb}: {info.describe} (model: {info.model or 'none'})")
        where = "**Inherit from Chat**" if info.inherited else f"**{info.provider.display_label}**"
        note = await _reachability_note(kind)
        return Result(True, f"{verb} → {where} (`{info.endpoint.base_url}`).{note}")

    async def _commit(
        self, previous: dict[str, Binding], chat_before: Endpoint, focus: Optional[str] = None
    ) -> Optional[str]:
        """Apply the bindings as they now stand: mirrors, chat engine, file,
        catalogs. Rolls back to `previous` and returns why if chat's new
        client can't be built."""
        changed = self._apply()
        if replace(config.chat, model=None) != chat_before:
            try:
                await _swap_chat_engine()
            except Exception as exc:
                self._bindings = previous
                self._apply()
                log.error(f"Could not switch chat to {config.chat.engine}: {exc}")
                return f"Could not create a client for `{config.chat.engine}`: {exc}"
        self._save()
        await self._refresh_catalogs(changed or ([focus] if focus else []))
        return None

    async def select_model(self, kind: str, model: str, *, client: Any = None) -> Result:
        """Load `model` into `kind` and persist it; nothing changes if loading fails."""
        model = (model or "").strip()
        if not model:
            return await self.clear_model(kind, client=client)
        target = self[kind]
        backend = target.backend
        if backend is None:
            return Result(False, f"{target.provider.display_label} can't serve {target.spec.title}.")

        previous = dict(self._bindings)
        self._set(kind, replace(target.binding, model=model))
        self._apply()
        try:
            await backend.load(model, client)
        except Exception as exc:
            self._bindings = previous
            self._apply()
            log.error(f"{kind} model load failed: {exc}")
            return Result(False, f"Failed to load `{model}`: {exc}")
        self._save()
        log.info(f"🤖 {kind} model set to {model}")
        return Result(True, f"Loaded `{model}` into the {kind} slot.")

    async def clear_model(self, kind: str, *, client: Any = None) -> Result:
        """Empty the slot: unload what's there and fall back to the default model."""
        target = self[kind]
        current = target.binding.model or (target.active if kind in ("chat", "image") else None)
        if kind in ("chat", "image") and current is None:
            loaded = await target.backend.list_loaded(client) if target.backend else []
            current = loaded[0] if loaded else None
        if not current:
            return Result(False, f"No {kind} model is loaded.")

        warning = None
        if target.backend is not None and kind in ("chat", "image"):
            warning = await target.backend.unload(current, client)
        self._set(kind, replace(target.binding, model=None))
        self._apply()
        self._save()

        default = target.spec.default_model
        if default:
            warning = warning or f"{target.label} reset to its default, `{default}`."
        elif kind == "embedding":
            warning = "Cleared the embedding model. Knowledge queries will fail until one is loaded."
        log.info(f"🤖 {kind} model cleared: {current}")
        return Result(True, warning or f"Unloaded `{current}`.")

    async def resolve(self, kind: str, client: Any = None) -> Optional[str]:
        """What `kind` should serve, loading something if it's empty.

        What's already loaded wins; failing that the first model the backend
        lists is loaded, because with nothing running there is nothing to
        choose between. Nothing here picks *between* models — that's
        `/admin load`. None means the backend serves nothing at all.
        """
        target = self[kind]
        if target.active:
            return target.active
        backend = target.backend
        if backend is None:
            return None

        loaded = await backend.list_loaded(client)
        if loaded:
            model = loaded[0]
            log.info(f"No {kind} model tracked; the backend has '{model}' loaded.")
        else:
            available = await backend.list_available(client)
            if not available:
                return None
            model = available[0]
            try:
                await backend.load(model, client)
            except Exception as exc:
                # Report the id anyway: on a backend with no real load step the
                # call is a formality and generating against it works regardless.
                log.warning(f"Could not load {kind} model '{model}': {exc}")
            log.info(f"Nothing in the {kind} slot; loaded '{model}'.")
        self._set(kind, replace(target.binding, model=model))
        self._apply(reset_clients=False)
        return model

    async def _refresh_catalogs(self, kinds: list[str]) -> None:
        from bananabot.llm_client import llm_client
        from bananabot.model_cache import model_cache

        client = llm_client()
        try:
            await asyncio.wait_for(
                asyncio.gather(*(model_cache.refresh(k, client=client) for k in kinds), return_exceptions=True),
                timeout=REFRESH_TIMEOUT_SECONDS,
            )
        except asyncio.TimeoutError:
            log.debug(f"Model catalogs for {kinds} still loading after {REFRESH_TIMEOUT_SECONDS}s.")


# How long a chat switch waits for the cancelled operations to let go of the old client.
SWAP_UNWIND_SECONDS = 2.0

_background: set[asyncio.Task] = set()


async def _swap_chat_engine() -> None:
    """Build the engine and client for the new chat endpoint and put them in
    place of the old ones (the process-wide `llm_client`). Raises before
    touching anything if the new client can't be built."""
    from bananabot.engines import engine, get_engine, set_active_engine
    from bananabot.llm_client import llm_client, set_llm_client

    new_engine = get_engine(config.chat.engine)
    new_client = await new_engine.create_client()

    from bananabot.generation import active_ops

    cancelled: list[asyncio.Task] = []
    for op in list(active_ops.values()):
        try:
            if op.stream:
                await op.stream.cancel()
            elif op.task:
                op.task.cancel()
            if op.task and op.task is not asyncio.current_task() and not op.task.done():
                cancelled.append(op.task)
        except Exception as exc:
            log.debug(f"Error cancelling an operation during the chat switch: {exc}")
    if cancelled:
        # Let them unwind (they may still be using the old client) before it
        # is closed, but never for long.
        await asyncio.wait(cancelled, timeout=SWAP_UNWIND_SECONDS)

    old_client = llm_client()
    if old_client is not None:
        try:
            await engine.close_client(old_client)
        except Exception as exc:
            log.warning(f"Error closing old inference client: {exc}")
    set_llm_client(new_client)

    set_active_engine(new_engine)
    task = asyncio.get_running_loop().create_task(new_engine.refresh_model_capabilities(new_client))
    _background.add(task)  # the loop only keeps a weak reference
    task.add_done_callback(_background.discard)


async def _reachability_note(kind: str) -> str:
    if kind != "chat":
        return ""
    from bananabot.engines import engine
    from bananabot.llm_client import llm_client

    try:
        reachable = await engine.is_reachable(llm_client())
    except Exception:
        reachable = False
    return "\n🟢 Connected & verified." if reachable else "\n⚠️ Switched, but the endpoint is unreachable."


# ── Migration ─────────────────────────────────────────────────────────────────

def _migrate_legacy() -> None:
    """Fold router/providers/active_providers/model/image_model/
    embedding_model into `model_targets`, once, and drop them.

    Precedence follows what the admin last picked: an `active_providers`
    id, else an endpoint saved under `providers` (or `router`, for chat),
    matched to an existing provider or saved as a new custom one.
    """
    data = {key: _load_raw(key) for key in _LEGACY_KEYS}
    providers = data["providers"] if isinstance(data["providers"], dict) else {}
    active = data["active_providers"] if isinstance(data["active_providers"], dict) else {}

    bindings: dict[str, dict] = {}
    for kind in TARGET_KINDS:
        saved = providers.get(kind) if isinstance(providers.get(kind), dict) else {}
        if kind == "chat" and not saved.get("host") and isinstance(data["router"], dict):
            saved = {**data["router"], **{k: v for k, v in saved.items() if v}}

        provider_id = DEFAULT
        active_id = active.get(kind)
        if isinstance(active_id, str) and active_id != "piper" and get_provider(active_id):
            provider_id = get_provider(active_id).id  # type: ignore[union-attr]
        elif saved.get("inherit") and kind != "chat":
            provider_id = INHERIT
        elif saved.get("host"):
            provider_id = _provider_for_endpoint(kind, saved)

        model = saved.get("model")
        if not model and kind == "chat":
            legacy = data["model"]
            model = legacy.get("model") if isinstance(legacy, dict) else legacy
        if not model and kind == "image":
            model = data["image_model"]
        if not model and kind == "embedding":
            model = data["embedding_model"]

        binding = Binding(provider_id, str(model).strip() if isinstance(model, str) and model.strip() else None)
        if binding != Binding():
            bindings[kind] = {"provider": binding.provider, "model": binding.model}

    replace_keys({_KEY: bindings}, removed=_LEGACY_KEYS)
    log.info(f"Migrated model/provider settings to '{_KEY}': {bindings}")


def _load_raw(key: str) -> Any:
    from bananabot.persisted_state import _load_all

    return _load_all().get(key)


def _provider_for_endpoint(kind: str, saved: dict) -> str:
    scheme, host = _split_scheme(str(saved["host"]), str(saved.get("scheme", "http")))
    engine_name = str(saved.get("engine", "openai")).lower()
    key = str(saved.get("api_key", ""))
    for provider in list_providers():
        if (provider.engine, provider.host, provider.scheme, provider.api_key) == (engine_name, host, scheme, key):
            return provider.id
    created = save_custom_provider(
        id=f"migrated_{kind}", name=f"Migrated {kind}", engine=engine_name,
        host=f"{scheme}://{host}", scheme=scheme, api_key=key,
    )
    return created.id


# ── Probes ────────────────────────────────────────────────────────────────────

async def test_target(kind: str) -> tuple[bool, str]:
    """Reachability and a real request against the target's endpoint."""
    from bananabot.llm_client import llm_client

    kind = kind.lower()
    client = llm_client()

    if kind == "chat":
        return await _probe_chat(client)
    if kind == "image":
        target = targets["image"]
        backend = target.backend
        if backend is None:
            return False, f"🔴 {target.provider.display_label} can't generate images."
        try:
            available = await backend.list_available(client)
        except Exception as exc:
            return False, f"🔴 **Error probing Image endpoint** `{target.endpoint.base_url}`: {exc}"
        return True, (
            f"🟢 Reachable: Image provider `{target.endpoint.engine}` at `{target.endpoint.base_url}`.\n"
            f"• Active image model: `{target.active or 'server default'}`\n"
            f"• Models in catalog: **{len(available)}**\n"
            f"• Mode: `{'Inherited from Chat' if target.inherited else 'Dedicated'}`"
        )
    if kind == "music":
        target = targets["music"]
        backend = target.backend
        if backend is None:
            return False, f"🔴 {target.provider.display_label} can't generate music."
        try:
            available = await backend.list_available(client)
        except Exception as exc:
            return False, f"🔴 **Error probing Music endpoint** `{target.endpoint.base_url}`: {exc}"
        return True, (
            f"🟢 Reachable: Music provider `{target.endpoint.engine}` at `{target.endpoint.base_url}`.\n"
            f"• Active music model: `{target.active or 'first in catalog'}`\n"
            f"• Models in catalog: **{len(available)}**\n"
            f"• Mode: `{'Inherited from Chat' if target.inherited else 'Dedicated'}`"
        )
    if kind == "embedding":
        from bananabot.rag import test_embedding_probe

        return await test_embedding_probe()
    if kind == "transcription":
        from bananabot.audio import test_transcription_probe

        return await test_transcription_probe()
    if kind == "speech":
        if is_local_speech():
            from bananabot.tools.speech_tools import test_piper_probe

            return await test_piper_probe()
        from bananabot.audio import test_speech_probe

        return await test_speech_probe()
    return False, f"Unknown target: {kind}"


test_target.__test__ = False  # type: ignore[attr-defined]


async def _probe_chat(client: Any) -> tuple[bool, str]:
    import time

    from bananabot.context import ChatMessage
    from bananabot.engines import engine

    try:
        if not await engine.is_reachable(client):
            return False, (
                f"🔴 **Chat Connection Failed**: Could not reach `{engine.describe()}`.\n"
                f"{engine.connection_error_hint()}"
            )
        try:
            available = await engine.list_available_models(client)
        except Exception:
            available = []
        active_model = await targets.resolve("chat", client)
        if not active_model:
            return True, (
                f"🟢 **Chat Gateway Reachable**: `{engine.describe()}` is reachable, but no chat model is loaded or configured.\n"
                f"• Available models in catalog: **{len(available)}**\n"
                f"• Hint: Select a model in this panel or run `/admin load`."
            )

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
        except Exception as exc:
            latency_ms = (time.perf_counter() - start) * 1000.0
            return False, (
                f"🔴 **Chat Inference Failed**: Router `{engine.describe()}` is reachable, but model `{active_model}` failed inference probe ({latency_ms:.0f}ms).\n"
                f"• Error: {exc}\n"
                f"{engine.connection_error_hint()}"
            )
        latency_ms = (time.perf_counter() - start) * 1000.0
        reply_preview = probe.reply.strip() or "(empty reply)"
        if len(reply_preview) > 60:
            reply_preview = reply_preview[:57] + "..."
        speed_info = f" ({probe.tokens_per_second:.1f} tok/s)" if probe.tokens_per_second > 0 else ""
        return True, (
            f"🟢 **Chat Connection & Inference OK**: `{engine.describe()}` responded in {latency_ms:.0f}ms{speed_info}.\n"
            f"• Active route / model: `{probe.model or active_model}`\n"
            f"• Probe response: `{reply_preview}`\n"
            f"• Available models in catalog: **{len(available)}**"
        )
    except Exception as exc:
        return False, f"🔴 **Error probing Chat engine**: {exc}\n{engine.connection_error_hint()}"


targets = ModelTargets()
targets.load()

__all__: list[str] = [
    "DEFAULT", "INHERIT", "TARGET_KINDS", "Binding", "ModelTargets", "Result",
    "Target", "TargetInfo", "is_local_speech", "targets", "test_target",
]
