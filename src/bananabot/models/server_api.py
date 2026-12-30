"""
One REST call to a model server, and what its catalog says.
"""
from __future__ import annotations

import asyncio
from typing import Any, Callable

from bananabot.log import get_logger
from bananabot.models.model_kinds import OTHER, is_kind, model_kinds, states_kinds
from bananabot.settings.config import Endpoint

log = get_logger(__name__)

ADMIN_TIMEOUT_SECONDS = 30.0
LIST_TIMEOUT_SECONDS = 10.0

_NOUNS = {
    "chat": "a chat model",
    "image": "an image model",
    "embedding": "an embedding model",
    "transcription": "a transcription model",
    "speech": "a speech model",
    "music": "a music model",
    OTHER: "a kind of model this bot doesn't use",
}


def auth(endpoint: Endpoint) -> dict[str, str]:
    return {"Authorization": f"Bearer {endpoint.api_key or 'none'}"}


async def request(
    endpoint: Endpoint, method: str, url: str, *, json: dict | None = None,
    params: dict | None = None, timeout: float = ADMIN_TIMEOUT_SECONDS,
) -> Any:
    """One REST call. A refusal raises with the server's own reason, which
    is what the admin needs to read — not httpx's generic status line."""
    import httpx

    from bananabot.engines.openai_engine import _error_detail

    async with httpx.AsyncClient(
        timeout=httpx.Timeout(timeout, connect=10.0), headers=auth(endpoint)
    ) as http:
        response = await http.request(method, url, json=json, params=params)
    if response.status_code >= 400:
        raise RuntimeError(
            _error_detail(response) or f"{method} {url} failed ({response.status_code})."
        )
    return response.json()


def _entries(payload: Any) -> list[dict]:
    data = payload.get("data") if isinstance(payload, dict) else None
    return [entry for entry in (data or []) if isinstance(entry, dict)]


async def catalog(endpoint: Endpoint) -> list[dict]:
    """The server's model entries as raw JSON, backend extras kept (`loaded`,
    `quant`, and whatever says what each model is — see model_kinds).

    `GET /v1/models`, except where the family has a richer listing: LM
    Studio's own `/api/v0/models` types each model, and Ollama says what a
    model does only through `/api/show`.
    """
    listing = _CATALOGS.get((endpoint.engine or "openai").lower(), _openai_catalog)
    return await listing(endpoint)


async def _openai_catalog(endpoint: Endpoint) -> list[dict]:
    return _entries(await request(
        endpoint, "GET", f"{endpoint.base_url}/models", timeout=LIST_TIMEOUT_SECONDS
    ))


async def _lmstudio_catalog(endpoint: Endpoint) -> list[dict]:
    try:
        return _entries(await request(
            endpoint, "GET", f"{endpoint.root_url}/api/v0/models", timeout=LIST_TIMEOUT_SECONDS
        ))
    except Exception as exc:
        log.debug(f"LM Studio's /api/v0/models unavailable, using /v1/models: {exc}")
    return await _openai_catalog(endpoint)


async def _ollama_catalog(endpoint: Endpoint) -> list[dict]:
    entries = await _openai_catalog(endpoint)
    await _add_ollama_capabilities(endpoint, entries)
    return entries


async def _add_ollama_capabilities(endpoint: Endpoint, entries: list[dict]) -> None:
    """Each entry's `/api/show` capabilities, as `ollama_capabilities`.

    The first answer decides: a server that doesn't answer like Ollama costs
    that one request, and the catalog stays unlabelled. Then every entry,
    all at once — a model left out would read as a chat model beside
    labelled ones, and vanish from the embedding list.
    """
    async def show(entry: dict) -> bool:
        try:
            shown = await request(
                endpoint, "POST", f"{endpoint.root_url}/api/show",
                json={"model": entry.get("id")}, timeout=LIST_TIMEOUT_SECONDS,
            )
        except Exception as exc:
            log.debug(f"Ollama capabilities unavailable for '{entry.get('id')}': {exc}")
            return False
        capabilities = shown.get("capabilities") if isinstance(shown, dict) else None
        if not isinstance(capabilities, list):
            return False
        entry["ollama_capabilities"] = capabilities
        return True

    if entries and await show(entries[0]):
        await asyncio.gather(*(show(entry) for entry in entries[1:]))


# Families whose listing says more than `/v1/models` does.
_CATALOGS = {"lms": _lmstudio_catalog, "ollama": _ollama_catalog}


def ids_of(
    kind: str, entries: list[dict], matches: Callable[[str], bool], *, fallback: bool = True
) -> list[str]:
    """The ids of `kind` in a catalog.

    Where the server says what its models are, exactly those it says are
    `kind` — none is a real answer, not a reason to offer everything.
    Where it says nothing, the names `matches` picks out, or (`fallback`)
    every id when no name does, as on a server dedicated to this kind.
    """
    if states_kinds(entries):
        return [mid for e in entries if (mid := e.get("id")) and is_kind(e, kind, reported=True)]
    ids = [mid for e in entries if (mid := e.get("id"))]
    named = [mid for mid in ids if matches(mid)]
    return named or (ids if fallback else [])


async def refuse_other_kinds(endpoint: Endpoint, kind: str, model: str) -> None:
    """Raise when the server lists `model` as another kind than `kind`.

    For the targets with nothing to load, this is the only point where a
    wrong pick can be caught before the first request. An id the server
    doesn't list passes (a router's alias, a typed id), and so does every
    id when the catalog can't be read: choosing a model never needed the
    server up.
    """
    try:
        entries = await catalog(endpoint)
    except Exception as exc:
        log.debug(f"Could not check '{model}' against the catalog: {exc}")
        return
    entry = next((e for e in entries if e.get("id") == model), None)
    if entry is None or not states_kinds(entries) or is_kind(entry, kind, reported=True):
        return
    stated = model_kinds(entry) or frozenset({"chat"})
    raise ValueError(
        f"`{model}` isn't {_NOUNS[kind]}: the server lists it as "
        f"{' and '.join(_NOUNS[k] for k in sorted(stated))}."
    )
