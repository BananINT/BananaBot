"""
High-performance in-memory cache and search for model catalogs.

Designed for AI routers (OmniRoute, OpenRouter, LiteLLM) and local engines
that serve large or multi-provider model libraries.

Key capabilities:
  - Stale-While-Revalidate: Returns cached models instantaneously (< 1ms). If the cache
    is expired, returns stale data immediately and refreshes in the background, ensuring
    Discord slash command autocomplete and admin panel rendering never block on network I/O.
  - Multi-Token Keyword Search: Matches all query tokens in any order with relevance
    ranking (Active model pinned -> Loaded models -> Prefix matches -> Substring matches).
  - Router Prefix Partitioning: Groups large catalogs by provider prefix (e.g. anthropic/,
    openai/, ollama/, deepseek/, combos/) so the Admin Panel can display cascading
    dropdowns that stay strictly within Discord's 25-option limit.

Catalogs come from each target's own backend (model_targets), keyed by target
kind. `invalidate` bumps a per-kind epoch, and a fetch only stores its result
if the epoch it started under is still current — so a slow listing of the
provider an admin just switched away from can't land on top of the new one.

A fetch that fails with nothing cached is remembered too, as an empty list
that goes stale after RETRY_AFTER_FAILURE_SECONDS: a provider that's off
(a LAN box that doesn't answer, so every attempt runs to its timeout) costs
the panel that wait once, not on every click, and is retried in the
background from then on.
"""
from __future__ import annotations

import asyncio
import time
from typing import Any, Literal

from bananabot.interfaces.engine import ChatClient
from bananabot.interfaces.model_backend import ModelBackend
from bananabot.log import get_logger
from bananabot.models.model_state import get_vision_capable_models

log = get_logger(__name__)

DEFAULT_AVAILABLE_TTL = 300.0  # 5 minutes
DEFAULT_LOADED_TTL = 60.0      # 1 minute
RETRY_AFTER_FAILURE_SECONDS = 30.0


class ModelCatalogCache:
    def __init__(self, available_ttl: float = DEFAULT_AVAILABLE_TTL, loaded_ttl: float = DEFAULT_LOADED_TTL) -> None:
        self.available_ttl = available_ttl
        self.loaded_ttl = loaded_ttl
        # slot_kind -> (timestamp, model_list)
        self._available_cache: dict[str, tuple[float, list[str]]] = {}
        # slot_kind -> (timestamp, model_list)
        self._loaded_cache: dict[str, tuple[float, list[str]]] = {}
        # slot_kind -> active asyncio.Task for background refresh
        self._refresh_tasks: dict[str, asyncio.Task[Any]] = {}
        # slot_kind -> bumped on every invalidate; see the module docstring
        self._epochs: dict[str, int] = {}
        # (method, slot_kind) whose cached entry stands for a failed fetch
        self._failed: set[tuple[str, str]] = set()

    # ── Invalidation & Cache Reset ──────────────────────────────────────────

    def invalidate(self, slot_kind: str | None = None) -> None:
        """Clear cached data and cancel in-flight background refresh tasks."""
        kinds = list(self._epochs) + list(self._available_cache) if slot_kind is None else [slot_kind]
        for kind in kinds:
            self._epochs[kind] = self._epochs.get(kind, 0) + 1
        self._failed = {f for f in self._failed if slot_kind is not None and f[1] != slot_kind}
        if slot_kind is None:
            for task in list(self._refresh_tasks.values()):
                if not task.done():
                    task.cancel()
            self._refresh_tasks.clear()
            self._available_cache.clear()
            self._loaded_cache.clear()
            log.debug("Cleared model cache and cancelled refresh tasks for all slots.")
        else:
            task = self._refresh_tasks.pop(slot_kind, None)
            if task and not task.done():
                task.cancel()
            self._available_cache.pop(slot_kind, None)
            self._loaded_cache.pop(slot_kind, None)
            log.debug(f"Cleared model cache and cancelled refresh task for slot '{slot_kind}'.")

    # ── Synchronous Access (for instant UI container rendering) ─────────────

    def get_cached_available_sync(self, slot_kind: str = "chat", client: ChatClient = None) -> list[str]:
        """Return cached available models immediately without awaiting.

        If expired or missing, triggers a background refresh task.
        """
        cached = self._available_cache.get(slot_kind)
        now = time.monotonic()
        if cached:
            if now - cached[0] >= self.available_ttl:
                self._schedule_background_refresh(slot_kind, client)
            return cached[1]

        # Nothing in cache yet: schedule background fetch
        self._schedule_background_refresh(slot_kind, client)
        return []

    def get_cached_loaded_sync(self, slot_kind: str = "chat", client: ChatClient = None) -> list[str]:
        """Return cached loaded models immediately without awaiting."""
        cached = self._loaded_cache.get(slot_kind)
        now = time.monotonic()
        if cached:
            if now - cached[0] >= self.loaded_ttl:
                self._schedule_background_refresh(slot_kind, client)
            return cached[1]
        return []

    # ── Asynchronous Access (Stale-While-Revalidate) ─────────────────────────

    async def get_available_models(
        self,
        slot_kind: str = "chat",
        client: ChatClient = None,
        force_refresh: bool = False,
    ) -> list[str]:
        """Retrieve available models for a slot using stale-while-revalidate."""
        now = time.monotonic()
        cached = self._available_cache.get(slot_kind)

        if not force_refresh and cached:
            # Stale-while-revalidate: return cached data immediately
            if now - cached[0] >= self.available_ttl:
                self._schedule_background_refresh(slot_kind, client)
            return cached[1]

        # Must fetch synchronously if not cached or force_refresh requested
        return await self._fetch_available(slot_kind, client)

    async def get_loaded_models(
        self,
        slot_kind: str = "chat",
        client: ChatClient = None,
        force_refresh: bool = False,
    ) -> list[str]:
        """Retrieve loaded models for a slot using stale-while-revalidate."""
        now = time.monotonic()
        cached = self._loaded_cache.get(slot_kind)

        if not force_refresh and cached:
            if now - cached[0] >= self.loaded_ttl:
                self._schedule_background_refresh(slot_kind, client)
            return cached[1]

        return await self._fetch_loaded(slot_kind, client)

    async def refresh(self, slot_kind: str, client: ChatClient = None) -> list[str]:
        """Fetch a fresh catalog (and loaded list) for one kind now.

        One fetch per kind at a time: a caller arriving while one is in
        flight waits on that one. And a caller that stops waiting (the panel
        gives up after a few seconds) doesn't stop the fetch, which still
        records what it finds — a failure included, so the next click finds
        it cached instead of waiting on the provider again.
        """
        task = self._refresh_tasks.get(slot_kind)
        if task is None or task.done():
            task = asyncio.ensure_future(self._fetch_both(slot_kind, client))
            self._refresh_tasks[slot_kind] = task
        try:
            return await asyncio.shield(task)
        except asyncio.CancelledError:
            current = asyncio.current_task()
            if task.cancelled() and not (current and current.cancelling()):
                return []  # invalidated under us, not cancelled ourselves
            raise

    async def _fetch_both(self, slot_kind: str, client: ChatClient = None) -> list[str]:
        models, _ = await asyncio.gather(
            self._fetch_available(slot_kind, client), self._fetch_loaded(slot_kind, client)
        )
        return models

    def has_cached(self, slot_kind: str) -> bool:
        """Whether a render has something to show — a failure counts: it
        shows as unreachable instead of waiting on the provider again."""
        return slot_kind in self._available_cache

    def is_unreachable(self, slot_kind: str) -> bool:
        """Whether the catalog on hand is a failed fetch, not an empty one."""
        return ("list_available", slot_kind) in self._failed

    # ── Background Fetchers ─────────────────────────────────────────────────

    def _schedule_background_refresh(self, slot_kind: str, client: ChatClient = None) -> None:
        """Schedule a background task to refresh models if not already in flight."""
        existing = self._refresh_tasks.get(slot_kind)
        if existing and not existing.done():
            return

        try:
            loop = asyncio.get_running_loop()
            self._refresh_tasks[slot_kind] = loop.create_task(self._fetch_both(slot_kind, client))
        except RuntimeError:
            pass  # No running event loop

    @staticmethod
    def _backend(slot_kind: str) -> ModelBackend | None:
        from bananabot.models.model_targets import TARGET_KINDS, targets

        return targets[slot_kind].backend if slot_kind in TARGET_KINDS else None

    async def _fetch_available(self, slot_kind: str, client: ChatClient = None) -> list[str]:
        return await self._fetch(
            slot_kind, client, self._available_cache, "list_available", 5.0, self.available_ttl
        )

    async def _fetch_loaded(self, slot_kind: str, client: ChatClient = None) -> list[str]:
        return await self._fetch(
            slot_kind, client, self._loaded_cache, "list_loaded", 3.0, self.loaded_ttl
        )

    async def _fetch(
        self, slot_kind: str, client: ChatClient, store: dict[str, tuple[float, list[str]]],
        method: Literal["list_available", "list_loaded"], timeout: float, ttl: float,
    ) -> list[str]:
        backend = self._backend(slot_kind)
        if backend is None:
            return []
        list_models = backend.list_available if method == "list_available" else backend.list_loaded
        epoch = self._epochs.get(slot_kind, 0)
        key = (method, slot_kind)
        try:
            models = await asyncio.wait_for(list_models(client), timeout=timeout)
        except Exception as exc:
            log.debug(f"Could not {method} for '{slot_kind}': {exc}")
            cached = store.get(slot_kind)
            if cached is not None and key not in self._failed:
                return cached[1]  # a real catalog, if a stale one, beats none
            if self._epochs.get(slot_kind, 0) == epoch:
                # Stamped so it goes stale RETRY_AFTER_FAILURE_SECONDS from now,
                # which is what makes the next access retry in the background.
                store[slot_kind] = (time.monotonic() - max(ttl - RETRY_AFTER_FAILURE_SECONDS, 0.0), [])
                self._failed.add(key)
            return []
        if self._epochs.get(slot_kind, 0) == epoch:
            store[slot_kind] = (time.monotonic(), models)
            self._failed.discard(key)
        return models

    async def prewarm(self, client: ChatClient = None) -> None:
        """Pre-warm cache across all existing slots asynchronously."""
        from bananabot.models.model_targets import TARGET_KINDS

        tasks = []
        for slot_kind in TARGET_KINDS:
            tasks.append(self._fetch_available(slot_kind, client))
            tasks.append(self._fetch_loaded(slot_kind, client))
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)
            log.info("🚀 Model catalog cache pre-warmed for active slots.")

    @staticmethod
    def _active(slot_kind: str) -> str | None:
        from bananabot.models.model_targets import TARGET_KINDS, targets

        return targets[slot_kind].active if slot_kind in TARGET_KINDS else None

    # ── Smart Multi-Token Search & Autocomplete ──────────────────────────────

    async def search_models(
        self,
        slot_kind: str = "chat",
        query: str = "",
        active_model: str | None = None,
        client: ChatClient = None,
        limit: int = 25,
    ) -> list[tuple[str, str]]:
        """Search models using multi-token matching and smart ranking.

        Returns a list of (display_label, model_value) pairs, strictly <= 25 items,
        where both label and value are guaranteed to be <= 100 characters (Discord limit).
        """
        backend = self._backend(slot_kind)
        target_active = active_model or self._active(slot_kind)

        available = await self.get_available_models(slot_kind, client=client)
        loaded = await self.get_loaded_models(slot_kind, client=client)
        vision_capable = get_vision_capable_models() if slot_kind == "chat" else set()

        clean_query = query.strip().lower()
        query_tokens = clean_query.split()

        # Filter candidates
        matching_candidates: list[str] = []
        for m in available:
            m_lower = m.lower()
            if not query_tokens:
                matching_candidates.append(m)
            elif all(t in m_lower for t in query_tokens):
                matching_candidates.append(m)

        # Include active model if not in catalog but matches query
        if target_active and target_active not in matching_candidates:
            if not query_tokens or all(t in target_active.lower() for t in query_tokens):
                matching_candidates.insert(0, target_active)

        reports_loaded = backend is not None and backend.reports_loaded
        is_router = backend is not None and backend.is_router

        # Relevance scoring function: lower is better
        def score_candidate(m: str) -> tuple[int, int, str]:
            m_lower = m.lower()
            is_active = (m == target_active)
            is_loaded = (m in loaded) if reports_loaded else False

            if is_active:
                rank = 0
            elif is_loaded and not clean_query:
                rank = 1
            elif clean_query and m_lower.startswith(clean_query):
                rank = 2
            elif clean_query and any(seg.startswith(clean_query) for seg in m_lower.replace("/", " ").replace(":", " ").split()):
                rank = 3
            elif is_loaded:
                rank = 4
            else:
                rank = 5

            return (rank, len(m), m_lower)

        ranked = sorted(matching_candidates, key=score_candidate)[:limit]

        # Format display name with badges
        results: list[tuple[str, str]] = []
        for m in ranked:
            badges = []
            if m == target_active:
                badges.append("⭐ active" if not is_router else "⭐ active route")
            elif reports_loaded and (m in loaded):
                badges.append("✅ loaded")

            if m in vision_capable:
                badges.append("👁️ vision")

            badge_str = f" ({', '.join(badges)})" if badges else ""

            # Ensure both display name and value stay within Discord's 100-character ceiling
            value = m[:100]
            max_label_model_len = 100 - len(badge_str)
            if len(m) > max_label_model_len:
                label_model = m[: max_label_model_len - 3] + "..."
            else:
                label_model = m
            label = f"{label_model}{badge_str}"[:100]

            results.append((label, value))

        return results

    # ── Router Provider Prefix Partitioning ─────────────────────────────────

    def get_model_groups(self, slot_kind: str = "chat", client: ChatClient = None) -> dict[str, list[str]]:
        """Partition available models by router provider prefix.

        Returns a dictionary mapping provider group names to their list of models.
        e.g.:
          {
            "⭐ Active & Loaded": ["openai/gpt-4o", ...],
            "anthropic": ["anthropic/claude-3-7-sonnet", ...],
            "openai": ["openai/gpt-4o", ...],
            "ollama": ["ollama/qwen2.5-coder:32b", ...],
            "combos / other": ["hybrid-coder", ...]
          }
        """
        backend = self._backend(slot_kind)
        active = self._active(slot_kind)

        models = self.get_cached_available_sync(slot_kind, client=client)
        loaded = self.get_cached_loaded_sync(slot_kind, client=client)

        reports_loaded = backend is not None and backend.reports_loaded
        is_router = backend is not None and backend.is_router

        groups: dict[str, list[str]] = {}

        # 1. Pinned group: Active (and genuinely loaded if supported)
        pinned: list[str] = []
        if active and active not in pinned:
            pinned.append(active)
        if reports_loaded:
            for ld in loaded:
                if ld not in pinned:
                    pinned.append(ld)

        if pinned:
            pinned_label = "⭐ Active Route" if is_router else ("⭐ Active & Loaded" if reports_loaded else "⭐ Active Model")
            groups[pinned_label] = pinned

        # 2. Group by provider prefix
        for m in models:
            prefix = ""
            if "/" in m:
                prefix = m.split("/", 1)[0].strip().lower()
            elif ":" in m:
                prefix = m.split(":", 1)[0].strip().lower()

            group_name = prefix if prefix else "combos / custom"
            if group_name not in groups:
                groups[group_name] = []
            if m not in groups[group_name]:
                groups[group_name].append(m)

        return groups


# Global shared model cache singleton
model_cache = ModelCatalogCache()
