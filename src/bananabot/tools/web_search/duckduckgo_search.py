"""Search through DuckDuckGo (DDGS), which needs nothing set up."""
from __future__ import annotations

import asyncio

from ddgs import DDGS

from bananabot.interfaces.search import SearchHit, SearchProvider, SearchQuery, SearchUnavailable
from bananabot.log import get_logger
from bananabot.network.outbound_proxy import pick_proxy

log = get_logger(__name__)


class DuckDuckGoSearch(SearchProvider):
    name = "duckduckgo"

    async def search(self, query: SearchQuery) -> list[SearchHit]:
        try:
            return await asyncio.to_thread(self._search_sync, query)
        except Exception as exc:
            log.warning(f"DuckDuckGo search fallback failed: {exc}")
            raise SearchUnavailable(str(exc)) from exc

    def _search_sync(self, query: SearchQuery) -> list[SearchHit]:
        proxy = pick_proxy()
        client = DDGS(proxy=proxy) if proxy else DDGS()
        if query.category == "images":
            return [
                SearchHit(
                    title=item.get("title") or "",
                    url=item.get("url") or "",
                    engine=self.name,
                    picture=f"{item['image']} ({item.get('width')}x{item.get('height')})",
                )
                for item in client.images(query.text, max_results=query.max_results) if item.get("image")
            ]
        return [
            SearchHit(
                title=item.get("title") or "",
                url=item.get("href") or "",
                snippet=item.get("body") or "",
                engine=self.name,
            )
            for item in client.text(query.text, max_results=query.max_results)
        ]
