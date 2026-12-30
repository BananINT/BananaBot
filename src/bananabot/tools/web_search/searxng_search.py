"""Search through the local SearXNG instance."""
from __future__ import annotations

from dataclasses import replace
from urllib.parse import urljoin

import aiohttp

from bananabot.interfaces.search import SearchHit, SearchProvider, SearchQuery, SearchUnavailable
from bananabot.log import get_logger
from bananabot.settings.config import config

log = get_logger(__name__)


class SearxngSearch(SearchProvider):
    name = "searxng"

    async def search(self, query: SearchQuery) -> list[SearchHit]:
        hits = await self._request(query)
        if not hits and query.category != "images" and (query.time_range or (query.category or "general") != "general"):
            # A narrow category or recency filter that finds nothing shouldn't
            # end the search; the same words across the whole web often do.
            hits = await self._request(replace(query, category="general", time_range=""))
        return hits

    async def _request(self, query: SearchQuery) -> list[SearchHit]:
        host = (config.searxng_host or "").rstrip("/")
        if not host:
            raise SearchUnavailable("SearXNG isn't configured")

        params: dict[str, str] = {
            "q": query.text,
            "format": "json",
        }
        if query.category and query.category.lower() != "general":
            params["categories"] = query.category.lower()
        if query.time_range and query.time_range.lower() in ("day", "week", "month", "year"):
            params["time_range"] = query.time_range.lower()
        images = query.category == "images"

        try:
            timeout = aiohttp.ClientTimeout(total=8)
            async with aiohttp.ClientSession(timeout=timeout) as session:
                async with session.get(f"{host}/search", params=params) as resp:
                    if resp.status != 200:
                        # 403 here almost always means `json` is missing from
                        # search.formats in data/searxng/settings.yml.
                        log.warning(f"SearXNG returned HTTP {resp.status} for a search; falling back.")
                        raise SearchUnavailable(f"SearXNG returned HTTP {resp.status}")
                    data = await resp.json()
                    results = data.get("results", [])
                    if images:
                        results = [r for r in results if r.get("img_src")]
                    if not results:
                        return []

                    hits: list[SearchHit] = []
                    for item in results[:query.max_results]:
                        engines = item.get("engines", [])
                        url = item.get("url", "")
                        picture = ""
                        if images:
                            picture = urljoin(url, item.get("img_src") or "")
                            if size := item.get("resolution"):
                                picture = f"{picture} ({size})"
                        hits.append(SearchHit(
                            title=item.get("title", ""),
                            url=url,
                            snippet=item.get("content", ""),
                            date=item.get("publishedDate"),
                            engine=", ".join(engines) if isinstance(engines, list) else str(item.get("engine") or ""),
                            picture=picture,
                        ))
                    return hits
        except SearchUnavailable:
            raise
        except Exception as exc:
            log.warning(f"SearXNG query failed ({exc!r}); falling back.")
            raise SearchUnavailable(str(exc)) from exc
