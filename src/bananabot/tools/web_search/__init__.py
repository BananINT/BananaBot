"""The search providers, in the order they are tried."""
from __future__ import annotations

from bananabot.interfaces.search import SearchHit, SearchProvider, SearchQuery, SearchUnavailable
from bananabot.log import get_logger
from bananabot.tools.web_search.duckduckgo_search import DuckDuckGoSearch
from bananabot.tools.web_search.searxng_search import SearxngSearch

log = get_logger(__name__)

SEARCH_PROVIDERS: tuple[SearchProvider, ...] = (SearxngSearch(), DuckDuckGoSearch())


async def first_hits(query: SearchQuery) -> tuple[list[SearchHit], str]:
    """The hits of the first provider that has any, and its name; no hits and no
    name if none has. A failure is passed on only from the last provider."""
    failure: SearchUnavailable | None = None
    for provider in SEARCH_PROVIDERS:
        if provider is not SEARCH_PROVIDERS[0]:
            log.debug(f"Falling back to {provider.name} for query: {query.text}")
        try:
            hits = await provider.search(query)
        except SearchUnavailable as exc:
            failure = exc
            continue
        failure = None
        if hits:
            return hits, provider.name
    if failure is not None:
        raise failure
    return [], ""
