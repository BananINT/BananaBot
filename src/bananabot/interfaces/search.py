"""Web search backends, tried in a fixed order (`tools/web_search`)."""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass


@dataclass(frozen=True)
class SearchHit:
    title: str
    url: str
    snippet: str = ""
    date: str | None = None
    engine: str = ""  # which engines behind the provider found it
    picture: str = ""  # the image's address, for an image search


@dataclass(frozen=True)
class SearchQuery:
    text: str
    max_results: int
    category: str = "general"  # "images" asks for pictures
    time_range: str = ""  # "", "day", "week", "month" or "year"


class SearchUnavailable(Exception):
    """A provider couldn't answer. The message is the cause, as the model may
    be shown it."""


class SearchProvider(ABC):
    name: str  # shown to the model as the results' backend

    @abstractmethod
    async def search(self, query: SearchQuery) -> list[SearchHit]:
        """The hits, empty when nothing matches. Raises `SearchUnavailable`
        when the provider isn't set up or failed."""
