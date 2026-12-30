"""The pluggable steps of the output pipeline."""
from __future__ import annotations

from typing import Protocol, runtime_checkable


@runtime_checkable
class TextTransformer(Protocol):
    """Transforms plain text prior to display (e.g. inline math to Unicode)."""
    name: str

    def transform(self, text: str) -> str:
        ...


@runtime_checkable
class BlockInterceptor(Protocol):
    """Recognizes unfenced or raw structured formats and encapsulates or extracts them."""
    name: str

    def can_intercept(self, text: str) -> bool:
        ...

    def encapsulate(self, text: str) -> str:
        ...
