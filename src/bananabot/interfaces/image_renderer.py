"""Turning a block of source (a formula, a diagram, a table) into a picture."""
from __future__ import annotations

from typing import Protocol


class ImageRenderer(Protocol):
    async def __call__(self, source: str, /) -> bytes | None:
        """PNG or JPEG bytes, or None when `source` wouldn't render. Never
        raises: a picture that fails costs the reply nothing else."""
        ...
