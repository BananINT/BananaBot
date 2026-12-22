"""
tool_history.py — keep a long tool chain from drowning the request in its own
old results.

Every round resends every earlier result. Past a point those are mostly noise:
the model has already read them and said what it took from them. Once the total
is over budget, all but the newest results are cut to their start and end, in
one go, so the prompt prefix changes (and the backend's cache is lost) rarely
rather than on every round.
"""
from __future__ import annotations

from typing import Any

from bananabot.log import get_logger
from bananabot.model_profiles import context_length

log = get_logger(__name__)

BUDGET_CHARS = 60_000  # about 15k tokens of results
KEEP_NEWEST = 4
HEAD_CHARS = 1_200
TAIL_CHARS = 400


def _budget() -> int:
    """Half the context window when one is set (about 4 characters a token)."""
    if window := context_length():
        return min(BUDGET_CHARS, window * 2)
    return BUDGET_CHARS


def _shorten(text: str) -> str:
    cut = len(text) - HEAD_CHARS - TAIL_CHARS
    if cut <= 200:  # the note would cost as much as it saves
        return text
    return (
        f"{text[:HEAD_CHARS]}\n[… {cut} characters of this older result left out; "
        f"call the tool again if you need them …]\n{text[-TAIL_CHARS:]}"
    )


def shorten_old_results(results: list[dict[str, Any]]) -> None:
    """Shorten all but the newest `results` in place when they total too much.

    `results` are the engine's own message dicts, oldest first. Only string
    `content` is touched: a list carries pictures the model asked to see.
    """
    texts = [r for r in results if isinstance(r.get("content"), str)]
    total = sum(len(r["content"]) for r in texts)
    if total <= _budget():
        return
    for result in texts[:-KEEP_NEWEST]:
        result["content"] = _shorten(result["content"])
    after = sum(len(r["content"]) for r in texts)
    if after < total:
        log.info(f"Shortened older tool results: {total} -> {after} characters.")
