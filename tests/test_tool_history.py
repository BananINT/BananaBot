"""Old tool results are shortened once a tool chain gets long."""
from __future__ import annotations

from bananabot.settings.config import config
from bananabot.engines import tool_history
from bananabot.engines.tool_history import KEEP_NEWEST, shorten_old_results


def _results(count: int, size: int) -> list[dict]:
    return [{"role": "tool", "content": f"start{i}" + "x" * size + f"end{i}"} for i in range(count)]


def test_under_budget_is_left_alone():
    results = _results(3, 1000)
    before = [r["content"] for r in results]
    shorten_old_results(results)
    assert [r["content"] for r in results] == before


def test_over_budget_keeps_the_newest_whole_and_the_ends_of_the_rest():
    results = _results(10, 8000)
    before = [r["content"] for r in results]
    shorten_old_results(results)
    assert [r["content"] for r in results[-KEEP_NEWEST:]] == before[-KEEP_NEWEST:]
    old = results[0]["content"]
    assert old.startswith("start0") and old.endswith("end0") and "left out" in old and len(old) < 2000
    again = [r["content"] for r in results]
    shorten_old_results(results)
    assert [r["content"] for r in results] == again


def test_pictures_are_never_touched():
    picture = {"content": [{"type": "text", "text": "x" * 90_000}, {"type": "image"}]}
    shorten_old_results([picture, *_results(10, 8000)])
    assert len(picture["content"][0]["text"]) == 90_000


def test_a_small_context_window_lowers_the_budget(monkeypatch):
    monkeypatch.setattr(config, "context_length", 4000)
    assert tool_history._budget() == 8000
