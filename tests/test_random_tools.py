"""
tests/test_random_tools.py — roll_dice and pick_random (tools/math_tools.py).

"Roll a d20", "flip a coin", "pick a winner": a model answering these itself
is not random, so they're tools backed by a real RNG.
"""
from __future__ import annotations

import os
import re

os.environ.setdefault("DISCORD_TOKEN", "x")
os.environ.setdefault("ADMIN_USER_ID", "1")

from bananabot.engines.payloads import describe_tool  # noqa: E402
from bananabot.tools import ALL_TOOLS  # noqa: E402
from bananabot.tools import math_tools  # noqa: E402
from bananabot.tools.math_tools import pick_random, roll_dice  # noqa: E402


class _Fixed:
    """Stands in for the RNG: every die shows its maximum."""

    def randint(self, low: int, high: int) -> int:
        return high

    def sample(self, pool, k):
        return list(reversed(pool))[:k]


def test_dice_notation_adds_up(monkeypatch):
    monkeypatch.setattr(math_tools, "_rng", _Fixed())
    assert roll_dice("2d6+3").endswith("= 15")
    assert roll_dice("1d20 + 1d4 - 2").endswith("= 22")
    assert roll_dice("d%").endswith("= 100")
    assert "[6, 6]" in roll_dice("2d6")


def test_rolls_stay_in_range():
    for _ in range(200):
        total = int(re.search(r"= (-?\d+)$", roll_dice("3d6")).group(1))
        assert 3 <= total <= 18


def test_bad_dice_are_refused_not_guessed():
    assert roll_dice("banana").startswith("Error")
    assert roll_dice("2d6 and a d8").startswith("Error")
    assert roll_dice("5000d6").startswith("Error")
    assert roll_dice("1d1").startswith("Error")


def test_pick_random(monkeypatch):
    monkeypatch.setattr(math_tools, "_rng", _Fixed())
    assert pick_random(["heads", "tails"]) == "Picked from 2: tails"
    assert pick_random(["Ann", "Bo", " ", "Cy"], count=2) == "Picked from 3: Cy, Bo"
    assert "only 2 options" in pick_random(["a", "b"], count=5)
    assert pick_random([]).startswith("Error")


def test_random_tools_are_offered_with_math():
    assert roll_dice in ALL_TOOLS and pick_random in ALL_TOOLS
    schema = describe_tool(pick_random)
    assert schema.parameters["properties"]["options"]["type"] == "array"
    assert "options" in schema.parameters["required"]
