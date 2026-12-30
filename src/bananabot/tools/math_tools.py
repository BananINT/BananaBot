"""
tools/math_tools.py — Mathematical and computational tools for BananaBot.
"""
from __future__ import annotations
import math
import re
import secrets
from bananabot.rendering.expressions import evaluate

# A model asked to "roll a d20" or "pick a winner" picks one itself, and a
# language model's idea of random is the same few answers every time.
_rng = secrets.SystemRandom()
_DICE_TERM = re.compile(r"([+-]?)\s*(?:(\d*)d(\d+|%)|(\d+))", re.IGNORECASE)
_MAX_DICE = 100
_MAX_SIDES = 1000

def calculate(expression: str) -> str:
    """
    Evaluates a mathematical expression.
    Supported: basic arithmetic (+, -, *, /), powers (**), functions (abs, round, min, max, pow, sqrt), and constants like pi.
    Example: "2 + 2 * (10 / 5)"

    Args:
        expression: The mathematical expression to evaluate (e.g. '2 + 2 * (10 / 5)', 'sqrt(16) * pi').
    """
    try:
        functions = {name: value for name, value in vars(math).items()
                     if not name.startswith("_") and callable(value)}
        functions.update(abs=abs, round=round, min=min, max=max, sum=sum, pow=pow)
        result = evaluate(expression, {"pi": math.pi, "e": math.e, "tau": math.tau}, functions)
        return str(result)
    except Exception as e:
        return f"Error: evaluating expression: {e}"

def roll_dice(dice: str = "1d6") -> str:
    """
    Roll dice for real (never make a roll up). Standard notation, e.g. '1d20', '2d6+3', '4d6-1', 'd100'.

    Args:
        dice: Dice notation; several terms may be added or subtracted ('1d20+1d4+2').
    """
    spec = (dice or "1d6").replace(" ", "")
    terms = list(_DICE_TERM.finditer(spec))
    if not terms or "".join(t.group(0) for t in terms) != spec:
        return f"Error: '{dice}' isn't dice notation. Use e.g. '2d6+3'."
    total, shown, count = 0, [], 0
    for term in terms:
        sign = -1 if term.group(1) == "-" else 1
        if term.group(4) is not None:
            total += sign * int(term.group(4))
            shown.append(f"{term.group(1) or '+'}{term.group(4)}")
            continue
        n = int(term.group(2) or 1)
        sides = 100 if term.group(3) == "%" else int(term.group(3))
        count += n
        if n < 1 or sides < 2 or count > _MAX_DICE or sides > _MAX_SIDES:
            return f"Error: at most {_MAX_DICE} dice of 2 to {_MAX_SIDES} sides."
        rolls = [_rng.randint(1, sides) for _ in range(n)]
        total += sign * sum(rolls)
        shown.append(f"{term.group(1) or '+'}{n}d{sides} {rolls}")
    return f"{dice}: {' '.join(shown).lstrip('+')} = {total}"


def pick_random(options: list[str], count: int = 1) -> str:
    """
    Pick at random, for real: a coin flip (['heads', 'tails']), a winner, a name from a list, who goes first.
    For several coin flips at once, use roll_dice('5d2') instead.

    Args:
        options: The choices to pick from.
        count: How many distinct picks to make (default 1).
    """
    pool = [str(o).strip() for o in (options or []) if str(o).strip()]
    if not pool:
        return "Error: give at least one option to pick from."
    try:
        k = max(1, int(count))
    except (TypeError, ValueError):
        k = 1
    picks = _rng.sample(pool, min(k, len(pool)))
    note = f" (only {len(pool)} options)" if k > len(pool) else ""
    return f"Picked from {len(pool)}: " + ", ".join(picks) + note


# List of tools to be exported by this module
TOOLS = [calculate, roll_dice, pick_random]
