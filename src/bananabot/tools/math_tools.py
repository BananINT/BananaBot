"""
tools/math_tools.py — Mathematical and computational tools for BananaBot.
"""
from __future__ import annotations
import math
from bananabot.expressions import evaluate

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

# List of tools to be exported by this module
TOOLS = [calculate]
