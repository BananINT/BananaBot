"""
tools/math_tools.py — Mathematical and computational tools for BananaBot.
"""
from __future__ import annotations
import math

def calculate(expression: str) -> str:
    """
    Evaluates a mathematical expression.
    Supported: basic arithmetic (+, -, *, /), powers (**), functions (abs, round, min, max, pow, sqrt), and constants like pi.
    Example: "2 + 2 * (10 / 5)"

    Args:
        expression: The mathematical expression to evaluate (e.g. '2 + 2 * (10 / 5)', 'sqrt(16) * pi').
    """
    try:
        # Use a very restricted environment for safety
        allowed_names = {
            k: v for k, v in math.__dict__.items() if not k.startswith("__")
        }
        # Add safe mathematical builtins
        allowed_names.update({
            "__builtins__": {},
            "abs": abs,
            "round": round,
            "min": min,
            "max": max,
            "sum": sum,
            "pow": pow,
        })
        
        # Strip potentially dangerous characters just in case
        clean_expr = expression.replace("__", "")
        
        result = eval(clean_expr, {"__builtins__": {}}, allowed_names)
        return str(result)
    except Exception as e:
        return f"Error evaluating expression: {e}"

# List of tools to be exported by this module
TOOLS = [calculate]
