"""Bounded arithmetic over an explicit AST; never compile or eval user text."""
from __future__ import annotations

import ast
import math
import operator
from typing import Any, Callable

MAX_BITS = 4096
MAX_EXPONENT = 1000
_BINARY = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
           ast.Div: operator.truediv, ast.FloorDiv: operator.floordiv, ast.Mod: operator.mod}


def evaluate(
    expression: str, names: dict[str, Any], functions: dict[str, Callable], *, allow_gaps: bool = False,
) -> Any:
    if not isinstance(expression, str) or len(expression) > 4096:
        raise ValueError("Expression must be at most 4096 characters")
    tree = ast.parse(expression, mode="eval")
    if sum(1 for _ in ast.walk(tree)) > 128:
        raise ValueError("Expression is too complex")

    def bounded(value):
        if isinstance(value, bool):
            raise ValueError("Only numeric values are supported")
        if isinstance(value, int):
            if value.bit_length() > MAX_BITS:
                raise ValueError("Integer result is too large")
        elif isinstance(value, float):
            if not math.isfinite(value):
                raise ValueError("Result must be finite")
        elif isinstance(value, (list, tuple)):
            for item in value:
                bounded(item)
        else:
            import numpy as np
            if not isinstance(value, np.ndarray) or value.size > 16384 or not (
                allow_gaps or np.isfinite(value).all()
            ):
                raise ValueError("Invalid or oversized numeric array")
        return value

    def visit(node, depth=0):
        if depth > 20:
            raise ValueError("Expression is nested too deeply")
        def walk(child):
            return visit(child, depth + 1)
        if isinstance(node, ast.Constant) and type(node.value) in (int, float):
            return bounded(node.value)
        if isinstance(node, ast.Name) and node.id in names:
            return bounded(names[node.id])
        if isinstance(node, (ast.List, ast.Tuple)):
            return bounded([walk(item) for item in node.elts])
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
            value = walk(node.operand)
            return bounded(value if isinstance(node.op, ast.UAdd) else -value)
        if isinstance(node, ast.BinOp):
            left, right = walk(node.left), walk(node.right)
            if isinstance(left, (list, tuple)) or isinstance(right, (list, tuple)):
                raise ValueError("Sequence arithmetic is not supported")
            if isinstance(node.op, ast.Pow):
                if not isinstance(right, (int, float)) or abs(right) > MAX_EXPONENT:
                    raise ValueError("Exponent is too large")
                if isinstance(left, int) and right > 0 and left.bit_length() * right > MAX_BITS:
                    raise ValueError("Power result is too large")
                return bounded(operator.pow(left, right))
            operation = _BINARY.get(type(node.op))
            if operation:
                return bounded(operation(left, right))
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            name = node.func.id
            if name not in functions or node.keywords or len(node.args) > 16:
                raise ValueError("Unsupported function or arguments")
            args = [walk(arg) for arg in node.args]
            if name in ("factorial", "comb", "perm") and any(
                type(arg) is not int or not 0 <= arg <= 1000 for arg in args
            ):
                raise ValueError("Combinatorial arguments must be integers from 0 to 1000")
            if name == "pow":
                if len(args) != 2:
                    raise ValueError("pow expects two arguments")
                return visit(ast.BinOp(node.args[0], ast.Pow(), node.args[1]), depth + 1)
            if name == "round" and len(args) == 2 and abs(args[1]) > 1000:
                raise ValueError("Rounding precision is too large")
            return bounded(functions[name](*args))
        raise ValueError(f"Unsupported expression syntax: {type(node).__name__}")

    return visit(tree.body)
