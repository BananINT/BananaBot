"""tools/todo_tools.py — a to-do list the model keeps for itself on long tasks."""
from __future__ import annotations

from typing import Annotated, Literal, TypedDict

_MARKS = {"completed": "[x]", "in_progress": "[>]", "pending": "[ ]"}


class Todo(TypedDict):
    content: Annotated[str, "The step, in a few words"]
    status: Literal["pending", "in_progress", "completed"]


def TodoWrite(todos: list[Todo]) -> str:
    """
    Keep a to-do list for a task that takes three or more steps, so none is
    forgotten. Send the whole list each time, with every step's current status:
    once when you start, then again as each step is finished. Not for simple
    questions. Only you see it.

    Args:
        todos: Every step in order. One at a time is in_progress.
    """
    steps = []
    for item in todos if isinstance(todos, list) else []:
        if isinstance(item, str):
            item = {"content": item}
        if isinstance(item, dict) and (text := str(item.get("content") or item.get("task") or item.get("title") or "").strip()):
            status = str(item.get("status") or "pending").strip().lower().replace(" ", "_")
            steps.append((text, status if status in _MARKS else "completed" if status == "done" else "pending"))
    if not steps:
        return "Error: give the steps as a list, each with content and status."
    left = [text for text, status in steps if status != "completed"]
    lines = [f"{_MARKS[status]} {text}" for text, status in steps]
    end = f"{len(left)} left. Next: {left[0]}" if left else "All done: write your reply."
    return "\n".join([*lines, "", end])
