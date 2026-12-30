"""
tools/skill_tools.py — reading a skill the admin wrote (skills.py).

The names and descriptions are listed with the tools (answer.build_tool_guidance);
this hands over the instructions of one of them.
"""
from __future__ import annotations

from typing import Callable

from bananabot.knowledge.skills import enabled_skills


async def Skill(name: str) -> str:
    """Get the instructions of a skill: text the admin wrote for one kind of request.

    Args:
        name: The skill's name.
    """
    skills = enabled_skills()
    wanted = str(name).strip().lstrip("!").lower()
    for skill in skills:
        if skill.name == wanted:
            return skill.instructions
    if not skills:
        return "Error: no skill is switched on."
    return f"Error: no skill named '{name}'. The skills are: {', '.join(s.name for s in skills)}."


def skill_list() -> str:
    """One line per enabled skill."""
    return "\n".join(f"- {s.name}: {s.description}" for s in enabled_skills())


def listing_skills() -> Callable:
    """`Skill` with the list in its own description, for the live voice model,
    whose prompt has no tool section to put it in."""
    async def listed(name: str) -> str:
        return await Skill(name)

    listed.__name__ = "Skill"
    listed.__doc__ = f"{Skill.__doc__.rstrip()}\n\nThe skills:\n{skill_list()}\n"
    return listed
