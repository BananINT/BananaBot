"""
skills.py — instructions the admin writes for one kind of request.

A skill is a name, a one-line description and the instructions themselves. A
person calls one by typing `!name` (core.py, answer.py) and the model reads
one with the `Skill` tool (tools/skill_tools.py). It is text only: it grants
no access, so approvals, admin checks and tool filters stay as they are.

They live under `skills` in config.json and are read from there on every use,
so what the dashboard saved is what the next message gets.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

from bananabot.interfaces.errors import FieldError
from bananabot.log import get_logger
from bananabot.interfaces.errors import SaveFailed
from bananabot.settings.persisted_state import load_dict, modify_checked
from bananabot.interfaces.messages import Message, User

log = get_logger(__name__)

_KEY = "skills"

MAX_DESCRIPTION_CHARS = 200
MAX_INSTRUCTIONS_CHARS = 20_000

_NAME = re.compile(r"[a-z0-9][a-z0-9_-]{0,31}")

@dataclass(frozen=True)
class Skill:
    name: str
    description: str
    instructions: str
    enabled: bool = True


def _is_command(name: str) -> bool:
    from bananabot.commands import builtin, spec  # noqa: F401 — builtin registers them

    return spec.get(name) is not None


def _parse(name: str, raw: object) -> Skill | None:
    """A stored entry, or None for one somebody's hand edit broke."""
    if not _NAME.fullmatch(name) or not isinstance(raw, dict):
        return None
    description, instructions = raw.get("description"), raw.get("instructions")
    if not isinstance(description, str) or not isinstance(instructions, str) or not instructions.strip():
        return None
    enabled = raw.get("enabled", True)
    if not isinstance(enabled, bool):
        return None
    # The description is one line wherever it is listed.
    return Skill(name, " ".join(description.split()), instructions, enabled)


def list_skills() -> list[Skill]:
    """Every readable skill, by name."""
    stored = load_dict(_KEY)
    found = (_parse(name, stored[name]) for name in sorted(stored))
    return [skill for skill in found if skill is not None]


def enabled_skills() -> list[Skill]:
    return [skill for skill in list_skills() if skill.enabled]


def get_skill(name: str) -> Skill | None:
    return _parse(name, load_dict(_KEY).get(name))


def _modify(change) -> None:
    """Patch the stored skills under the write lock, so one edit can't lose
    another; entries this code can't read are kept as they are."""
    def patch(current: object) -> dict:
        if current is not None and not isinstance(current, dict):
            raise SaveFailed("The skills in config.json can't be read; fix or remove them first.")
        skills = dict(current or {})
        change(skills)
        return skills

    modify_checked(_KEY, patch)


def save_skill(name: str, description: str, instructions: str, *, new: bool) -> Skill:
    """Create a skill, or change the one called `name` (its switch is kept).
    FieldError names what is wrong; SaveFailed means nothing was written."""
    name = name.strip().lower()
    if not _NAME.fullmatch(name):
        raise FieldError("name", "The name must be 1 to 32 letters, digits, - or _, starting with a letter or digit.")
    if new and _is_command(name):
        raise FieldError("name", f"!{name} is a command of the bot; choose another name.")
    description = description.strip()
    if not description:
        raise FieldError("description", "Say in one line what the skill is for.")
    if len(description.splitlines()) > 1:
        raise FieldError("description", "The description must be a single line.")
    if len(description) > MAX_DESCRIPTION_CHARS:
        raise FieldError("description", f"The description can be {MAX_DESCRIPTION_CHARS} characters at most.")
    # A browser sends line breaks as two characters; count them as one.
    instructions = instructions.replace("\r\n", "\n").strip()
    if not instructions:
        raise FieldError("instructions", "Write the instructions.")
    if len(instructions) > MAX_INSTRUCTIONS_CHARS:
        raise FieldError("instructions", f"The instructions can be {MAX_INSTRUCTIONS_CHARS} characters at most.")

    def change(skills: dict) -> None:
        if new and name in skills:
            raise FieldError("name", f"A skill named {name} already exists; edit it instead.")
        if not new and name not in skills:
            raise FieldError("name", f"There is no skill named {name} any more.")
        old = _parse(name, skills.get(name))
        skills[name] = {
            "description": description, "instructions": instructions,
            "enabled": old.enabled if old else True,
        }

    _modify(change)
    log.info(f"Skill '{name}' saved by admin.")
    return get_skill(name)


def delete_skill(name: str) -> bool:
    """Remove a skill; False when there was none."""
    found = False

    def change(skills: dict) -> None:
        nonlocal found
        found = skills.pop(name, None) is not None

    _modify(change)
    if found:
        log.info(f"Skill '{name}' deleted by admin.")
    return found


def set_skill_enabled(name: str, enabled: bool) -> bool:
    """Switch a skill on or off; False when there is no readable one."""
    found = False

    def change(skills: dict) -> None:
        nonlocal found
        found = _parse(name, skills.get(name)) is not None
        if found:
            skills[name] = {**skills[name], "enabled": enabled}

    _modify(change)
    if found:
        log.info(f"Skill '{name}' {'enabled' if enabled else 'disabled'} by admin.")
    return found


# ── Calling one with `!name` ──────────────────────────────────────────────────

def invocable_skills() -> list[Skill]:
    """The skills a person can call by typing `!name` right now."""
    skills = enabled_skills()
    if not skills:
        return []
    from bananabot.tools.families import is_family_enabled

    if not is_family_enabled("skills"):
        return []
    return [skill for skill in skills if not _is_command(skill.name)]


def called_skill(message: Message, me: User) -> Skill | None:
    """The skill `message` calls: `!name …`, possibly after a mention of us."""
    text = message.text.strip()
    # A server may show us under a nickname, which only the mention carries.
    names = {me.name, *(m.name for m in message.mentions if m.id == me.id)}
    spellings = [rf"<@!?{re.escape(me.id.rpartition(':')[2])}>"]
    spellings += [rf"@{re.escape(n)}(?!\w)" for n in sorted(names, key=len, reverse=True) if n]
    text = re.sub(rf"^(?:{'|'.join(spellings)})\s*", "", text)
    match = re.match(r"!([A-Za-z0-9_-]+)(?!\S)", text)
    if match is None:
        return None
    name = match.group(1).lower()
    return next((skill for skill in invocable_skills() if skill.name == name), None)


def quiet(text: str) -> str:
    """`text` for showing in a chat: an @ in a description must not ping."""
    return text.replace("@", "@\u200b")
