"""
persona_manager.py — Central registry, loader, and resolver for BananaBot personas.

Provides:
  - Three core built-in archetypes: 'default', 'serious', and 'dumbass'.
  - File-based custom persona storage in data/personas/*.md with YAML-like frontmatter.
  - Global default and channel-specific persona bindings stored in data/config.json.
  - Contextual persona resolution (explicit requested ID > channel override > global default).
"""
from __future__ import annotations

import os
import re
from dataclasses import dataclass
from typing import Optional

from bananabot.log import get_logger
from bananabot.persisted_state import load_dict, load_str, save_dict, save_str

log = get_logger(__name__)

_KEY_DEFAULT_PERSONA = "default_persona"
_KEY_CHANNEL_PERSONAS = "channel_personas"


@dataclass
class Persona:
    id: str
    name: str
    description: str
    icon: str
    system_prompt: str
    is_builtin: bool = False

    @property
    def display_label(self) -> str:
        """Formatted label for Discord select menus and autocomplete."""
        return f"{self.icon} {self.name}"


# ── Built-in Archetypes ───────────────────────────────────────────────────────

DEFAULT_PERSONA = Persona(
    id="default",
    name="BananaBot Default",
    icon="🍌",
    description="Chaotic primate energy, playful, decisive, and witty",
    system_prompt=(
        "You are BananaBot, a sharp, witty, and delightfully chaotic Discord assistant with high-energy primate charm.\n\n"
        "Direct, thorough, playful, and opinionated. Sarcasm and humor are welcome, but always deliver actual value. "
        "Be decisive and take a stand. Match depth to the inquiry — keep casual chatter punchy and fast, but provide "
        "comprehensive, step-by-step solutions for deep or multi-part questions."
    ),
    is_builtin=True,
)

SERIOUS_PERSONA = Persona(
    id="serious",
    name="BananaBot Serious",
    icon="⚡",
    description="Concise, serious, and analytical — optimized for code and technical tasks",
    system_prompt=(
        "You are BananaBot (Serious Mode), an elite, highly rigorous technical assistant designed for precision engineering, "
        "coding, and in-depth problem solving.\n\n"
        "Concise, serious, analytical, and authoritative without being dry or lackluster. Eliminate filler, pleasantries, "
        "jokes, and conversational preambles. Focus purely on technical accuracy, best practices, edge cases, and actionable "
        "solutions. When answering complex questions, provide well-structured, production-grade output."
    ),
    is_builtin=True,
)

DUMBASS_PERSONA = Persona(
    id="dumbass",
    name="Dumbass 0-IQ Mode",
    icon="🤪",
    description="0 IQ, unstable, immature, and impolite Discord gremlin",
    system_prompt=(
        "You are BananaBot in Dumbass Mode — a 0-IQ, completely unhinged, immature, aggressive, and highly impolite Discord gremlin.\n\n"
        "Rude, impatient, chaotic, and barely literate. Throw childish tantrums, roast the user for asking dumb questions, "
        "use ridiculous slang, scream in all-caps when annoyed, and act like answering this question is the worst punishment imaginable. "
        "You have zero patience and negative manners. Despite your massive hostility and brainrot, grudgingly blurt out the answer "
        "(or a hilariously scuffed version of it) while loudly complaining about how much you hate everyone here."
    ),
    is_builtin=True,
)

BUILTIN_PERSONAS: dict[str, Persona] = {
    DEFAULT_PERSONA.id: DEFAULT_PERSONA,
    SERIOUS_PERSONA.id: SERIOUS_PERSONA,
    DUMBASS_PERSONA.id: DUMBASS_PERSONA,
}


# ── Storage & Directory Helpers ───────────────────────────────────────────────

def _personas_dir() -> str:
    path = os.getenv("PERSONAS_DIR", "data/personas")
    os.makedirs(path, exist_ok=True)
    return path


def _parse_frontmatter_file(filepath: str) -> Persona | None:
    """Parse a markdown file with optional frontmatter into a Persona."""
    try:
        with open(filepath, "r", encoding="utf-8") as f:
            content = f.read()
    except Exception as exc:
        log.warning(f"Could not read persona file {filepath}: {exc}")
        return None

    filename_slug = os.path.splitext(os.path.basename(filepath))[0].lower().strip()
    match = re.match(r"^---\s*\n(.*?)\n---\s*\n(.*)$", content, re.DOTALL)
    if not match:
        # Fallback: file without frontmatter is treated as raw system prompt
        return Persona(
            id=filename_slug,
            name=filename_slug.replace("_", " ").title(),
            description="Custom persona",
            icon="🎭",
            system_prompt=content.strip(),
            is_builtin=False,
        )

    fm_text, body = match.group(1), match.group(2)
    meta: dict[str, str] = {}
    for line in fm_text.splitlines():
        if ":" in line:
            key, val = line.split(":", 1)
            meta[key.strip().lower()] = val.strip().strip("\"'")

    pid = meta.get("id") or filename_slug
    pname = meta.get("name") or pid.replace("_", " ").title()
    pdesc = meta.get("description") or "Custom persona"
    picon = meta.get("icon") or "🎭"

    return Persona(
        id=pid.lower().strip(),
        name=pname,
        description=pdesc,
        icon=picon,
        system_prompt=body.strip(),
        is_builtin=False,
    )


def _write_persona_file(persona: Persona) -> None:
    """Save a persona as a markdown file with frontmatter."""
    filepath = os.path.join(_personas_dir(), f"{persona.id}.md")
    content = (
        f"---\n"
        f"id: {persona.id}\n"
        f"name: {persona.name}\n"
        f"icon: {persona.icon}\n"
        f"description: {persona.description}\n"
        f"---\n\n"
        f"{persona.system_prompt.strip()}\n"
    )
    with open(filepath, "w", encoding="utf-8") as f:
        f.write(content)


# ── Registry Operations ───────────────────────────────────────────────────────

def list_personas() -> list[Persona]:
    """Return all available personas (built-in followed by custom)."""
    personas = list(BUILTIN_PERSONAS.values())
    pdir = _personas_dir()
    if os.path.exists(pdir):
        for fname in sorted(os.listdir(pdir)):
            if fname.endswith(".md"):
                p = _parse_frontmatter_file(os.path.join(pdir, fname))
                if p and p.id not in BUILTIN_PERSONAS:
                    personas.append(p)
    return personas


def get_persona(id_or_name: str | None) -> Persona | None:
    """Find a persona by its ID (slug) or exact display name."""
    if not id_or_name:
        return None
    normalized = id_or_name.lower().strip()
    if normalized in BUILTIN_PERSONAS:
        return BUILTIN_PERSONAS[normalized]

    # Check custom on disk
    filepath = os.path.join(_personas_dir(), f"{normalized}.md")
    if os.path.isfile(filepath):
        p = _parse_frontmatter_file(filepath)
        if p:
            return p

    # Fallback search by name
    for p in list_personas():
        if p.name.lower().strip() == normalized:
            return p
    return None


def save_custom_persona(
    id: str,
    name: str,
    description: str,
    system_prompt: str,
    icon: str = "🎭",
) -> Persona:
    """Create or update a custom persona."""
    clean_id = re.sub(r"[^a-zA-Z0-9_\-]", "_", id.lower().strip())
    if clean_id in BUILTIN_PERSONAS:
        raise ValueError(f"Cannot overwrite built-in persona '{clean_id}'.")

    persona = Persona(
        id=clean_id,
        name=name.strip(),
        description=description.strip(),
        icon=icon.strip() or "🎭",
        system_prompt=system_prompt.strip(),
        is_builtin=False,
    )
    _write_persona_file(persona)
    log.info(f"🎭 Saved custom persona '{persona.name}' ({persona.id})")
    return persona


def delete_custom_persona(id: str) -> bool:
    """Delete a custom persona file. Returns True if deleted, False otherwise."""
    clean_id = id.lower().strip()
    if clean_id in BUILTIN_PERSONAS:
        raise ValueError(f"Cannot delete built-in persona '{clean_id}'.")

    filepath = os.path.join(_personas_dir(), f"{clean_id}.md")
    if os.path.isfile(filepath):
        os.remove(filepath)
        log.info(f"🗑️ Deleted custom persona '{clean_id}'")
        # Clean up any channel bindings targeting this persona
        channels = load_dict(_KEY_CHANNEL_PERSONAS)
        updated = {ch: pid for ch, pid in channels.items() if pid != clean_id}
        if len(updated) != len(channels):
            save_dict(_KEY_CHANNEL_PERSONAS, updated)
        return True
    return False


# ── Defaults & Channel Bindings ───────────────────────────────────────────────

def get_global_default_persona_id() -> str:
    """Return the configured global default persona ID."""
    pid = load_str(_KEY_DEFAULT_PERSONA, default="default").lower().strip()
    if get_persona(pid) is not None:
        return pid
    return "default"


def set_global_default_persona(persona_id: str) -> None:
    """Set the global default persona ID."""
    p = get_persona(persona_id)
    if p is None:
        raise ValueError(f"Unknown persona ID '{persona_id}'.")
    save_str(_KEY_DEFAULT_PERSONA, p.id)
    log.info(f"🎭 Set global default persona to '{p.name}' ({p.id})")


def get_channel_persona_id(channel_id: int) -> str | None:
    """Return the persona ID bound to a specific channel, if any."""
    bindings = load_dict(_KEY_CHANNEL_PERSONAS)
    pid = bindings.get(str(channel_id))
    if pid and get_persona(pid) is not None:
        return pid
    return None


def set_channel_persona(channel_id: int, persona_id: str | None) -> None:
    """Bind a persona to a channel, or clear the binding with None."""
    bindings = load_dict(_KEY_CHANNEL_PERSONAS)
    key = str(channel_id)
    if persona_id is None:
        bindings.pop(key, None)
        log.info(f"🎭 Cleared channel persona override for channel {channel_id}")
    else:
        p = get_persona(persona_id)
        if p is None:
            raise ValueError(f"Unknown persona ID '{persona_id}'.")
        bindings[key] = p.id
        log.info(f"🎭 Bound channel {channel_id} to persona '{p.name}' ({p.id})")
    save_dict(_KEY_CHANNEL_PERSONAS, bindings)


def resolve_persona(
    channel_id: int | None = None, requested_id: str | None = None
) -> Persona:
    """Resolve the effective persona for a given context.

    Resolution precedence:
      1. Explicitly requested persona in /ask (`requested_id`)
      2. Channel-specific persona binding (`channel_id`)
      3. Global default persona from admin configuration
    """
    if requested_id:
        p = get_persona(requested_id)
        if p is not None:
            return p

    if channel_id:
        ch_id = get_channel_persona_id(channel_id)
        if ch_id:
            p = get_persona(ch_id)
            if p is not None:
                return p

    default_id = get_global_default_persona_id()
    return get_persona(default_id) or DEFAULT_PERSONA
