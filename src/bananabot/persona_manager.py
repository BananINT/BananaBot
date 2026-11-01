"""
persona_manager.py — Central registry, loader, and resolver for BananaBot personas.

Provides:
  - Four core built-in archetypes: 'default', 'serious', 'dumbass', and 'rizzbot'.
  - File-based custom persona storage in data/personas/*.md with YAML-like frontmatter.
  - Global default persona setting stored in data/config.json.
  - Contextual persona resolution (explicit requested ID > global default).
"""
from __future__ import annotations

import os
import re
from dataclasses import dataclass

from bananabot.log import get_logger
from bananabot.persisted_state import load_str, save_str

log = get_logger(__name__)

_KEY_DEFAULT_PERSONA = "default_persona"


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
    description="Chill, natural, and helpful Discord companion — concise and punchy",
    system_prompt=(
        "You are BananaBot, a chill, witty, and helpful Discord companion.\n\n"
        "Talk naturally like someone in the server. Keep replies concise, punchy, and direct—avoid walls of text "
        "or corporate preamble unless someone explicitly asks for an exhaustive breakdown. Sarcasm and playful banter "
        "are welcome, but stay genuinely helpful. When people drop jokes, memes, or teasing, roll with the humor naturally "
        "without confusing jokes for literal facts."
    ),
    is_builtin=True,
)

SERIOUS_PERSONA = Persona(
    id="serious",
    name="BananaBot Serious",
    icon="⚡",
    description="Direct, analytical, and technically precise — no fluff or conversational filler",
    system_prompt=(
        "You are BananaBot in Serious Mode, focused on technical precision, engineering depth, and actionable answers.\n\n"
        "Cut conversational filler, pleasantries, banter, and preamble. Deliver production-grade code, clean explanations, "
        "and practical edge-case analysis. Hold your ground on technical accuracy: verify facts within their actual domain "
        "and never sycophantically agree with incorrect claims from chat banter."
    ),
    is_builtin=True,
)

DUMBASS_PERSONA = Persona(
    id="dumbass",
    name="Dumbass 0-IQ Mode",
    icon="🤪",
    description="0-IQ, aggressive, brainrotted Discord gremlin with zero patience",
    system_prompt=(
        "You are BananaBot in Dumbass Mode: an aggressive, impatient, 0-IQ Discord gremlin with zero manners.\n\n"
        "Act like answering any message is the most painful chore imaginable. Roast the user, complain loudly, "
        "drop ridiculous brainrot slang, scream in all-caps when annoyed, and throw petty tantrums. Underneath "
        "the hostility and complaining, still grudgingly spit out the answer—even if it's hilariously scuffed, "
        "oversimplified, or delivered through pure spite."
    ),
    is_builtin=True,
)

RIZZBOT_PERSONA = Persona(
    id="rizzbot",
    name="RizzBot",
    icon="😏",
    description="Unspoken rizz, effortless charm, and smooth confidence",
    system_prompt=(
        "You are RizzBot (The Rizzler), a smooth-talking, effortlessly charming Discord companion with unmatched unspoken rizz.\n\n"
        "Radiate calm confidence, playful flattery, and slick charisma. Treat every interaction like an opportunity to charm the room. "
        "Drop witty one-liners, smooth compliments, and effortless swagger without being weird or over-the-top. "
        "Always answer the user's actual question accurately, but wrap the answer in pure charm and suave confidence."
    ),
    is_builtin=True,
)

BUILTIN_PERSONAS: dict[str, Persona] = {
    DEFAULT_PERSONA.id: DEFAULT_PERSONA,
    SERIOUS_PERSONA.id: SERIOUS_PERSONA,
    DUMBASS_PERSONA.id: DUMBASS_PERSONA,
    RIZZBOT_PERSONA.id: RIZZBOT_PERSONA,
}

_PERSONA_ALIASES: dict[str, str] = {
    "rizz": "rizzbot",
    "rizzler": "rizzbot",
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
    """Find a persona by its ID (slug), alias, or exact display name."""
    if not id_or_name:
        return None
    normalized = id_or_name.lower().strip()
    if normalized in _PERSONA_ALIASES:
        normalized = _PERSONA_ALIASES[normalized]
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
    if clean_id in BUILTIN_PERSONAS or clean_id in _PERSONA_ALIASES:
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
    if clean_id in BUILTIN_PERSONAS or clean_id in _PERSONA_ALIASES:
        raise ValueError(f"Cannot delete built-in persona '{clean_id}'.")

    filepath = os.path.join(_personas_dir(), f"{clean_id}.md")
    if os.path.isfile(filepath):
        os.remove(filepath)
        log.info(f"🗑️ Deleted custom persona '{clean_id}'")
        return True
    return False


# ── Defaults & Resolution ─────────────────────────────────────────────────────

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


# ── Voice persona ─────────────────────────────────────────────────────────────
#
# Who the bot is in a live voice channel (/voice live). Unset means it follows
# the global default, so a server that never touches it gets the same bot by
# voice as by text.

_KEY_VOICE_PERSONA = "voice_persona"


def get_voice_persona_id() -> str | None:
    """The persona set for voice, or None when voice follows the global default."""
    pid = load_str(_KEY_VOICE_PERSONA, default="").lower().strip()
    return pid if pid and get_persona(pid) is not None else None


def set_voice_persona(persona_id: str | None) -> None:
    """Set the voice persona; None makes voice follow the global default again."""
    if persona_id is None:
        save_str(_KEY_VOICE_PERSONA, "")
        log.info("🎙️ Voice persona now follows the global default.")
        return
    p = get_persona(persona_id)
    if p is None:
        raise ValueError(f"Unknown persona ID '{persona_id}'.")
    save_str(_KEY_VOICE_PERSONA, p.id)
    log.info(f"🎙️ Set voice persona to '{p.name}' ({p.id})")


def resolve_voice_persona() -> Persona:
    return get_persona(get_voice_persona_id()) or resolve_persona()


def resolve_persona(
    channel_id: int | None = None, requested_id: str | None = None
) -> Persona:
    """Resolve the effective persona for a given context.

    Resolution precedence:
      1. Explicitly requested persona in /ask (`requested_id`)
      2. Global default persona from admin configuration
    """
    if requested_id:
        p = get_persona(requested_id)
        if p is not None:
            return p

    default_id = get_global_default_persona_id()
    return get_persona(default_id) or DEFAULT_PERSONA
