"""
tests/test_persona_manager.py — Unit tests for persona_manager registry, storage, and resolution.
"""
from __future__ import annotations

import os
import tempfile
import pytest

os.environ.setdefault("DISCORD_TOKEN", "x")
os.environ.setdefault("ADMIN_USER_ID", "1")

from bananabot.persona_manager import (
    BUILTIN_PERSONAS,
    DEFAULT_PERSONA,
    DUMBASS_PERSONA,
    RIZZBOT_PERSONA,
    SERIOUS_PERSONA,
    delete_custom_persona,
    get_global_default_persona_id,
    get_persona,
    list_personas,
    resolve_persona,
    save_custom_persona,
    set_global_default_persona,
)


def test_builtin_personas_loaded():
    assert len(BUILTIN_PERSONAS) == 4
    assert DEFAULT_PERSONA.id in BUILTIN_PERSONAS
    assert SERIOUS_PERSONA.id in BUILTIN_PERSONAS
    assert DUMBASS_PERSONA.id in BUILTIN_PERSONAS
    assert RIZZBOT_PERSONA.id in BUILTIN_PERSONAS

    p_default = get_persona("default")
    assert p_default is not None
    assert p_default.icon == "🍌"
    assert "chill" in p_default.system_prompt.lower()

    p_serious = get_persona("serious")
    assert p_serious is not None
    assert p_serious.icon == "⚡"
    assert "precision" in p_serious.system_prompt.lower()

    p_dumbass = get_persona("dumbass")
    assert p_dumbass is not None
    assert p_dumbass.icon == "🤪"
    assert "0-iq" in p_dumbass.system_prompt.lower()

    p_rizz = get_persona("rizzbot")
    assert p_rizz is not None
    assert p_rizz.icon == "😏"
    assert "rizz" in p_rizz.system_prompt.lower()

    # Test alias resolution
    assert get_persona("rizz") == p_rizz
    assert get_persona("rizzler") == p_rizz
    assert get_persona("RizzBot") == p_rizz


def test_save_and_delete_custom_persona(tmp_path, monkeypatch):
    monkeypatch.setenv("PERSONAS_DIR", str(tmp_path))

    # Save custom persona
    p = save_custom_persona(
        id="math_nerd",
        name="Math Prodigy",
        description="Obsessed with calculus and proofs",
        system_prompt="You are a pure mathematician. Speak in rigorous theorems.",
        icon="🧮",
    )
    assert p.id == "math_nerd"
    assert p.name == "Math Prodigy"
    assert p.icon == "🧮"

    # Retrieve by id and name
    fetched = get_persona("math_nerd")
    assert fetched is not None
    assert fetched.name == "Math Prodigy"
    assert "theorems" in fetched.system_prompt

    fetched_by_name = get_persona("Math Prodigy")
    assert fetched_by_name is not None
    assert fetched_by_name.id == "math_nerd"

    # Listed in list_personas()
    all_personas = list_personas()
    ids = [item.id for item in all_personas]
    assert "math_nerd" in ids

    # Delete
    deleted = delete_custom_persona("math_nerd")
    assert deleted is True
    assert get_persona("math_nerd") is None


def test_cannot_delete_or_overwrite_builtins():
    with pytest.raises(ValueError, match="Cannot overwrite built-in"):
        save_custom_persona("default", "Fake Default", "desc", "prompt")

    with pytest.raises(ValueError, match="Cannot overwrite built-in"):
        save_custom_persona("rizz", "Fake Rizz", "desc", "prompt")

    with pytest.raises(ValueError, match="Cannot delete built-in"):
        delete_custom_persona("serious")

    with pytest.raises(ValueError, match="Cannot delete built-in"):
        delete_custom_persona("rizzler")


def test_resolution_precedence(tmp_path, monkeypatch):
    monkeypatch.setenv("PERSONAS_DIR", str(tmp_path))

    save_custom_persona("coder_custom", "Coder", "desc", "prompt", "💻")

    # Save original settings
    orig_global = get_global_default_persona_id()
    try:
        set_global_default_persona("default")

        # 1. Global default fallback
        resolved_global = resolve_persona(channel_id=99999)
        assert resolved_global.id == "default"

        # 2. Changed global default
        set_global_default_persona("serious")
        resolved_new_global = resolve_persona()
        assert resolved_new_global.id == "serious"

        # 3. Explicit requested ID supersedes global default
        resolved_explicit = resolve_persona(requested_id="dumbass")
        assert resolved_explicit.id == "dumbass"

        resolved_custom = resolve_persona(requested_id="coder_custom")
        assert resolved_custom.id == "coder_custom"
    finally:
        set_global_default_persona(orig_global)
