"""
Tests for decoupled tool families, smart capability gating, and legacy migration.
"""
from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest

from bananabot.tools import ALL_TOOLS, TOOL_FAMILIES
from bananabot.tools.families import (
    FamilyInfo,
    _migrate_disabled,
    enabled_tools,
    is_family_enabled,
    list_families,
    set_family_enabled,
)
from bananabot.tools.image_tools import attach_image, generate_image
from bananabot.tools.meme_tools import create_meme, fetch_meme
from bananabot.tools.chart_tools import render_chart
from bananabot.tools.speech_tools import speak
from bananabot.tools.knowledge_tools import (
    create_knowledge_collection,
    edit,
    forget,
    list_knowledge_collections,
    recall,
    remember,
)
from bananabot.tools.web_tools import fetch_webpage, web_search


def test_tool_families_structure():
    """Verify decoupled families exist and hold their respective single-responsibility tools."""
    assert "image_generation" in TOOL_FAMILIES
    assert TOOL_FAMILIES["image_generation"] == [generate_image]

    assert "media" in TOOL_FAMILIES
    assert TOOL_FAMILIES["media"] == [attach_image]

    assert "memes" in TOOL_FAMILIES
    assert set(TOOL_FAMILIES["memes"]) == {fetch_meme, create_meme}

    assert "charts" in TOOL_FAMILIES
    assert TOOL_FAMILIES["charts"] == [render_chart]

    assert "speech" in TOOL_FAMILIES
    assert TOOL_FAMILIES["speech"] == [speak]

    assert "web_search" in TOOL_FAMILIES
    assert TOOL_FAMILIES["web_search"] == [web_search]

    assert "web_fetch" in TOOL_FAMILIES
    assert TOOL_FAMILIES["web_fetch"] == [fetch_webpage]

    assert "knowledge_recall" in TOOL_FAMILIES
    assert set(TOOL_FAMILIES["knowledge_recall"]) == {list_knowledge_collections, recall}

    assert "knowledge_manage" in TOOL_FAMILIES
    assert set(TOOL_FAMILIES["knowledge_manage"]) == {remember, edit, forget, create_knowledge_collection}


def test_legacy_family_aliases_migration():
    """Verify legacy family names in persisted state are migrated to new decoupled families."""
    raw = {"image", "custom_other"}
    migrated = _migrate_disabled(raw)
    assert "image" not in migrated
    assert "image_generation" in migrated
    assert "custom_other" in migrated
    # 'media' is preserved as enabled (not in disabled set)!
    assert "media" not in migrated


def test_legacy_web_and_knowledge_migration():
    raw = {"web", "knowledge"}
    migrated = _migrate_disabled(raw)
    assert "web" not in migrated
    assert "web_search" in migrated
    assert "web_fetch" in migrated
    assert "knowledge_recall" in migrated
    assert "knowledge_manage" in migrated


def test_is_family_enabled_with_aliases():
    with patch("bananabot.tools.families._disabled_families", {"image_generation"}):
        # 'media' is enabled
        assert is_family_enabled("media") is True
        # 'image_generation' is disabled
        assert is_family_enabled("image_generation") is False
        # Legacy alias 'image' reports disabled because image_generation is disabled
        assert is_family_enabled("image") is False


def test_smart_capability_gating_omits_image_generation_when_unsupported():
    mock_engine = MagicMock()
    mock_engine.supports_image_generation.return_value = False

    with patch("bananabot.engines.engine", mock_engine):
        with patch("bananabot.tools.families._disabled_families", set()):
            active = enabled_tools(TOOL_FAMILIES)
            # generate_image is suppressed because engine cannot do it
            assert generate_image not in active
            # attach_image is retained
            assert attach_image in active

            # list_families shows status note
            infos = list_families(TOOL_FAMILIES)
            gen_info = next(f for f in infos if f.name == "image_generation")
            assert gen_info.available is False
            assert "unsupported" in gen_info.status_note


def test_smart_capability_gating_includes_image_generation_when_supported():
    mock_engine = MagicMock()
    mock_engine.supports_image_generation.return_value = True

    with patch("bananabot.engines.engine", mock_engine):
        with patch("bananabot.tools.families._disabled_families", set()):
            active = enabled_tools(TOOL_FAMILIES)
            assert generate_image in active
            assert attach_image in active

            infos = list_families(TOOL_FAMILIES)
            gen_info = next(f for f in infos if f.name == "image_generation")
            assert gen_info.available is True
