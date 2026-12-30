"""
Tests for decoupled tool families and smart capability gating.
"""
from __future__ import annotations

from unittest.mock import MagicMock, patch


from bananabot.tools import TOOL_FAMILIES
from bananabot.tools.families import (
    enabled_tools,
    is_family_enabled,
    list_families,
)
from bananabot.tools.image_tools import attach_images, generate_image
from bananabot.tools.gif_tools import caption_gif
from bananabot.tools.meme_tools import create_meme, fetch_meme
from bananabot.tools.chart_tools import render_chart
from bananabot.tools.speech_tools import speak
from bananabot.tools.knowledge_tools import (
    create_knowledge_collection,
    edit_memory,
    forget,
    list_knowledge_collections,
    recall,
    remember,
)
from bananabot.tools.web_tools import WebFetch, WebSearch


def test_tool_families_structure():
    """Verify decoupled families exist and hold their respective single-responsibility tools."""
    assert "image_generation" in TOOL_FAMILIES
    assert TOOL_FAMILIES["image_generation"] == [generate_image]

    assert "media" in TOOL_FAMILIES
    assert TOOL_FAMILIES["media"] == [attach_images]

    assert "memes" in TOOL_FAMILIES
    assert set(TOOL_FAMILIES["memes"]) == {fetch_meme, create_meme, caption_gif}

    assert "charts" in TOOL_FAMILIES
    assert TOOL_FAMILIES["charts"] == [render_chart]

    assert "speech" in TOOL_FAMILIES
    assert TOOL_FAMILIES["speech"] == [speak]

    assert "web_search" in TOOL_FAMILIES
    assert TOOL_FAMILIES["web_search"] == [WebSearch]

    assert "web_fetch" in TOOL_FAMILIES
    assert TOOL_FAMILIES["web_fetch"] == [WebFetch]

    assert "knowledge_recall" in TOOL_FAMILIES
    assert set(TOOL_FAMILIES["knowledge_recall"]) == {list_knowledge_collections, recall}

    assert "knowledge_manage" in TOOL_FAMILIES
    assert set(TOOL_FAMILIES["knowledge_manage"]) == {remember, edit_memory, forget, create_knowledge_collection}


def test_is_family_enabled():
    with patch("bananabot.tools.families._disabled_families", {"image_generation"}):
        # 'media' is enabled
        assert is_family_enabled("media") is True
        # 'image_generation' is disabled
        assert is_family_enabled("image_generation") is False


def _image_backend(backend):
    from bananabot.models import model_targets

    return patch.object(model_targets.Target, "backend", property(lambda self: backend))


def test_smart_capability_gating_omits_image_generation_when_unsupported():
    with _image_backend(None):
        with patch("bananabot.tools.families._disabled_families", set()):
            active = enabled_tools(TOOL_FAMILIES)
            # generate_image is suppressed because engine cannot do it
            assert generate_image not in active
            # attach_images is retained
            assert attach_images in active

            # list_families shows status note
            infos = list_families(TOOL_FAMILIES)
            gen_info = next(f for f in infos if f.name == "image_generation")
            assert gen_info.available is False
            assert "cannot do this" in gen_info.status_note


def test_smart_capability_gating_includes_image_generation_when_supported():
    with _image_backend(MagicMock()):
        with patch("bananabot.tools.families._disabled_families", set()):
            active = enabled_tools(TOOL_FAMILIES)
            assert generate_image in active
            assert attach_images in active

            infos = list_families(TOOL_FAMILIES)
            gen_info = next(f for f in infos if f.name == "image_generation")
            assert gen_info.available is True
