"""
Tests for Generative Meme Studio (create_meme).
"""
from __future__ import annotations

import os
import pytest

os.environ.setdefault("DISCORD_TOKEN", "x")
os.environ.setdefault("ADMIN_USER_ID", "1")

from bananabot.tools.image_tools import start_collecting, take_pending
from bananabot.tools.meme_tools import MEME_SPECS, SUPPORTED_TEMPLATES, create_meme


@pytest.fixture(autouse=True)
def image_collector():
    start_collecting()
    yield
    take_pending()


@pytest.mark.asyncio
async def test_create_meme_invalid_template():
    res = await create_meme("non_existent_meme", "top", "bottom")
    assert "Error: Unknown meme template" in res
    assert take_pending() == []


@pytest.mark.asyncio
async def test_create_meme_empty_text():
    res = await create_meme("drake", [])
    assert "Error: Please provide the captions as texts=[...]" in res
    # The refusal repeats the template's slots so the retry lands.
    assert "what Drake rejects" in res
    assert take_pending() == []


@pytest.mark.asyncio
async def test_create_meme_drake():
    res = await create_meme("drake", "Writing tests", "Testing in prod 🔥")
    assert "[Meme 'drake' created and attached to reply]" in res

    pending = take_pending()
    assert len(pending) == 1
    assert pending[0].filename == "meme_drake.png"
    assert pending[0].data.startswith(b"\x89PNG")
    assert len(pending[0].data) > 10000


@pytest.mark.asyncio
async def test_create_meme_all_supported_templates():
    expected_templates = {
        "drake",
        "distracted_boyfriend",
        "two_buttons",
        "buff_doge",
        "expanding_brain",
        "clown_makeup",
        "woman_yelling_at_cat",
        "change_my_mind",
        "panik_kalm_panik",
        "always_has_been",
        "spiderman_pointing",
        "this_is_fine",
        "disaster_girl",
        "tuxedo_pooh",
    }
    assert expected_templates.issubset(SUPPORTED_TEMPLATES.keys())

    for tpl, spec in MEME_SPECS.items():
        res = await create_meme(tpl, [f"Caption {i}" for i in range(len(spec.slots))])
        assert f"[Meme '{tpl}' created and attached to reply]" in res
        pending = take_pending()
        assert len(pending) == 1
        assert pending[0].filename == f"meme_{tpl}.png"
        assert pending[0].data.startswith(b"\x89PNG")


@pytest.mark.asyncio
async def test_meme_template_autocomplete():
    from unittest.mock import MagicMock
    from bananabot.cogs.meme import meme_template_autocomplete

    mock_interaction = MagicMock()
    # Empty query should return all choices up to 25
    all_choices = await meme_template_autocomplete(mock_interaction, "")
    assert len(all_choices) >= 14
    choice_values = [c.value for c in all_choices]
    assert "woman_yelling_at_cat" in choice_values
    assert "this_is_fine" in choice_values
    assert "change_my_mind" in choice_values

    # Query matching specific term
    filtered = await meme_template_autocomplete(mock_interaction, "cat")
    assert any("cat" in c.value.lower() or "cat" in c.name.lower() for c in filtered)
    assert not any("drake" == c.value for c in filtered)


def test_resolve_meme_slots():
    from bananabot.tools.meme_tools import _resolve_meme_slots

    # 1. Indefinite list texts
    slots = _resolve_meme_slots("drake", texts=["No tests", "All green"])
    assert slots == ["No tests", "All green"]

    # 2. Template slot kwargs
    slots = _resolve_meme_slots(
        "panik_kalm_panik",
        initial_panik="Server down",
        kalm_relief="It was staging",
        realization_panik="Staging is prod",
    )
    assert slots == ["Server down", "It was staging", "Staging is prod"]

    # 3. Panik-Kalm-Panik calm protection
    slots1 = _resolve_meme_slots("panik_kalm_panik", top_text="Deploying", bottom_text="It is safe", extra_text="Database wiped")
    assert slots1 == ["Deploying", "It is safe", "Database wiped"]

    slots2 = _resolve_meme_slots("panik_kalm_panik", top_text="Deploying", bottom_text="Database wiped", extra_text="It is safe")
    assert slots2 == ["Deploying", "It is safe", "Database wiped"]

    # 4. Positional with middle_text
    slots3 = _resolve_meme_slots("panik_kalm_panik", top_text="P1", middle_text="K2", bottom_text="P3")
    assert slots3 == ["P1", "K2", "P3"]

    # 5. Smart fallbacks
    # Distracted boyfriend with 2 items defaults boyfriend (slot 2) to ME
    db_slots = _resolve_meme_slots("distracted_boyfriend", texts=["New Framework", "Current Project"])
    assert db_slots == ["New Framework", "ME", "Current Project"]

    db_slots_legacy = _resolve_meme_slots("distracted_boyfriend", top_text="Shiny Thing", bottom_text="Old Code")
    assert db_slots_legacy == ["Shiny Thing", "ME", "Old Code"]

    # Always has been with 1 item defaults second astronaut to ALWAYS HAS BEEN.
    ahb_slots = _resolve_meme_slots("always_has_been", texts=["Wait, it's all Python?"])
    assert ahb_slots == ["Wait, it's all Python?", "ALWAYS HAS BEEN."]

    # This is fine with 1 item defaults to THIS IS FINE
    tif_slots = _resolve_meme_slots("this_is_fine", texts=["Production on fire"])
    assert tif_slots == ["Production on fire", "THIS IS FINE"]

    # Panik-kalm-panik with 2 items defaults middle to KALM
    pkp_slots = _resolve_meme_slots("panik_kalm_panik", texts=["Bug reported", "It's on prod"])
    assert pkp_slots == ["Bug reported", "KALM", "It's on prod"]



@pytest.mark.asyncio
async def test_create_meme_with_texts_list():
    res = await create_meme("expanding_brain", texts=["Brain 1", "Brain 2", "Brain 3", "Brain 4"])
    assert "[Meme 'expanding_brain' created and attached to reply]" in res
    pending = take_pending()
    assert len(pending) == 1
    assert pending[0].filename == "meme_expanding_brain.png"




@pytest.mark.asyncio
async def test_create_meme_rejects_wrong_caption_count():
    too_many = await create_meme("drake", ["A", "B", "C"])
    assert "has 2 caption slots but got 3" in too_many
    too_few = await create_meme("expanding_brain", ["A", "B"])
    assert "needs a caption for" in too_few and "shining brain" in too_few
    assert take_pending() == []


@pytest.mark.asyncio
async def test_create_meme_accepts_stringly_texts():
    res = await create_meme("buff_doge", '["THEN", "NOW"]')
    assert "[Meme 'buff_doge' created" in res
    assert len(take_pending()) == 1


def test_every_spec_is_consistent():
    from bananabot.tools.meme_tools import MEME_TEMPLATES_DIR, TEMPLATE_SLOTS, template_guide

    for key, spec in MEME_SPECS.items():
        assert (MEME_TEMPLATES_DIR / spec.file).is_file()
        assert 1 <= spec.required <= len(spec.slots) == len(TEMPLATE_SLOTS[key])
        assert spec.required <= len(spec.example) <= len(spec.slots)
        assert key in template_guide(key)


def test_suggestions_skip_recent_and_drake():
    from bananabot.tools import meme_tools

    meme_tools._recent_templates.clear()
    for key in ("tuxedo_pooh", "buff_doge"):
        meme_tools._remember_template(42, key)
    for _ in range(20):
        picks = meme_tools.suggest_templates(42)
        assert len(picks) == 4
        assert not {"tuxedo_pooh", "buff_doge", "drake"} & set(picks)
