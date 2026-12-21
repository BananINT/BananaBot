"""
Tests for Generative Meme Studio (create_meme).
"""
from __future__ import annotations

import os
import pytest

os.environ.setdefault("DISCORD_TOKEN", "x")
os.environ.setdefault("ADMIN_USER_ID", "1")

from bananabot.engines.payloads import describe_tool
from bananabot.tools.image_tools import start_collecting, take_pending
from bananabot.tools.meme_tools import (
    MEME_SPECS,
    _complete,
    _parse_captions,
    create_meme,
    meme_tool_for,
)


@pytest.fixture(autouse=True)
def image_collector():
    start_collecting()
    yield
    take_pending()


def caps(**by_slot: str) -> list[dict[str, str]]:
    return [{"slot": k, "text": v} for k, v in by_slot.items()]


@pytest.mark.asyncio
async def test_create_meme_invalid_template():
    res = await create_meme("non_existent_meme", caps(top="x"))
    assert "Error: Unknown meme template" in res
    assert take_pending() == []


@pytest.mark.asyncio
async def test_unknown_template_suggests_close_ids():
    res = await create_meme("drakee", caps(rejected="a", preferred="b"))
    assert "Did you mean: drake" in res


@pytest.mark.asyncio
@pytest.mark.usefixtures("browser_worker")
async def test_create_meme_drake():
    res = await create_meme("drake", caps(rejected="Writing tests", preferred="Testing in prod 🔥"))
    assert "[Meme 'drake' created and attached to reply]" in res
    # The result says where each caption went, so the model's commentary
    # can't contradict the picture.
    assert "rejected (what Drake pushes away" in res and "Writing tests" in res

    pending = take_pending()
    assert len(pending) == 1
    assert pending[0].filename == "meme_drake.png"
    assert pending[0].data.startswith(b"\x89PNG")
    assert len(pending[0].data) > 10000


@pytest.mark.asyncio
@pytest.mark.usefixtures("browser_worker")
async def test_create_meme_renders_every_template():
    for key, spec in MEME_SPECS.items():
        res = await create_meme(key, caps(**spec.example))
        assert f"[Meme '{key}' created and attached to reply]" in res, res
        pending = take_pending()
        assert len(pending) == 1
        assert pending[0].filename == f"meme_{key}.png"
        assert pending[0].data.startswith(b"\x89PNG")


def test_every_spec_is_consistent():
    from bananabot.tools.meme_tools import MEME_TEMPLATES_DIR, template_guide

    assert len(MEME_SPECS) >= 60
    for key, spec in MEME_SPECS.items():
        assert (MEME_TEMPLATES_DIR / spec.file).is_file(), key
        names = [s.name for s in spec.slots]
        assert len(names) == len(set(names)), key
        assert any(s.required for s in spec.slots), key
        for slot in spec.slots:
            assert slot.same_as in ("", *names) and slot.same_as != slot.name, key
            b = slot.box
            assert 0 <= b.x < 1 and 0 <= b.y < 1 and 0 < b.w <= 1 and 0 < b.h <= 1, (key, slot.name)
        # Examples name real slots and fill every required one.
        assert set(spec.example) <= set(names), key
        assert {s.name for s in spec.slots if s.required} <= set(spec.example), key
        guide = template_guide(key)
        assert key in guide and all(n in guide for n in names)


# ── Caption placement ────────────────────────────────────────────────────────


def test_captions_land_by_slot_name_not_order():
    # Listed in the "wrong" order: placement follows the names.
    filled = _parse_captions("drake", caps(preferred="B", rejected="A"))
    assert filled == {"rejected": "A", "preferred": "B"}


def test_mapping_and_stringly_shapes_are_accepted():
    assert _parse_captions("drake", {"rejected": "A", "preferred": "B"}) == {"rejected": "A", "preferred": "B"}
    assert _parse_captions("drake", '[{"slot": "rejected", "text": "A"}, {"slot": "preferred", "text": "B"}]') == {
        "rejected": "A",
        "preferred": "B",
    }
    # A label written into the string instead of the slot field.
    assert _parse_captions("drake", ["rejected: A", "preferred: B"]) == {"rejected": "A", "preferred": "B"}


def test_slot_names_are_forgiving_about_spelling():
    filled = _parse_captions("panik_kalm_panik", caps(Scare="A", **{"false relief": "B", "worse_realisation": "C"}))
    assert filled == {"scare": "A", "false_relief": "B", "worse_realization": "C"}


def test_a_colon_that_isnt_a_slot_stays_in_the_caption():
    filled = _parse_captions("types_of_headaches", ["MOM: ARE YOU OK"])
    assert filled == {"worst": "MOM: ARE YOU OK"}


def test_unlabelled_captions_are_refused_when_placement_is_ambiguous():
    res = _parse_captions("drake", ["A", "B"])
    assert isinstance(res, str)
    assert "needs its slot name" in res
    assert '{"slot": "rejected", "text": "..."}' in res
    assert "what Drake pushes away" in res


def test_single_unlabelled_caption_goes_to_the_only_required_slot():
    # this_is_fine's reaction has a default, so the disaster is the only
    # place one bare caption can go.
    assert _parse_captions("this_is_fine", "Production on fire") == {"disaster": "Production on fire"}


def test_unknown_duplicate_and_missing_slots_are_refused():
    unknown = _parse_captions("drake", caps(top="A", preferred="B"))
    assert "has no slot 'top'" in unknown and "rejected, preferred" in unknown
    dup = _parse_captions("drake", caps(rejected="A") + caps(rejected="B"))
    assert "Two captions for slot 'rejected'" in dup
    missing = _parse_captions("expanding_brain", caps(small_brain="A", glowing_brain="B"))
    assert "needs a caption for: shining_brain, cosmic_brain" in missing
    empty = _parse_captions("drake", [])
    assert "No captions given" in empty


def test_defaults_and_repeated_panels():
    assert _complete("this_is_fine", {"disaster": "X"}) == {"disaster": "X", "reaction": "THIS IS FINE"}
    assert _complete("grus_plan", {"step_1": "A", "step_2": "B", "flaw": "C"})["flaw_noticed"] == "C"
    # A caption the model did give wins over the default.
    assert _complete("this_is_fine", {"disaster": "X", "reaction": "SHIP IT"})["reaction"] == "SHIP IT"


@pytest.mark.asyncio
async def test_old_call_shape_gets_the_slots_back_not_a_crash():
    res = await create_meme("drake", texts=["A", "B"])
    assert "needs its slot name" in res
    assert take_pending() == []


# ── Per-request shortlist ────────────────────────────────────────────────────


def test_schema_asks_for_labelled_captions():
    schema = describe_tool(meme_tool_for(1))
    props = schema.parameters["properties"]
    assert props["template"]["type"] == "string"
    items = props["captions"]["items"]
    assert items["type"] == "object"
    assert set(items["properties"]) == {"slot", "text"}
    assert items["required"] == ["slot", "text"]
    assert schema.parameters["required"] == ["template", "captions"]


def test_create_meme_reads_the_same_on_every_request():
    """A fixed description keeps the prompt prefix cacheable."""
    from bananabot.tools.meme_templates import MEME_SPECS

    schema = describe_tool(create_meme)
    assert schema.name == "create_meme"
    assert all(key in schema.description for key in MEME_SPECS)
    assert schema.parameters["required"] == ["template"]


@pytest.mark.asyncio
async def test_template_alone_returns_its_slots():
    result = await create_meme("grus_plan")
    assert not result.startswith("Error")
    assert "- grus_plan:" in result and "captions=[" in result


def test_automeme_shortlist_skips_recent_templates():
    from bananabot.tools import meme_tools

    meme_tools._recent_templates.clear()
    for key in ("tuxedo_pooh", "buff_doge"):
        meme_tools._remember_template(42, key)
    for _ in range(10):
        assert meme_tool_for(42).__name__ == "create_meme"
        picks = meme_tools.suggest_templates(42)
        assert len(picks) == meme_tools.SHORTLIST_SIZE
        assert not {"tuxedo_pooh", "buff_doge"} & set(picks)


def test_explicit_template_shows_only_that_template():
    desc = describe_tool(meme_tool_for(1, ["grus_plan"])).description
    assert "- grus_plan:" in desc
    assert "- drake:" not in desc and "Other template ids" not in desc


@pytest.mark.asyncio
async def test_meme_template_autocomplete():
    from unittest.mock import MagicMock
    from bananabot.cogs.meme import meme_template_autocomplete

    mock_interaction = MagicMock()
    all_choices = await meme_template_autocomplete(mock_interaction, "")
    assert len(all_choices) == 25

    filtered = await meme_template_autocomplete(mock_interaction, "cat")
    assert "woman_yelling_at_cat" in [c.value for c in filtered]
    assert not any("drake" == c.value for c in filtered)
