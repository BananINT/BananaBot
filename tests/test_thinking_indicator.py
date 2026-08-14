"""
Tests for the waiting animation — the status line under a live reply.

Two things here are load-bearing and easy to break by tuning a number. The
frame has to be the fast part and the word the slow one, because an act only
reads as one thing moving if it plays several frames per caption; and the
animation is designed to look alive whether or not anything is happening,
which is why it has to stop claiming progress once it has none to report.

The frame rate is also the engine's animation-state edit interval — the
animation owns the whole edit budget only while nothing else is streaming —
so a change to one has to be a deliberate change to the other.

No token, no network and no Discord: the status line is a pure function of the
act index, the clock, and how long the generation has been silent — so every
frame of it can be inspected here by pinning time.monotonic().
"""
from __future__ import annotations

import os
import re
from unittest.mock import patch

os.environ.setdefault("DISCORD_TOKEN", "x")
os.environ.setdefault("ADMIN_USER_ID", "1")

from bananabot import helpers  # noqa: E402
from bananabot.engines import ANIMATION_UPDATE_INTERVAL  # noqa: E402
from bananabot.helpers import (  # noqa: E402
    _GLOW,
    _RESET,
    DOT_CYCLE,
    FRAME_SECONDS,
    GLOW_WIDTH,
    STALL_AFTER,
    THINKING_ACTS,
    THINKING_WORDS,
    WORD_SECONDS,
    pick_thinking_act,
    thinking_status,
)

_COLOUR = re.compile("\u001b\\[[0-9;]*m")
# What the glow wraps, taken from the constants themselves: which of Discord's
# eight colours it is has already changed once, and is not what these tests
# are about.
_LIT = re.compile(f"{re.escape(_GLOW)}(.*?){re.escape(_RESET)}")


def _at(seconds: float, stalled_for: float = 0.0, act: int = 0) -> str:
    """The status line at a given moment, out of its ansi fence."""
    with patch.object(helpers.time, "monotonic", return_value=seconds):
        return thinking_status(act, stalled_for).splitlines()[1]


def _plain(line: str) -> str:
    """The line as it reads once the colour codes are taken back out."""
    return _COLOUR.sub("", line)


def test_word_is_slower_than_the_frame():
    assert WORD_SECONDS > FRAME_SECONDS


def test_the_line_is_an_ansi_block():
    """Discord has no inline colour in its markdown, so the glow can only
    exist inside a code block that it highlights."""
    status = thinking_status(0)
    assert status.startswith("```ansi\n") and status.endswith("\n```")


def test_nothing_left_of_the_act_moves_while_it_pulses():
    """The act is the one part of the line that changes width, which is why
    it goes last: within a word's life, the caption and its dots stay exactly
    where they are while the frame breathes at the end of the line."""
    act = THINKING_ACTS[0]
    columns = set()

    for index in range(int(WORD_SECONDS / FRAME_SECONDS)):
        plain = _plain(_at(WORD_SECONDS + index * FRAME_SECONDS))
        frame = max((f for f in act if plain.endswith(f)), key=len)
        columns.add(len(plain) - len(frame))

    assert len(columns) == 1


def test_dots_swell_and_shrink_rather_than_snapping_back():
    """`. → .. → ... → ..`: three dots dropping straight back to one reads as
    a restart, which is the opposite of what a wait indicator is for."""
    dots = [
        re.search(r"\.+", _plain(_at(index * FRAME_SECONDS))).group()
        for index in range(len(DOT_CYCLE) * 2)
    ]
    assert dots == list(DOT_CYCLE) * 2


def test_the_glow_crosses_the_whole_word_once_per_word():
    """The window is positioned by how far through the word's life the clock
    is, so a long word gets the same single sweep a short one does — a fixed
    number of characters per frame would light the first few letters of a
    long word and never reach the end of it."""
    starts = []
    for index in range(int(WORD_SECONDS / FRAME_SECONDS)):
        line = _at(WORD_SECONDS + index * FRAME_SECONDS)
        word = next(w for w in THINKING_WORDS if _plain(line).startswith(w))
        lit = _LIT.search(line)
        if lit:
            assert 0 < len(lit.group(1)) <= GLOW_WIDTH
            # Where the window sits, counted in the line as it renders —
            # searching for the lit text itself would find an earlier copy of
            # it in a word like "Bananarama-ing".
            starts.append(len(_plain(line[: lit.start()])))
        # Whatever is lit, the word itself is untouched by lighting it.
        assert _plain(line).startswith(word)

    assert starts == sorted(starts) and len(starts) >= 2


def test_animation_edits_at_the_frame_rate():
    """Sampling an act more slowly than it plays shows one arbitrary frame per
    edit, which is what the ordered acts exist to avoid."""
    assert ANIMATION_UPDATE_INTERVAL == FRAME_SECONDS


def test_picked_act_is_always_a_real_act():
    for _ in range(50):
        assert 0 <= pick_thinking_act() < len(THINKING_ACTS)


def test_quiet_generation_says_nothing_about_it():
    assert "still going" not in thinking_status(0)
    assert "still going" not in thinking_status(0, STALL_AFTER - 0.1)


def test_stalled_generation_admits_it_and_counts():
    line = thinking_status(0, 47.6)
    assert "still going" in line
    assert "47s" in line


def test_stall_notice_keeps_the_animation():
    """The count is an insertion, not a replacement — the act has to keep
    moving or a stalled generation looks like a dead one."""
    act = THINKING_ACTS[0]
    stalled = _plain(_at(0.0, STALL_AFTER + 5))
    assert any(stalled.endswith(frame) for frame in act)
    assert "still going" in stalled
