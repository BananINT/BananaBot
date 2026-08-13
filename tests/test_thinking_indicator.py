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
act index and how long the generation has been silent.
"""
from __future__ import annotations

import os

os.environ.setdefault("DISCORD_TOKEN", "x")
os.environ.setdefault("ADMIN_USER_ID", "1")

from bananabot.engines import ANIMATION_UPDATE_INTERVAL  # noqa: E402
from bananabot.helpers import (  # noqa: E402
    FRAME_GAP,
    FRAME_SECONDS,
    SPACES_PER_EMOJI,
    STALL_AFTER,
    THINKING_ACTS,
    WORD_SECONDS,
    _padded,
    pick_thinking_act,
    thinking_status,
)


def test_word_is_slower_than_the_frame():
    assert WORD_SECONDS > FRAME_SECONDS


def _width(padded: str) -> int:
    """The rendered width of a frame, in spaces — which is the unit the
    padding is counted in, an emoji being SPACES_PER_EMOJI of them."""
    spaces = padded.count(" ")
    return spaces + (len(padded) - spaces) * SPACES_PER_EMOJI


def test_the_word_holds_still_while_the_act_pulses():
    """Every frame of an act pads out to the same width, so the caption beside
    it stays where it is. A word skating left and right as the frame breathes
    is more distracting than the animation it labels, and it's the half being
    read."""
    for act in THINKING_ACTS:
        assert len({_width(_padded(frame, act)) for frame in act}) == 1

    assert FRAME_GAP in thinking_status(0)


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
    """The count is a suffix, not a replacement — the act has to keep moving
    or a stalled generation looks like a dead one."""
    act = THINKING_ACTS[0]
    stalled = thinking_status(0, STALL_AFTER + 5)
    assert any(stalled.startswith(frame) for frame in act)
