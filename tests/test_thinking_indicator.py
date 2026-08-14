"""
Tests for the waiting animation — the status line under a live reply.

Two things here are load-bearing and easy to break by tuning a number. The
frame has to be the fast part and the word the slow one, because an act only
reads as one thing moving if it plays several frames per caption; and the
animation is designed to look alive whether or not anything is happening,
which is why it has to stop claiming progress once it has none to report.

The third is that the line is a function of the *frame*, not of the clock.
Two things draw it — the engine's pusher and generation.py's ticker — and
both decide whether to edit Discord by asking which frame it is. A line that
changed on every draw made every draw an edit, and a driver that measured a
frame from its own last edit drifted off the grid until it skipped one.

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
from bananabot.helpers import (  # noqa: E402
    _GLOW,
    _RESET,
    DOT_CYCLE,
    FRAME_SECONDS,
    FRAMES_PER_WORD,
    GLOW_WIDTH,
    STALL_AFTER,
    THINKING_ACTS,
    THINKING_WORDS,
    WORD_SECONDS,
    frame_index,
    pick_thinking_act,
    seconds_to_next_frame,
    thinking_status,
)

# What the glow wraps, and the markers themselves — both taken from the
# constants rather than written out. Which markup lights the window has
# changed twice now (ansi grey, ansi yellow, bold), and is not what these
# tests are about.
_MARKER = re.compile(re.escape(_GLOW) + "|" + re.escape(_RESET))
_LIT = re.compile(f"{re.escape(_GLOW)}(.*?){re.escape(_RESET)}")


def _at(seconds: float, stalled_for: float = 0.0, act: int = 0) -> str:
    """The status line at a given moment."""
    with patch.object(helpers.time, "monotonic", return_value=seconds):
        return thinking_status(act, stalled_for)


def _plain(line: str) -> str:
    """The line as it reads once the markup is taken back out."""
    return _MARKER.sub("", line)


def test_word_is_slower_than_the_frame():
    assert WORD_SECONDS > FRAME_SECONDS


def test_the_line_renders_on_every_client():
    """The glow used to be ANSI inside a ```ansi block, which Discord only
    highlights on desktop and web — on a phone the animation lost the part
    that was moving. Nothing here may depend on a code block."""
    status = thinking_status(0)
    assert "```" not in status
    assert "\u001b" not in status
    assert status == status.splitlines()[0]  # one line, no fence around it


def test_nothing_left_of_the_act_moves_while_it_pulses():
    """The act is the one part of the line that changes width, which is why
    it goes last: within a word's life, the caption and its dots stay exactly
    where they are while the frame breathes at the end of the line."""
    act = THINKING_ACTS[0]
    columns = set()

    for index in range(FRAMES_PER_WORD):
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
    """The window is positioned by how far through the word's life the frame
    is, so a long word gets the same single sweep a short one does — a fixed
    number of characters per frame would light the first few letters of a
    long word and never reach the end of it.

    Every frame of the word is lit. The sweep is sampled at the middle of each
    frame rather than at its edge precisely so that none of them catches the
    window still off the front of the word or already past its end: a frame
    with no glow at all reads as the animation having stopped."""
    starts = []
    for index in range(FRAMES_PER_WORD):
        line = _at(WORD_SECONDS + index * FRAME_SECONDS)
        word = next(w for w in THINKING_WORDS if _plain(line).startswith(w))
        lit = _LIT.search(line)
        assert lit, "a frame with nothing lit reads as a dead animation"
        assert 0 < len(lit.group(1)) <= GLOW_WIDTH
        # Where the window sits, counted in the line as it renders —
        # searching for the lit text itself would find an earlier copy of
        # it in a word like "Bananarama-ing".
        starts.append(len(_plain(line[: lit.start()])))
        # Whatever is lit, the word itself is untouched by lighting it.
        assert _plain(line).startswith(word)

    assert starts == sorted(starts) and len(starts) >= 2


def test_the_line_is_one_string_for_the_whole_frame():
    """What makes a redundant draw free: LiveView drops an edit whose content
    matches what is already displayed, and the embed cogs re-send an identical
    embed. Neither can help if the line is never twice the same, which is what
    a glow positioned by the raw clock guaranteed."""
    base = 600.0
    within = {_at(base + offset) for offset in (0.0, 0.4, FRAME_SECONDS - 0.01)}

    assert len(within) == 1
    assert _at(base + FRAME_SECONDS) not in within


def test_sleeping_to_the_next_boundary_advances_exactly_one_frame():
    """A flat FRAME_SECONDS sleep measures from the end of the last draw, so
    the edit's own latency accumulates until a frame is skipped. Sleeping to
    the boundary re-aligns instead: however late a tick was, the next one
    lands in the frame straight after it."""
    for lateness in (0.0, 0.2, 0.9, 1.4):
        started = 600.0 + lateness
        landed = started + seconds_to_next_frame(started)
        assert frame_index(landed) == frame_index(started) + 1


def test_a_frame_is_one_glyph_of_the_act():
    """The frames the eye catches are the ones that jump two glyphs at once,
    so consecutive frames have to be consecutive in the act."""
    act = THINKING_ACTS[0]
    seen = []
    for index in range(len(act)):
        plain = _plain(_at(600.0 + index * FRAME_SECONDS))
        # Longest match, since one frame of an act can end with another.
        seen.append(max((f for f in act if plain.endswith(f)), key=len))

    # Taken from the clock, not searched for: an act may show the same glyph
    # twice (the banana breathes out through the frames it breathed in), so
    # the first match is not necessarily the frame that produced it.
    start = frame_index(600.0) % len(act)
    assert seen == [act[(start + i) % len(act)] for i in range(len(act))]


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
