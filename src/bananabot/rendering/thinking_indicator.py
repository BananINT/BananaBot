from __future__ import annotations

import random
import time


THINKING_WORDS = [
    # Prep / food
    "Peeling", "Unpeeling", "A-peeling", "Appealing", "Ripening",
    "Overripening", "Bruising", "Spotting", "Freckling", "Browning",
    "Yellowing", "Mashing", "Mushing", "Squishing", "Blending",
    "Smoothie-ing", "Slicing", "Dicing", "Bunching", "Splitting",
    "Split-decision-ing", "Caramelizing", "Flambéing",
    # Banana/peel puns
    "Bananating", "Bananamorphosing", "Bananalyzing", "Bananarama-ing",
    "Bananalogueing", "Top-bananaing", "Unbananable-izing",
    "Bananatomizing", "Bananalicious-ing", "Peel-abrating",
    "Peel-osophizing", "Peel-grimaging",
    # Monkey / chaos
    "Monkeying", "Ape-ing", "Chimping", "Gorilla-ing", "Monkeyshining",
    "Monkeydoodling", "Troop-gathering", "Gorilla-marketing",
    "Ape-prehending", "Barrel-rolling", "Peel-slipping", "Slip-slidin'",
    "Pratfalling", "Clowning", "Going-bananas", "Bonkers-going",
    "Unhinging", "Chaos-summoning",
    # Jungle / tropical
    "Fruit-loopin'", "Junglebogglin'", "Vine-vestigating", "Vine-swinging",
    "Tree-climbing", "Canopy-hopping", "Rainforest-romping", "Palm-swaying",
    # Misc
    "Potassium-boosting", "Electrolyte-replenishing", "Snack-prepping",
    "Bunch-hoarding", "Rotting", "Machete-swinging", "Leaf-rustling",
    "Banana-boating", "Sundae-topping",
]


# Short, internally-coherent animated "acts" — each one a shape/density
# pulse or a two/three-way swap, so it reads as one thing breathing rather
# than unrelated glyphs flickering. One act is picked at random per
# generation (pick_thinking_act()) and held fixed for its whole duration —
# switching acts mid-generation would read as a scene change rather than
# one consistent bit — while the frame within it still cycles quickly.
THINKING_ACTS: list[list[str]] = [
    # Banana breathing
    ["🍌", "🍌🍌", "🍌🍌🍌", "🍌🍌🍌🍌", "🍌🍌🍌", "🍌🍌"],
    # Monkey business (matched see/hear/speak-no-evil trio)
    ["🐒", "🙈", "🙉", "🙊", "🐒"],
    # Monkey journey through the jungle (ping-pongs so it loops smoothly)
    ["🐒🌴🌴🌴", "🌴🐒🌴🌴", "🌴🌴🐒🌴", "🌴🌴🌴🐒", "🌴🌴🐒🌴", "🌴🐒🌴🌴"],
    # Bunch getting eaten — monkey's there from the start, watching its stash shrink
    ["🐒🍌🍌🍌", "🐒🍌🍌", "🐒🍌", "🐒"],
    # Troop gathering — same density pulse as the banana breathing, but monkeys
    ["🐒", "🐒🐒", "🐒🐒🐒", "🐒🐒", "🐒"],
    # Tree bearing fruit — tree anchors the frame, bananas ripen/multiply beside it
    ["🌴🍌", "🌴🍌🍌", "🌴🍌🍌🍌", "🌴🍌🍌", "🌴🍌"],
    # Peekaboo — a face pops out from behind the tree and ducks back
    ["🌴", "🙈🌴", "🐒🌴", "🙈🌴", "🌴"],
    # Breeze through the leaves — low-key filler between the busier acts
    ["🍃", "🍃🍃", "🍃🍃🍃", "🍃🍃", "🍃"],
]

# The frame is the moving part and the word is the caption beside it, so the
# word is deliberately much slower — four frames to a word. FRAME_SECONDS is
# also the rate the animation ticker in generation.py runs at whenever nothing
# is streaming, so an act plays one frame at a time there rather than being
# sampled every few seconds and reading as unrelated glyphs.
FRAME_SECONDS = 1.5
WORD_SECONDS = 6.0
FRAMES_PER_WORD = max(1, round(WORD_SECONDS / FRAME_SECONDS))

# The lit window is markdown bold, and the line is plain message text.
#
# Colour would read better, and Discord has exactly one way to give it to
# part of a line — an ```ansi code block, its markdown having no inline colour
# at all and `-# subtext` grey being all-or-nothing per line. But ANSI in a
# code block is a desktop and web feature. A phone is where that colour
# quietly fails to arrive, and an indicator that animates on one client and
# sits still on another is worse than one that never had colour to lose.
# Bold is in the markdown every client renders.
#
# Two things come back with the code block gone, both accepted rather than
# solved. The line is in a proportional font, so nothing in it can be held
# exactly still by padding — the dots are still padded to their longest, which
# gets close, and the act is last, so the act is all that is left to drift.
# And emoji are large inline images again rather than the text-sized glyphs
# they were inside the box.
_GLOW = "**"
_RESET = "**"

# The glow: a lit window travelling along the word and sliding off its right
# edge. It is positioned by how far through the *word's* life the frame is,
# so every word gets exactly one sweep however long it is, rather than a
# fixed number of characters per frame — which, at four frames to a word,
# would light the first few letters and never reach the rest. Four positions
# is all the motion there is to have: an edit only reaches Discord once a
# frame, so anything between two frames is a position nobody sees.
GLOW_WIDTH = 5

# `. → .. → ... → ..` — a ping-pong rather than a reset, so the dots breathe
# with the act instead of snapping back from three to one. Padded out to the
# longest of them in the line, since these are the one part that must not
# shove what follows around as it cycles.
DOT_CYCLE = (".", "..", "...", "..")
DOT_WIDTH = max(len(dots) for dots in DOT_CYCLE)

# How long a generation can go without producing anything before the indicator
# admits it. Under this, a silent stretch is just latency and saying so would
# be noise; past it the animation on its own claims progress we can't vouch
# for — a tool that has been running for a minute looks exactly like a hang.
STALL_AFTER = 30.0


def pick_thinking_act() -> int:
    """Pick one THINKING_ACTS index at random. Call this once per
    generation and thread the same value through every thinking_status()
    call for it, so the animation stays one consistent bit throughout
    rather than jumping between scenes."""
    return random.randrange(len(THINKING_ACTS))


# ── One clock for the whole line ──────────────────────────────────────────────
#
# Every moving part of the status line — the glow, the dots, the act's frame,
# the caption — is a function of the frame index and nothing else. Two things
# follow, and both are the point.
#
# Rendering twice inside one frame produces the *same string*, so a redundant
# draw costs nothing: LiveView._show already drops an edit whose content
# matches what's displayed, and the embed cogs' single edit per push lands on
# an unchanged embed. While the glow was positioned by the raw clock the line
# was never twice the same, so that check could never fire and every draw
# became a Discord edit — several per visible frame, spending a rate-limit
# budget on sub-frame motion nobody can see.
#
# And a redraw can be *scheduled* against the grid rather than against the
# last edit. Both drivers used to measure "one frame" from whenever they last
# drew, which included the edit's own round trip: ~1.5s of sleep plus a few
# hundred ms of Discord, against a 1.5s grid. The phase slipped a little every
# frame until a whole frame fell between two draws — the act jumping two
# glyphs, the skip the eye actually catches.


def frame_index(at: float | None = None) -> int:
    """Which frame of the animation a moment belongs to.

    Absolute rather than relative to when a generation started: two things
    drawing the same line have to agree about what frame it is, and the only
    clock they share is the wall.
    """
    return int((time.monotonic() if at is None else at) / FRAME_SECONDS)


def seconds_to_next_frame(at: float | None = None) -> float:
    """How long until the next frame begins.

    What an animation ticker should sleep for. Sleeping a flat FRAME_SECONDS
    instead measures from the end of the last draw, so every edit's own
    latency pushes the next tick further off the grid until one frame is
    skipped outright.
    """
    now = time.monotonic() if at is None else at
    return FRAME_SECONDS - (now % FRAME_SECONDS)


def _glowed(word: str, progress: float) -> str:
    """The word with a GLOW_WIDTH window of it lit, `progress` (0–1) of the
    way through one sweep.

    The window starts off the front of the word and finishes off the end of
    it, so the light slides in and out rather than appearing and vanishing
    mid-letter. Both endpoints are therefore *dark* — which is why the caller
    samples the middle of each frame and never 0 or 1.

    Nothing in THINKING_WORDS contains a markdown character, so the word goes
    between the markers unescaped; a word with an underscore in it would need
    escaping before this could wrap part of it.
    """
    start = int(progress * (len(word) + GLOW_WIDTH)) - GLOW_WIDTH
    lit, end = max(start, 0), start + GLOW_WIDTH
    if lit >= end:  # still off the front
        return word
    return f"{word[:lit]}{_GLOW}{word[lit:end]}{_RESET}{word[end:]}"


def thinking_status(act_index: int, stalled_for: float = 0.0) -> str:
    """A live "model is thinking" status line: a gerund with a glow running
    along it, the dots after it breathing, and a small banana/monkey/jungle
    animation ("act") at the end. `act_index` (from pick_thinking_act(),
    fixed for the whole generation) selects which act plays; the frame
    within it still cycles quickly, and the word keeps changing on its own
    cadence independent of which act is showing.

    The word leads and the act trails, which is what keeps the line as still
    as a proportional font allows: the act is the part whose width changes
    most, so everything its pulse would shove about is placed to its left
    instead, and the act itself has nothing to its right to shove.

    `stalled_for` is how long it has been since the generation last produced
    anything (see generation.py's ticker). Past STALL_AFTER the line says so
    and starts counting: the animation is designed to look alive whether or
    not anything is happening, which is the point while a tool runs and a
    liability once "alive" is all it can honestly claim.

    Everything here comes off `step` — the glow included — so the line is one
    string per frame rather than a fresh one per draw. See `frame_index` for
    why that matters more than the sub-frame smoothness it gives up.
    """
    step = frame_index()
    act = THINKING_ACTS[act_index % len(THINKING_ACTS)]
    frame = act[step % len(act)]
    word = THINKING_WORDS[step // FRAMES_PER_WORD % len(THINKING_WORDS)]
    dots = DOT_CYCLE[step % len(DOT_CYCLE)]

    # The middle of the frame, not its edge. A frame stands for the whole
    # interval it covers, and its two edges are the degenerate positions: at
    # 0 the window is still entirely off the front of the word and nothing is
    # lit at all, and at 1 it has slid entirely past the end.
    sweep = (step % FRAMES_PER_WORD + 0.5) / FRAMES_PER_WORD

    line = f"{_glowed(word, sweep)}{dots:<{DOT_WIDTH}}"
    if stalled_for >= STALL_AFTER:
        line += f"  (still going — {int(stalled_for)}s)"
    return f"{line}  {frame}"
