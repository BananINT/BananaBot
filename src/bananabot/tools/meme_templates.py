"""
tools/meme_templates.py — the meme template catalogue, as data.

One record per template: the picture, when the joke fits, and one named slot
per caption with where it lands in the picture. The slot names are the roles
in the joke ("rejected"/"preferred", not "top"/"bottom"), because a model
that has to write `rejected` next to a caption can't quietly swap it with
the other one the way it could swap two strings in a list.

Box geometry is in fractions of the image, so the renderer doesn't care
what size the file is. Most of the newer templates (and their geometry) are
adapted from memegen's catalogue (https://github.com/jacebrowning/memegen,
MIT); `angle` follows memegen's convention: degrees, counter-clockwise.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

MEME_TEMPLATES_DIR = Path(__file__).parent.parent / "vendor" / "meme_templates"

# outline: white with a black outline, the classic look over a photo.
# khaki:   the same in subtitle yellow, for a second speaker.
# dark:    black on a white panel or sign, no outline.
# sign:    plain white on a dark sign, no outline.
BoxStyle = Literal["outline", "khaki", "dark", "sign"]


@dataclass(frozen=True)
class Box:
    x: float
    y: float
    w: float
    h: float
    style: BoxStyle = "outline"
    angle: float = 0.0
    valign: Literal["top", "center", "bottom"] = "center"
    align: Literal["left", "center"] = "center"


def top(style: BoxStyle = "outline") -> Box:
    return Box(0.0, 0.0, 1.0, 0.2, style, valign="top")


def bottom(style: BoxStyle = "outline") -> Box:
    return Box(0.0, 0.8, 1.0, 0.2, style, valign="bottom")


@dataclass(frozen=True)
class Slot:
    name: str
    # Who or what this caption labels and where it sits, shown to the model.
    where: str
    box: Box
    # Printed when the model leaves the slot out; a slot with one is optional.
    default: str = ""
    optional: bool = False
    # Left out, it repeats this other slot (the same words, later panel).
    same_as: str = ""
    # aLtErNaTiNg CaSe, for Mocking SpongeBob.
    mock: bool = False

    @property
    def required(self) -> bool:
        return not (self.optional or self.default or self.same_as)


@dataclass(frozen=True)
class MemeSpec:
    name: str
    file: str
    # When the joke fits: its shape, not its topic.
    use: str
    slots: tuple[Slot, ...]
    # Example captions by slot name.
    example: dict[str, str] = field(default_factory=dict)

    def slot(self, name: str) -> Slot | None:
        return next((s for s in self.slots if s.name == name), None)


def _spec(name: str, file: str, use: str, *slots: Slot, **example: str) -> MemeSpec:
    return MemeSpec(name, file, use, slots, example)


S = Slot
B = Box

MEME_SPECS: dict[str, MemeSpec] = {
    # ── Multi-panel and labelled-character templates ─────────────────────────
    "drake": _spec(
        "Drake Hotline Bling", "drake.jpg",
        "rejecting the sensible option for the silly one (overused: only when nothing else fits)",
        S("rejected", "what Drake pushes away in disgust (top panel)", B(0.5, 0.0, 0.5, 0.5, "dark")),
        S("preferred", "what Drake happily points at instead (bottom panel)", B(0.5, 0.5, 0.5, 0.5, "dark")),
        rejected="READING THE DOCS", preferred="ASKING THE BOT AT 2AM",
    ),
    "distracted_boyfriend": _spec(
        "Distracted Boyfriend", "distracted_boyfriend.jpg",
        "someone ditching what they should care about for something new and shiny",
        S("temptation", "the shiny new thing he turns to stare at (woman in red, left)", B(0.04, 0.56, 0.34, 0.40, valign="top")),
        S("distracted", "who gets distracted (the guy, center)", B(0.42, 0.32, 0.28, 0.35, valign="top"), default="ME"),
        S("neglected", "what he should be paying attention to (his girlfriend, right)", B(0.68, 0.54, 0.30, 0.40, valign="top")),
        temptation="RUST REWRITE", distracted="ME", neglected="THE DEADLINE TOMORROW",
    ),
    "two_buttons": _spec(
        "Two Buttons", "two_buttons.jpg",
        "agonizing between two options, ideally contradictory or equally bad",
        S("left_button", "first option (left button)", B(0.10, 0.121, 0.30, 0.121, "dark", angle=10)),
        S("right_button", "second option (right button)", B(0.458, 0.083, 0.317, 0.121, "dark", angle=10)),
        S("chooser", "who can't decide (the sweating guy, bottom)", B(0.05, 0.862, 0.9, 0.11, valign="bottom"), optional=True),
        left_button="SLEEP", right_button="ONE MORE GAME", chooser="ME AT 3AM",
    ),
    "buff_doge": _spec(
        "Buff Doge vs. Cheems", "buff_doge.png",
        "a legendary, competent past vs a weak, whiny present",
        S("strong_past", "the legendary old version (buff doge, left)", B(0.02, 0.056, 0.48, 0.306, valign="top")),
        S("weak_present", "the whiny present-day version (crying cheems, right)", B(0.50, 0.139, 0.48, 0.306, valign="top")),
        strong_past="DEVS IN 1995: WROTE AN OS IN 64KB", weak_present="DEVS NOW: NEED 2GB FOR A TODO APP",
    ),
    "woman_yelling_at_cat": _spec(
        "Woman Yelling at Cat", "woman_yelling_at_cat.jpg",
        "an emotional accusation answered by a smug or clueless deadpan reply",
        S("accusation", "the furious accusation (yelling woman, left)", B(0.03, 0.042, 0.44, 0.30, valign="top")),
        S("reply", "the smug or clueless reply (cat at the table, right)", B(0.53, 0.042, 0.44, 0.30, valign="top")),
        accusation="YOU SAID YOU'D FIX IT TODAY", reply="IT WORKS ON MY MACHINE",
    ),
    "change_my_mind": _spec(
        "Change My Mind", "change_my_mind.jpg",
        "a provocative hot take someone would die on a hill for",
        S("hot_take", "the hot take written on the desk sign", B(0.312, 0.483, 0.411, 0.233, "dark", angle=5)),
        S("header", "a caption above the picture (the sign already says CHANGE MY MIND)", B(0.05, 0.042, 0.9, 0.2, valign="top"), optional=True),
        hot_take="PINEAPPLE ON PIZZA IS PEAK CUISINE",
    ),
    "panik_kalm_panik": _spec(
        "Panik Kalm Panik", "panik_kalm_panik.jpg",
        "a scare, a false relief, then an even worse realization",
        S("scare", "the first scare (top, PANIK)", B(0.0, 0.0, 0.5, 0.333, "dark")),
        S("false_relief", "the detail that seems to make it fine (middle, KALM)", B(0.0, 0.333, 0.5, 0.333, "dark")),
        S("worse_realization", "the realization that it's actually worse (bottom, PANIK)", B(0.0, 0.666, 0.5, 0.333, "dark")),
        scare="THE SERVER IS DOWN", false_relief="IT'S ONLY STAGING", worse_realization="STAGING IS PROD",
    ),
    "always_has_been": _spec(
        "Always Has Been", "always_has_been.jpg",
        "a shocking discovery that was obviously true all along",
        S("discovery", "the first astronaut realizing it, as \"WAIT, IT'S ALL X?\"", B(0.18, 0.075, 0.44, 0.267, valign="top")),
        S("reply", "the second astronaut, holding the gun", B(0.60, 0.10, 0.36, 0.267, valign="top"), default="ALWAYS HAS BEEN"),
        S("earth", "a label on the Earth", B(0.02, 0.38, 0.26, 0.2), optional=True),
        discovery="WAIT, IT'S ALL JAVASCRIPT?", reply="ALWAYS HAS BEEN",
    ),
    "spiderman_pointing": _spec(
        "Spider-Man Pointing", "spiderman_pointing.jpg",
        "two people doing the same thing while blaming each other",
        S("left_spiderman", "first accuser (left Spider-Man)", B(0.04, 0.18, 0.38, 0.333, valign="top")),
        S("right_spiderman", "second accuser (right Spider-Man)", B(0.58, 0.13, 0.38, 0.333, valign="top")),
        S("caption", "a caption along the bottom", B(0.05, 0.792, 0.9, 0.167, valign="bottom"), optional=True),
        left_spiderman="ALEX: YOU'RE ALWAYS LATE", right_spiderman="SAM: NO YOU'RE ALWAYS LATE", caption="BOTH ARRIVE AT 21:47",
    ),
    "this_is_fine": _spec(
        "This Is Fine", "this_is_fine.jpg",
        "everything is burning and someone pretends it's fine",
        S("disaster", "what's on fire (top)", B(0.05, 0.042, 0.9, 0.233, valign="top")),
        S("reaction", "the dog's calm line (bottom)", B(0.05, 0.725, 0.9, 0.233, valign="bottom"), default="THIS IS FINE"),
        disaster="47 FAILING TESTS", reaction="SHIP IT",
    ),
    "disaster_girl": _spec(
        "Disaster Girl", "disaster_girl.jpg",
        "someone quietly delighted by the chaos they caused",
        S("disaster", "the chaos burning in the background (top left)", B(0.04, 0.05, 0.55, 0.30, valign="top")),
        S("culprit", "the smirking girl who caused it (bottom right)", B(0.44, 0.65, 0.52, 0.30, valign="bottom")),
        disaster="THE GROUP CHAT AFTER ONE MESSAGE", culprit="ME WHO SAID 'TABS > SPACES'",
    ),
    "tuxedo_pooh": _spec(
        "Tuxedo Winnie the Pooh", "tuxedo_pooh.jpg",
        "the same thing said plainly vs absurdly fancy",
        S("plain", "the plain or crude wording (regular Pooh, top)", B(0.44, 0.0, 0.56, 0.5, "dark")),
        S("fancy", "the same thing said pretentiously (tuxedo Pooh, bottom)", B(0.44, 0.5, 0.56, 0.5, "dark")),
        plain="I DON'T KNOW", fancy="THE ANSWER REMAINS AN OPEN RESEARCH QUESTION",
    ),
    "expanding_brain": _spec(
        "Expanding Brain", "expanding_brain.jpg",
        "ideas getting 'smarter' and dumber at once, in 4 escalating steps",
        S("small_brain", "the normal idea (1st panel, small brain)", B(0.0, 0.0, 0.49, 0.25, "dark")),
        S("glowing_brain", "a 'smarter' idea (2nd panel)", B(0.0, 0.25, 0.49, 0.25, "dark")),
        S("shining_brain", "an even more galaxy-brained idea (3rd panel)", B(0.0, 0.5, 0.49, 0.25, "dark")),
        S("cosmic_brain", "the absurd 'enlightened' idea (4th panel, cosmic brain)", B(0.0, 0.75, 0.49, 0.25, "dark")),
        small_brain="USING PRINT TO DEBUG", glowing_brain="USING A DEBUGGER", shining_brain="WRITING TESTS", cosmic_brain="DELETING THE CODE",
    ),
    "clown_makeup": _spec(
        "Clown Makeup", "clown_makeup.jpg",
        "a 4-step slide into self-delusion",
        S("reasonable_start", "the reasonable start (1st panel)", B(0.0, 0.0, 0.5, 0.25, "dark")),
        S("first_excuse", "the first bad excuse (2nd panel)", B(0.0, 0.25, 0.5, 0.25, "dark")),
        S("doubling_down", "doubling down (3rd panel)", B(0.0, 0.5, 0.5, 0.25, "dark")),
        S("full_clown", "the full clown conclusion (4th panel)", B(0.0, 0.75, 0.5, 0.25, "dark")),
        reasonable_start="I'LL JUST PLAY ONE GAME", first_excuse="OK BEST OF THREE", doubling_down="THE EXAM IS EASY ANYWAY", full_clown="IT'S 5AM",
    ),
    "three_headed_dragon": _spec(
        "Three-Headed Dragon", "three_headed_dragon.jpg",
        "two respectable members of a group and one ridiculous one",
        S("left_head", "the first serious one (fierce head, left)", B(0.0, 0.65, 0.27, 0.13)),
        S("middle_head", "the second serious one (fierce head, middle)", B(0.365, 0.55, 0.27, 0.13)),
        S("derp_head", "the ridiculous one (derpy head with its tongue out, right)", B(0.73, 0.60, 0.27, 0.13)),
        left_head="PYTHON", middle_head="RUST", derp_head="ALEX'S BASH SCRIPT",
    ),
    "running_away_balloon": _spec(
        "Running Away Balloon", "running_away_balloon.jpg",
        "chasing a goal while something keeps holding you back",
        S("goal", "what he reaches for (the balloon, top panel)", B(0.61, 0.10, 0.39, 0.20, "dark")),
        S("obstacle", "what holds him back (pink blob grabbing him, bottom left)", B(0.0, 0.70, 0.27, 0.20, "dark")),
        S("goal_escaping", "the goal drifting away (the balloon, bottom panel)", B(0.785, 0.57, 0.215, 0.20, "dark"), same_as="goal"),
        goal="FINISHING THE PROJECT", obstacle="ONE MORE REFACTOR",
    ),
    "two_guys_on_a_bus": _spec(
        "Two Guys on a Bus", "two_guys_on_a_bus.jpg",
        "the same situation seen by a pessimist and an optimist",
        S("grim_side", "what the miserable guy sees (rock wall, left window)", B(0.0, 0.25, 0.40, 0.30)),
        S("bright_side", "what the happy guy sees (sunny view, right window)", B(0.50, 0.16, 0.40, 0.30)),
        grim_side="THE BUG IS STILL THERE", bright_side="IT'S A FEATURE NOW",
    ),
    "captain_america_elevator": _spec(
        "Captain America Elevator", "captain_america_elevator.jpg",
        "a dad-joke setup, an innocent reply, and a punchline so bad everyone attacks",
        S("question", "the setup question (Cap asks, top panel)", B(0.0, 0.23, 1.0, 0.10, "khaki")),
        S("answer", "the innocent reply (bald agent, middle left)", B(0.0, 0.57, 0.40, 0.08)),
        S("punchline", "the terrible punchline (Cap, middle right) before the fight", B(0.50, 0.56, 0.50, 0.10, "khaki")),
        question="HAVE YOU EVER EATEN A CLOCK?", answer="NO, WHY?", punchline="IT'S TIME CONSUMING",
    ),
    "american_chopper": _spec(
        "American Chopper Argument", "american_chopper.jpg",
        "a heated argument escalating over six alternating lines",
        S("son_1", "the son's opening point (cap, top left)", B(0.0, 0.20, 0.495, 0.13, "khaki")),
        S("dad_1", "the dad's angry reply (beard, top right)", B(0.495, 0.20, 0.505, 0.13)),
        S("son_2", "the son's comeback (middle left)", B(0.0, 0.535, 0.495, 0.13, "khaki")),
        S("dad_2", "the dad's louder reply (middle right)", B(0.495, 0.525, 0.505, 0.14)),
        S("son_3", "the son's last point (bottom left, chair flying)", B(0.0, 0.87, 0.5, 0.13, "khaki")),
        S("dad_3", "the dad's final yelled word (bottom right)", B(0.5, 0.87, 0.5, 0.13)),
        son_1="LET'S USE TABS", dad_1="SPACES ARE THE STANDARD!", son_2="TABS ARE CONFIGURABLE!",
        dad_2="NOBODY CONFIGURES ANYTHING!", son_3="THEN LET'S USE A FORMATTER", dad_3="THAT'S JUST SPACES WITH EXTRA STEPS!",
    ),
    "drowning_high_five": _spec(
        "Drowning High Five", "drowning_high_five.jpg",
        "someone desperate for help gets useless solidarity instead",
        S("drowning", "who needs help (the drowning hand, top left)", B(0.03, 0.33, 0.46, 0.15)),
        S("newcomer", "who shows up (the hand reaching in, top right)", B(0.51, 0.14, 0.20, 0.20)),
        S("useless_reply", "what they say instead of helping (the high five, bottom left)", B(0.03, 0.82, 0.46, 0.15, "khaki")),
        drowning="ME ASKING HOW TO FIX THE BUILD", newcomer="ANOTHER DEV", useless_reply="SAME PROBLEM HERE, ANY UPDATE?",
    ),
    "left_exit_12": _spec(
        "Left Exit 12 Off Ramp", "left_exit_12.jpg",
        "swerving away from the sensible option at the last second",
        S("straight", "the sensible option (straight-ahead sign, left)", B(0.24, 0.15, 0.15, 0.22, "sign")),
        S("exit", "the tempting bad option (exit sign, right)", B(0.53, 0.15, 0.22, 0.22, "sign")),
        S("driver", "who swerves for the exit (the car)", B(0.466, 0.879, 0.32, 0.10, angle=9)),
        straight="GOING TO BED", exit="ONE MORE EPISODE", driver="ME AT 1AM",
    ),
    "grus_plan": _spec(
        "Gru's Plan", "grus_plan.jpg",
        "a confident plan whose third step reveals the flaw",
        S("step_1", "the plan's first step (1st board)", B(0.275, 0.20, 0.207, 0.20, "dark")),
        S("step_2", "the plan's second step (2nd board)", B(0.78, 0.20, 0.205, 0.20, "dark")),
        S("flaw", "the step that goes wrong (3rd board)", B(0.28, 0.70, 0.205, 0.20, "dark")),
        S("flaw_noticed", "the same flaw, now Gru notices (4th board)", B(0.78, 0.70, 0.205, 0.20, "dark"), same_as="flaw"),
        step_1="WRITE THE CODE", step_2="PUSH TO PROD ON FRIDAY", flaw="WEEKEND ON CALL",
    ),
    "epic_handshake": _spec(
        "Epic Handshake", "epic_handshake.jpg",
        "two unlikely groups united by one thing they share",
        S("left_arm", "the first group (left arm)", B(0.016, 0.439, 0.40, 0.40, angle=-45)),
        S("right_arm", "the second group (right arm)", B(0.444, 0.457, 0.40, 0.40, angle=27.5)),
        S("shared", "what they both agree on (above the handshake)", B(0.15, 0.10, 0.50, 0.20)),
        left_arm="FRONTEND DEVS", right_arm="BACKEND DEVS", shared="BLAMING THE DATABASE",
    ),
    "food_at_home": _spec(
        "We Have Food at Home", "food_at_home.jpg",
        "asking for the real thing and getting the sad homemade version",
        S("request", "what you ask for, as \"ME: CAN WE GET X?\" (1st line)", B(0.01, 0.0, 0.98, 0.10, "dark", valign="top", align="left")),
        S("refusal", "the refusal, as \"MOM: WE HAVE X AT HOME\" (2nd line)", B(0.01, 0.10, 0.98, 0.10, "dark", valign="top", align="left")),
        S("at_home", "the sad version, as \"X AT HOME:\" (3rd line, above the picture)", B(0.01, 0.20, 0.98, 0.10, "dark", valign="top", align="left")),
        request="ME: CAN WE GET CHATGPT?", refusal="MOM: WE HAVE CHATGPT AT HOME", at_home="CHATGPT AT HOME:",
    ),
    "jim_whiteboard": _spec(
        "Jim Halpert Whiteboard", "jim_whiteboard.jpg",
        "a reasonable statement followed by a smug follow-up to the camera",
        S("statement", "what Jim writes on the board (top panel)", B(0.029, 0.051, 0.61, 0.22, "dark", angle=1)),
        S("follow_up", "the smug follow-up on the board (bottom panel, Jim looks at the camera)", B(0.02, 0.56, 0.55, 0.35, "dark")),
        statement="IT'S OK TO NOT KNOW REGEX", follow_up="NOBODY KNOWS REGEX",
    ),
    "kombucha_girl": _spec(
        "Kombucha Girl", "kombucha_girl.jpg",
        "disgust at the first try, then reluctant interest",
        S("first_try", "the thing at first: disgusted face (left)", B(0.0, 0.0, 0.5, 0.3, "dark")),
        S("second_try", "the same thing again, now intrigued (right)", B(0.512, 0.0, 0.487, 0.3, "dark")),
        first_try="TRYING VIM", second_try="TRYING VIM AGAIN",
    ),
    "midwit": _spec(
        "Midwit Bell Curve", "midwit.jpg",
        "the simple take, an overthought take, then the same simple take from the genius",
        S("low_iq", "the simple take (low IQ, left)", B(0.02, 0.46, 0.283, 0.10, "dark")),
        S("midwit", "the overthinking, crying take (center, top of the curve)", B(0.13, 0.02, 0.70, 0.10, "dark")),
        S("high_iq", "the same simple take from the genius (hooded, right)", B(0.687, 0.386, 0.283, 0.10, "dark"), same_as="low_iq"),
        low_iq="JUST RESTART IT", midwit="NOOO YOU HAVE TO READ THE LOGS AND FIND THE ROOT CAUSE",
    ),
    "nails_in_sand": _spec(
        "Hammering Nails into Sand", "nails_in_sand.jpg",
        "someone doing hopeless work that can never hold",
        S("worker", "who does the futile work (the man with the hammer)", B(0.039, 0.297, 0.35, 0.10, angle=42)),
        S("tool", "what they use (the nails in the sand)", B(0.407, 0.839, 0.35, 0.10, angle=-20)),
        S("impossible_task", "what it can never hold back (the sea)", B(0.525, 0.279, 0.45, 0.20, angle=-10)),
        worker="ME", tool="CODE COMMENTS", impossible_task="THE NEXT DEV'S CONFUSION",
    ),
    "what_the_hell_is_this": _spec(
        "What the Hell Is This?", "what_the_hell_is_this.jpg",
        "two fine things merged into a cursed hybrid",
        S("thing_a", "the first thing (the big elephant, right)", B(0.79, 0.30, 0.20, 0.10)),
        S("thing_b", "the second thing (the penguin, right)", B(0.68, 0.70, 0.20, 0.10)),
        S("hybrid", "the cursed mix of both (elephant-penguin, left)", B(0.06, 0.68, 0.20, 0.10)),
        S("reaction", "Noah's reaction (bottom)", B(0.0, 0.90, 1.0, 0.10, "khaki"), default="WHAT THE HELL IS THIS?"),
        thing_a="EXCEL", thing_b="DATABASE", hybrid="OUR APP",
    ),
    "no_take_only_throw": _spec(
        "No Take, Only Throw", "no_take_only_throw.jpg",
        "wanting the fun half of something without the part that makes it possible",
        S("request", "the polite request (left panel)", B(0.061, 0.119, 0.21, 0.15, "dark", angle=12)),
        S("refusal", "the refusal (middle panel)", B(0.46, 0.15, 0.18, 0.15, "dark"), default="NO TAKE!!"),
        S("demand", "the demand (right panel)", B(0.70, 0.135, 0.25, 0.15, "dark"), default="ONLY THROW"),
        request="PLS REVIEW MY PR??", refusal="NO CRITICISM!!", demand="ONLY APPROVE",
    ),
    "is_this_a_pigeon": _spec(
        "Is This a Pigeon?", "is_this_a_pigeon.jpg",
        "someone confidently misidentifying something",
        S("who", "the confused person (anime guy, top left)", B(0.15, 0.0, 0.35, 0.20)),
        S("thing", "what they look at (the butterfly)", B(0.71, 0.30, 0.175, 0.10)),
        S("wrong_guess", "their wrong guess, as \"IS THIS A ...?\" (bottom)", B(0.0, 0.80, 1.0, 0.20, "khaki")),
        who="MANAGER", thing="A FOR LOOP", wrong_guess="IS THIS AI?",
    ),
    "mother_ignoring_kid": _spec(
        "Mother Ignoring Kid Drowning", "mother_ignoring_kid.jpg",
        "lavishing attention on one thing while another is literally drowning",
        S("favorite", "what gets all the attention (happy kid being played with)", B(0.33, 0.40, 0.40, 0.15)),
        S("neglected", "what's drowning, ignored (kid in the water, bottom left)", B(0.05, 0.85, 0.40, 0.15)),
        S("caretaker", "who ignores it (the mother)", B(0.60, 0.65, 0.40, 0.15)),
        favorite="MY NEW SIDE PROJECT", neglected="MY ACTUAL JOB", caretaker="ME",
    ),
    "scooby_doo_reveal": _spec(
        "Scooby-Doo Reveal", "scooby_doo_reveal.jpg",
        "unmasking something to reveal what it really was all along",
        S("masked", "what it pretends to be (the ghost, top)", B(0.04, 0.26, 0.30, 0.10)),
        S("unmasked", "what it really is (unmasked villain, bottom)", B(0.04, 0.80, 0.30, 0.10)),
        S("unmasking", "Fred's line while pulling the mask (middle)", B(0.0, 0.36, 1.0, 0.15, "khaki"), default="LET'S SEE WHO YOU REALLY ARE..."),
        S("reaction", "a closing line (bottom)", B(0.0, 0.90, 1.0, 0.10, "khaki"), optional=True),
        masked="AI STARTUP", unmasked="IF STATEMENTS",
    ),
    "anakin_padme": _spec(
        "Anakin and Padmé", "anakin_padme.jpg",
        "a statement, a hopeful assumption, and the silence that crushes it",
        S("statement", "what Anakin says (top left)", B(0.0, 0.399, 0.499, 0.10)),
        S("hopeful", "Padmé's hopeful follow-up, ending in \"RIGHT?\" (top right, smiling)", B(0.502, 0.399, 0.499, 0.10, "khaki")),
        S("worried", "the same follow-up, now worried (bottom right, smile gone)", B(0.502, 0.90, 0.499, 0.10, "khaki"), same_as="hopeful"),
        statement="I PUT IT IN THE BACKLOG", hopeful="SO WE'LL FIX IT LATER, RIGHT?",
    ),
    "same_picture": _spec(
        "They're the Same Picture", "same_picture.jpg",
        "two supposedly different things that are exactly the same",
        S("left_picture", "the first thing (left paper)", B(0.092, 0.045, 0.35, 0.30, "dark", angle=-12)),
        S("right_picture", "the second thing (right paper)", B(0.555, 0.099, 0.45, 0.30, "dark", angle=-12)),
        S("pam", "a label on Pam, who says they're the same", B(0.45, 0.775, 0.40, 0.15), optional=True),
        left_picture="A BUG", right_picture="AN UNDOCUMENTED FEATURE",
    ),
    "say_the_line": _spec(
        "Say the Line, Bart!", "say_the_line.jpg",
        "everyone waiting for someone's predictable catchphrase",
        S("crowd", "the crowd chanting, as \"SAY THE LINE, X!\" (top panel)", B(0.0, 0.33, 1.0, 0.17)),
        S("line", "the catchphrase they always say (bottom panel)", B(0.0, 0.85, 1.0, 0.15)),
        crowd="SAY THE LINE, SENIOR DEV!", line="IT DEPENDS",
    ),
    "will_smith_slap": _spec(
        "Will Smith Slap", "will_smith_slap.jpg",
        "something abruptly smacking down something else",
        S("slapped", "who gets slapped (Chris Rock, left)", B(0.196, 0.286, 0.35, 0.30, angle=44)),
        S("slapper", "who does the slapping (Will Smith, right)", B(0.50, 0.70, 0.35, 0.30)),
        slapped="ME ENJOYING THE WEEKEND", slapper="MONDAY",
    ),
    "mocking_spongebob": _spec(
        "Mocking SpongeBob", "mocking_spongebob.jpg",
        "repeating someone's words back in a mocking voice",
        S("quote", "what someone actually said (top)", top()),
        S("mocking", "the same words, mocked (bottom; aLtErNaTiNg CaSe is automatic)", bottom(), same_as="quote", mock=True),
        quote="IT'S NOT A BUG, IT'S A FEATURE",
    ),
    "spirit_halloween": _spec(
        "Spirit Halloween Costume", "spirit_halloween.jpg",
        "roasting someone as a cheap costume with a list of what's included",
        S("costume", "who the costume is (the name on the bag)", B(0.10, 0.28, 0.35, 0.16)),
        S("includes", "the heading above the list", B(0.10, 0.45, 0.34, 0.05, align="left"), default="INCLUDES:"),
        S("item_1", "first included item", B(0.10, 0.51, 0.34, 0.08, align="left")),
        S("item_2", "second included item", B(0.10, 0.59, 0.34, 0.08, align="left"), optional=True),
        S("item_3", "third included item", B(0.10, 0.67, 0.34, 0.08, align="left"), optional=True),
        costume="THE GUY WHO SAYS \"QUICK QUESTION\"", item_1="- 45 MIN CALL", item_2="- 3 FOLLOW-UPS",
    ),
    "vince_mcmahon": _spec(
        "Vince McMahon Reaction", "vince_mcmahon.jpg",
        "three things in rising order of excitement",
        S("good", "mildly exciting (top, interested)", B(0.0, 0.0, 0.495, 0.315, "dark")),
        S("better", "more exciting (middle, thrilled)", B(0.0, 0.32, 0.495, 0.357, "dark")),
        S("best", "the most exciting (bottom, ecstatic)", B(0.0, 0.68, 0.495, 0.32, "dark")),
        good="PR APPROVED", better="CI PASSES", best="NOBODY ASKS FOR CHANGES",
    ),
    "we_dont_do_that_here": _spec(
        "We Don't Do That Here", "we_dont_do_that_here.jpg",
        "calmly shutting down a bad habit",
        S("offense", "what someone does or suggests (top)", top()),
        S("rebuke", "the calm refusal (bottom)", B(0.10, 0.85, 0.80, 0.15, "khaki", valign="bottom"), default="WE DON'T DO THAT HERE"),
        offense="WHEN SOMEONE PINGS @EVERYONE",
    ),
    "khaby_lame": _spec(
        "Khaby Lame Shrug", "khaby_lame.jpg",
        "an overcomplicated approach next to the obvious simple fix",
        S("overcomplicated", "the overcomplicated problem or solution (top panel)", B(0.02, 0.02, 0.45, 0.47, "dark")),
        S("obvious_fix", "the obvious simple fix (bottom panel, the shrug)", B(0.02, 0.51, 0.45, 0.47, "dark")),
        overcomplicated="WRITING A SCRIPT TO PARSE THE LOGS", obvious_fix="CTRL+F",
    ),
    "out_of_touch": _spec(
        "Am I So Out of Touch?", "out_of_touch.jpg",
        "a moment of self-doubt resolved by blaming everyone else",
        S("self_doubt", "the moment of doubt (top panel)", Box(0.0, 0.30, 1.0, 0.20)),
        S("deflection", "deciding everyone else is wrong (bottom panel)", Box(0.0, 0.80, 1.0, 0.20)),
        self_doubt="IS MY CODE UNREADABLE?", deflection="NO, IT'S THE REVIEWERS WHO ARE WRONG",
    ),
    "types_of_headaches": _spec(
        "Types of Headaches", "types_of_headaches.jpg",
        "the one thing that hurts more than any real headache",
        S("worst", "the worst headache of all (the fully red head)", B(0.50, 0.64, 0.50, 0.08, "dark")),
        worst="A MERGE CONFLICT",
    ),
    "genie_rules": _spec(
        "Genie Rules", "genie_rules.jpg",
        "a wish so cursed the genie adds a fourth rule",
        S("wish", "the wish (bottom left)", B(0.0, 0.48, 0.45, 0.15, "dark")),
        wish="I WISH FOR ALEX TO BE ON TIME",
    ),
    "peter_parker_glasses": _spec(
        "Peter Parker's Glasses", "peter_parker_glasses.jpg",
        "a statement and what it really means once you see clearly",
        S("blurry", "how it's presented (top, no glasses)", B(0.50, 0.0, 0.50, 0.49, "dark")),
        S("clear", "what it really means (bottom, glasses on)", B(0.50, 0.51, 0.50, 0.49, "dark")),
        blurry="\"WE'RE LIKE A FAMILY HERE\"", clear="UNPAID OVERTIME",
    ),
    "happy_then_disappointed": _spec(
        "Expectation vs. Reality", "happy_then_disappointed.jpg",
        "excitement about something, then the disappointing truth",
        S("hope", "what looked great (top, smiling)", B(0.0, 0.0, 0.48, 0.50, "dark")),
        S("reality", "the disappointing truth (bottom, smile gone)", B(0.0, 0.50, 0.48, 0.50, "dark")),
        hope="FREE PIZZA AT THE MEETING", reality="THE MEETING IS 3 HOURS",
    ),
    "inhaling_seagull": _spec(
        "Inhaling Seagull", "inhaling_seagull.jpg",
        "a quiet start building up to a full-volume scream",
        S("inhale", "the quiet start, a word or two (seagull inhaling, top)", B(0.0, 0.24, 0.25, 0.10)),
        S("scream", "the rest, screamed (bottom)", B(0.0, 0.75, 1.0, 0.25, valign="bottom")),
        inhale="WHO", scream="PUSHED TO MAIN ON FRIDAY?!",
    ),
    # ── Classic top/bottom captions ──────────────────────────────────────────
    "hide_the_pain_harold": _spec(
        "Hide the Pain Harold", "hide_the_pain_harold.jpg",
        "smiling politely through something painful",
        S("situation", "the painful situation (top)", top()),
        S("smiling_through", "what he smiles through (bottom)", bottom()),
        situation="WHEN THE INTERN ASKS", smiling_through="WHY THE CODE IS SO OLD",
    ),
    "success_kid": _spec(
        "Success Kid", "success_kid.jpg",
        "a small, smug victory",
        S("setup", "the situation (top)", top()),
        S("win", "the little win (bottom)", bottom()),
        setup="FORGOT TO STUDY", win="EXAM GOT CANCELLED",
    ),
    "roll_safe": _spec(
        "Roll Safe", "roll_safe.jpg",
        "'genius' logic that is technically correct and obviously dumb",
        S("premise", "the premise (top)", top()),
        S("loophole", "the 'smart' conclusion (bottom)", bottom()),
        premise="CAN'T HAVE BUGS", loophole="IF YOU NEVER SHIP",
    ),
    "not_sure_if": _spec(
        "Futurama Fry", "not_sure_if.jpg",
        "unable to tell which of two explanations is true",
        S("first_guess", "\"NOT SURE IF ...\" (top)", top()),
        S("second_guess", "\"OR ...\" (bottom)", bottom()),
        first_guess="NOT SURE IF IT'S FIXED", second_guess="OR JUST NOT REPRODUCING",
    ),
    "one_does_not_simply": _spec(
        "One Does Not Simply", "one_does_not_simply.jpg",
        "something that sounds easy but never is",
        S("intro", "the opening (top)", top(), default="ONE DOES NOT SIMPLY"),
        S("task", "the deceptively hard thing (bottom)", bottom()),
        task="CHANGE ONE LINE OF CSS",
    ),
    "what_if_i_told_you": _spec(
        "Matrix Morpheus", "what_if_i_told_you.jpg",
        "revealing a mind-blowing (or painfully obvious) truth",
        S("intro", "the opening (top)", top(), default="WHAT IF I TOLD YOU"),
        S("revelation", "the revelation (bottom)", bottom()),
        revelation="THE CLOUD IS SOMEONE ELSE'S COMPUTER",
    ),
    "stonks": _spec(
        "Stonks", "stonks.jpg",
        "a dumb move celebrated as a brilliant investment",
        S("move", "the questionable move (top)", top()),
        S("verdict", "the verdict (bottom)", bottom(), default="STONKS"),
        move="BUYING A 4TH MECHANICAL KEYBOARD",
    ),
    "and_its_gone": _spec(
        "And It's Gone", "and_its_gone.jpg",
        "something valuable vanishing instantly",
        S("plan", "the plan for it (top)", top()),
        S("gone", "the punchline (bottom)", bottom(), default="...AAAND IT'S GONE"),
        plan="MY MOTIVATION ON MONDAY MORNING",
    ),
    "honest_work": _spec(
        "It Ain't Much, but It's Honest Work", "honest_work.jpg",
        "proudly presenting a tiny accomplishment",
        S("achievement", "the tiny accomplishment (top)", top()),
        S("tagline", "the humble line (bottom)", bottom(), default="IT AIN'T MUCH, BUT IT'S HONEST WORK"),
        achievement="FIXED A TYPO IN THE README",
    ),
    "why_not_both": _spec(
        "Why Not Both?", "why_not_both.jpg",
        "refusing to choose between two options",
        S("dilemma", "the two options (top)", top()),
        S("answer", "the answer (bottom)", Box(0.0, 0.75, 1.0, 0.2, valign="bottom"), default="WHY NOT BOTH?"),
        dilemma="TABS OR SPACES?",
    ),
    "take_my_money": _spec(
        "Shut Up and Take My Money", "take_my_money.jpg",
        "instantly wanting to pay for something",
        S("thing", "the irresistible thing (top)", top()),
        S("reaction", "the reaction (bottom)", bottom(), default="SHUT UP AND TAKE MY MONEY!"),
        thing="A KEYBOARD THAT WRITES THE TESTS",
    ),
    "condescending_wonka": _spec(
        "Condescending Wonka", "condescending_wonka.jpg",
        "sarcastically mocking someone's naive claim",
        S("question", "the condescending question, as \"OH, YOU ...?\" (top)", top()),
        S("sarcasm", "the sarcastic follow-up (bottom)", bottom()),
        question="OH, YOU WATCHED ONE TUTORIAL?", sarcasm="TELL ME MORE ABOUT ARCHITECTURE",
    ),
    "afraid_to_ask": _spec(
        "Afraid to Ask Andy", "afraid_to_ask.jpg",
        "not knowing something everyone assumes you know",
        S("unknown", "what you don't know (top)", top()),
        S("too_late", "the admission (bottom)", bottom(), default="AND AT THIS POINT I'M TOO AFRAID TO ASK"),
        unknown="I STILL DON'T KNOW WHAT KUBERNETES DOES",
    ),
    "that_would_be_great": _spec(
        "That Would Be Great", "that_would_be_great.jpg",
        "a passive-aggressive request from a boss",
        S("request", "the request, as \"YEAH, IF YOU COULD ...\" (top)", top()),
        S("closer", "the closer (bottom)", bottom(), default="THAT'D BE GREAT"),
        request="YEAH, IF YOU COULD COME IN ON SATURDAY",
    ),
    "x_everywhere": _spec(
        "X, X Everywhere", "x_everywhere.jpg",
        "something suddenly showing up absolutely everywhere",
        S("thing", "the thing (top)", top()),
        S("everywhere", "\"X EVERYWHERE\" (bottom)", bottom()),
        thing="AI", everywhere="AI EVERYWHERE",
    ),
    "yall_got_any_more": _spec(
        "Y'all Got Any More of Them", "yall_got_any_more.jpg",
        "desperately craving more of something",
        S("ask", "the opening (top)", top(), default="Y'ALL GOT ANY MORE OF THEM"),
        S("craving", "what he's craving (bottom)", bottom()),
        craving="GREEN CI RUNS",
    ),
    "schrute_facts": _spec(
        "Schrute Facts", "schrute_facts.jpg",
        "a pedantic correction of a common saying",
        S("claim", "the claim, as a question (top)", top()),
        S("correction", "Dwight's correction, starting \"FALSE.\" (bottom)", bottom()),
        claim="SLEEP IS FOR THE WEAK?", correction="FALSE. SLEEP IS FOR THE COMPILER TO FINISH",
    ),
    "none_of_my_business": _spec(
        "But That's None of My Business", "none_of_my_business.jpg",
        "a petty observation followed by a smug sip of tea",
        S("observation", "the petty observation (top)", top()),
        S("sip", "the closer (bottom)", bottom(), default="BUT THAT'S NONE OF MY BUSINESS"),
        observation="SOMEONE'S \"QUICK FIX\" BROKE PROD AGAIN",
    ),
    "ancient_aliens": _spec(
        "Ancient Aliens Guy", "ancient_aliens.jpg",
        "explaining something mundane with an absurd conspiracy",
        S("mystery", "the unexplained thing (top)", top()),
        S("answer", "the absurd explanation (bottom)", bottom(), default="ALIENS"),
        mystery="CODE WORKS AND NOBODY KNOWS WHY",
    ),
}
