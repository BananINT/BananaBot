"""
tools/meme_tools.py — Fetch and attach Reddit memes using Meme-Api (meme-api.com).

Integrates https://github.com/D3vd/Meme_Api to allow BananaBot and the AI model
to retrieve random or topic-specific memes, download their image/GIF bytes, and
queue them for direct Discord attachment.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import json
import os
from pathlib import Path
import random
import re
from typing import Annotated, Any, Literal

import httpx

from bananabot.log import get_logger
from bananabot.tools.image_tools import destination_upload_limit, hold_image

log = get_logger(__name__)

MEME_API_BASE_URL = os.getenv("MEME_API_BASE_URL", "https://meme-api.com").rstrip("/")
FETCH_TIMEOUT_SECONDS = 12.0
USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
)

# Friendly aliases mapping common keywords/topics to popular subreddits
TOPIC_ALIASES: dict[str, str] = {
    "programming": "ProgrammerHumor",
    "programmer": "ProgrammerHumor",
    "coding": "ProgrammerHumor",
    "code": "ProgrammerHumor",
    "dev": "ProgrammerHumor",
    "developer": "ProgrammerHumor",
    "wholesome": "wholesomememes",
    "history": "historymemes",
    "historical": "historymemes",
    "anime": "animemes",
    "gaming": "gamingmemes",
    "games": "gamingmemes",
    "game": "gamingmemes",
    "science": "sciencememes",
    "math": "mathmemes",
    "maths": "mathmemes",
    "linux": "linuxmemes",
    "cat": "catmemes",
    "cats": "catmemes",
    "dog": "dogmemes",
    "dogs": "dogmemes",
    "dank": "dankmemes",
    "me_irl": "me_irl",
    "meirl": "me_irl",
}


def sanitize_subreddit(raw: str) -> str:
    """Normalize and map topic aliases or strip prefixes from subreddit names."""
    cleaned = raw.strip().lstrip("/")
    if cleaned.lower().startswith("r/"):
        cleaned = cleaned[2:]
    key = cleaned.lower()
    if key in TOPIC_ALIASES:
        return TOPIC_ALIASES[key]
    return re.sub(r"[^a-zA-Z0-9_]", "", cleaned)


def is_current_channel_nsfw() -> bool:
    """Check if the current Discord context channel allows NSFW content."""
    try:
        from bananabot.tools.discord_context import current as current_discord_context

        ctx = current_discord_context()
        channel = ctx.channel
        if channel is None:
            return False
        if hasattr(channel, "is_nsfw") and callable(channel.is_nsfw):
            return bool(channel.is_nsfw())
        return bool(getattr(channel, "nsfw", False))
    except Exception:
        return False


async def fetch_meme_data(
    client: httpx.AsyncClient, subreddit: str = "", count: int = 1
) -> list[dict[str, Any]] | None:
    """Fetch raw meme metadata from Meme-Api endpoint."""
    sub = sanitize_subreddit(subreddit)
    if sub and count > 1:
        url = f"{MEME_API_BASE_URL}/gimme/{sub}/{count}"
    elif sub:
        url = f"{MEME_API_BASE_URL}/gimme/{sub}"
    elif count > 1:
        url = f"{MEME_API_BASE_URL}/gimme/{count}"
    else:
        url = f"{MEME_API_BASE_URL}/gimme"

    resp = await client.get(url)
    if resp.status_code == 404:
        return None
    resp.raise_for_status()
    payload = resp.json()
    if "memes" in payload:
        return payload["memes"]
    if isinstance(payload, dict) and "url" in payload:
        return [payload]
    return None


async def download_image_bytes(
    client: httpx.AsyncClient, url: str
) -> tuple[bytes, str] | None:
    """Download image/gif bytes and return (data, extension) or None if invalid/oversized."""
    try:
        async with client.stream("GET", url) as resp:
            if resp.status_code != 200:
                return None
            content_type = (resp.headers.get("Content-Type") or "").split(";")[0].strip().lower()
            if not content_type.startswith("image/"):
                return None

            limit = destination_upload_limit()
            declared_length = int(resp.headers.get("Content-Length", "0") or 0)
            if declared_length > limit:
                return None
            data = bytearray()
            async for chunk in resp.aiter_bytes(65536):
                data.extend(chunk)
                if len(data) > limit:
                    log.warning(f"Meme from {url} exceeds this channel's upload limit.")
                    return None

        ext = content_type.split("/")[-1].lower() or "png"
        if ext == "jpeg":
            ext = "jpg"
        return bytes(data), ext
    except Exception as exc:
        log.warning(f"Failed to download meme image from {url}: {exc}")
        return None


async def fetch_meme(
    subreddit: Annotated[
        str,
        "Optional subreddit name or topic (e.g. 'wholesomememes', 'ProgrammerHumor', 'me_irl', 'dankmemes', 'historymemes'). "
        "Leave empty to fetch from popular default meme subreddits.",
    ] = "",
) -> str:
    """
    Fetch a random meme from Reddit (via Meme-Api) and attach it directly to your Discord reply.

    Downloads the meme image and attaches it to the response. Accompany the meme with your commentary.

    Args:
        subreddit: Optional subreddit name to fetch from. Leave empty to fetch from default meme subreddits.
    """
    clean_sub = sanitize_subreddit(subreddit)
    channel_nsfw = is_current_channel_nsfw()

    headers = {"User-Agent": USER_AGENT}
    try:
        async with httpx.AsyncClient(headers=headers, timeout=FETCH_TIMEOUT_SECONDS, follow_redirects=True) as client:
            # We request up to 3 candidates in case of NSFW filtering or download failure
            candidates = await fetch_meme_data(client, clean_sub, count=3)
            if not candidates:
                sub_label = f"r/{clean_sub}" if clean_sub else "default subreddits"
                return f"Error: No memes found for {sub_label}."

            for candidate in candidates:
                is_nsfw = bool(candidate.get("nsfw", False))
                if is_nsfw and not channel_nsfw:
                    log.info(f"Skipping NSFW meme from r/{candidate.get('subreddit')} in SFW channel.")
                    continue

                media_url = candidate.get("url", "")
                if not media_url:
                    continue

                download_res = await download_image_bytes(client, media_url)
                if download_res is None:
                    continue

                data, ext = download_res
                post_id = candidate.get("postLink", "").rsplit("/", 1)[-1] or "img"
                sub_name = candidate.get("subreddit", "memes")
                is_spoiler = bool(candidate.get("spoiler", False))
                spoiler_prefix = "SPOILER_" if is_spoiler else ""
                filename = f"{spoiler_prefix}meme_{sub_name}_{post_id}.{ext}"

                title = candidate.get("title", "Meme").strip()
                author = candidate.get("author", "unknown").strip()
                ups = candidate.get("ups", 0)
                post_link = candidate.get("postLink", media_url)

                hold_image(filename, data, f"Meme: {title}")
                log.info(f"Attached meme '{title}' from r/{sub_name} by u/{author} ({len(data) // 1024}KB)")

                return (
                    f"[Meme attached to reply]\n"
                    f"Title: {title}\n"
                    f"Subreddit: r/{sub_name}\n"
                    f"Author: u/{author}\n"
                    f"Score: {ups:,} upvotes\n"
                    f"Post URL: {post_link}"
                )

            # If all candidates were filtered due to NSFW
            if all(c.get("nsfw", False) for c in candidates) and not channel_nsfw:
                return "Notice: The requested subreddit or meme contains NSFW content, which cannot be displayed in a non-NSFW channel."

            return "Error: Could not download a suitable meme image at this time."

    except httpx.HTTPStatusError as err:
        log.warning(f"Meme-Api returned HTTP error: {err}")
        return f"Error: Meme API returned status {err.response.status_code}."
    except Exception as exc:
        log.warning(f"Meme fetch failed: {exc}")
        return f"Error fetching meme: {exc}"


# Alias for model convenience
get_meme = fetch_meme


# ── Generative Meme Studio ───────────────────────────────────────────────────

MEME_TEMPLATES_DIR = Path(__file__).parent.parent / "vendor" / "meme_templates"

MemeTemplate = Literal[
    "distracted_boyfriend",
    "two_buttons",
    "buff_doge",
    "woman_yelling_at_cat",
    "change_my_mind",
    "panik_kalm_panik",
    "always_has_been",
    "spiderman_pointing",
    "this_is_fine",
    "disaster_girl",
    "tuxedo_pooh",
    "drake",
    "expanding_brain",
    "clown_makeup",
]


@dataclass(frozen=True)
class MemeSpec:
    """Everything the model and the renderer need to know about one template.

    One record per template, so the tool description, the /automeme prompt
    and the slot validation can't drift apart — they used to be three
    hand-written lists, and change_my_mind's slot order disagreed between
    them, which put the header on the sign.
    """

    file: str
    w: int
    h: int
    mime: str
    use: str
    # (what goes in the slot, shown to the model) in reading order.
    slots: tuple[str, ...]
    example: tuple[str, ...]
    # Captions the model must supply; the rest have a default or are optional.
    required: int


MEME_SPECS: dict[str, MemeSpec] = {
    "distracted_boyfriend": MemeSpec(
        "distracted_boyfriend.jpg", 1200, 800, "image/jpeg",
        "someone ditching what they should do for something new and shiny",
        ("the shiny temptation (woman in red, left)", "who gets tempted (guy, center; defaults to ME)", "the neglected duty (girlfriend, right)"),
        ("RUST REWRITE", "ME", "THE DEADLINE TOMORROW"),
        1,
    ),
    "two_buttons": MemeSpec(
        "two_buttons.jpg", 600, 908, "image/jpeg",
        "agonizing between two options, ideally contradictory or equally bad",
        ("left button", "right button", "the sweating guy (optional)"),
        ("SLEEP", "ONE MORE GAME", "ME AT 3AM"),
        2,
    ),
    "buff_doge": MemeSpec(
        "buff_doge.png", 937, 720, "image/png",
        "a legendary, competent past vs a weak, whiny present",
        ("strong past version (buff doge, left)", "weak present version (crying cheems, right)"),
        ("DEVS IN 1995: WROTE AN OS IN 64KB", "DEVS NOW: NEED 2GB FOR A TODO APP"),
        2,
    ),
    "woman_yelling_at_cat": MemeSpec(
        "woman_yelling_at_cat.jpg", 931, 600, "image/jpeg",
        "an emotional accusation answered by a smug or clueless deadpan reply",
        ("the furious accusation (woman, left)", "the smug or clueless reply (cat, right)"),
        ("YOU SAID YOU'D FIX IT TODAY", "IT WORKS ON MY MACHINE"),
        2,
    ),
    "change_my_mind": MemeSpec(
        "change_my_mind.jpg", 754, 600, "image/jpeg",
        "a provocative hot take someone would die on a hill for",
        ("the hot take (written on the desk sign)", "header above the image (optional; the sign already says CHANGE MY MIND)"),
        ("PINEAPPLE ON PIZZA IS PEAK CUISINE",),
        1,
    ),
    "panik_kalm_panik": MemeSpec(
        "panik_kalm_panik.jpg", 600, 839, "image/jpeg",
        "a scare, a false relief, then an even worse realization",
        ("the first scare (panik)", "the false relief (kalm)", "the worse realization (panik)"),
        ("THE SERVER IS DOWN", "IT'S ONLY STAGING", "STAGING IS PROD"),
        1,
    ),
    "always_has_been": MemeSpec(
        "always_has_been.jpg", 1066, 600, "image/jpeg",
        "a shocking discovery that was obviously true all along",
        ("first astronaut: \"WAIT, IT'S ALL X?\"", "second astronaut with gun (defaults to ALWAYS HAS BEEN)", "label on the Earth (optional)"),
        ("WAIT, IT'S ALL JAVASCRIPT?", "ALWAYS HAS BEEN"),
        1,
    ),
    "spiderman_pointing": MemeSpec(
        "spiderman_pointing.jpg", 838, 600, "image/jpeg",
        "two people doing the same thing while blaming each other",
        ("left Spider-Man", "right Spider-Man", "bottom caption (optional)"),
        ("ALEX: YOU'RE ALWAYS LATE", "SAM: NO YOU'RE ALWAYS LATE", "BOTH ARRIVE AT 21:47"),
        2,
    ),
    "this_is_fine": MemeSpec(
        "this_is_fine.jpg", 617, 600, "image/jpeg",
        "everything is burning and someone pretends it's fine",
        ("what's on fire", "the calm reaction (defaults to THIS IS FINE)"),
        ("47 FAILING TESTS", "SHIP IT"),
        1,
    ),
    "disaster_girl": MemeSpec(
        "disaster_girl.jpg", 800, 600, "image/jpeg",
        "someone quietly delighted by the chaos they caused",
        ("the disaster in the background", "the smirking culprit"),
        ("THE GROUP CHAT AFTER ONE MESSAGE", "ME WHO SAID 'TABS > SPACES'"),
        2,
    ),
    "tuxedo_pooh": MemeSpec(
        "tuxedo_pooh.jpg", 1000, 600, "image/jpeg",
        "the same thing said plainly vs absurdly fancy",
        ("plain or crude wording (regular Pooh)", "pretentious wording (tuxedo Pooh)"),
        ("I DON'T KNOW", "THE ANSWER REMAINS AN OPEN RESEARCH QUESTION"),
        2,
    ),
    "drake": MemeSpec(
        "drake.jpg", 1200, 1200, "image/jpeg",
        "rejecting the sensible option for the silly one (overused: only when nothing else fits)",
        ("what Drake rejects (top)", "what Drake prefers (bottom)"),
        ("READING THE DOCS", "ASKING THE BOT AT 2AM"),
        2,
    ),
    "expanding_brain": MemeSpec(
        "expanding_brain.jpg", 857, 1202, "image/jpeg",
        "ideas getting 'smarter' and dumber at once, in 4 escalating steps",
        ("small brain", "glowing brain", "shining brain", "cosmic brain"),
        ("USING PRINT TO DEBUG", "USING A DEBUGGER", "WRITING TESTS", "DELETING THE CODE"),
        4,
    ),
    "clown_makeup": MemeSpec(
        "clown_makeup.jpg", 750, 798, "image/jpeg",
        "a 4-step slide into self-delusion",
        ("reasonable start", "first bad excuse", "doubling down", "full clown"),
        ("I'LL JUST PLAY ONE GAME", "OK BEST OF THREE", "THE EXAM IS EASY ANYWAY", "IT'S 5AM"),
        4,
    ),
}

# Shapes the renderer and the /automeme command read; derived, never edited.
SUPPORTED_TEMPLATES: dict[str, dict[str, Any]] = {
    key: {"file": spec.file, "w": spec.w, "h": spec.h, "mime": spec.mime}
    for key, spec in MEME_SPECS.items()
}
TEMPLATE_SLOTS: dict[str, list[str]] = {
    "drake": ["disapproval", "approval"],
    "distracted_boyfriend": ["new_distraction", "distracted_person", "ignored_thing"],
    "two_buttons": ["left_button", "right_button", "sweating_person"],
    "buff_doge": ["buff_doge", "cheems"],
    "expanding_brain": ["stage_1", "stage_2", "stage_3", "stage_4"],
    "clown_makeup": ["stage_1", "stage_2", "stage_3", "stage_4"],
    "woman_yelling_at_cat": ["woman_yelling", "cat_reaction"],
    "change_my_mind": ["sign_statement", "header"],
    "panik_kalm_panik": ["initial_panik", "kalm_relief", "realization_panik"],
    "always_has_been": ["astronaut_1", "astronaut_2", "earth"],
    "spiderman_pointing": ["spiderman_1", "spiderman_2", "caption"],
    "this_is_fine": ["disaster", "reaction"],
    "disaster_girl": ["catastrophe", "smirking_girl"],
    "tuxedo_pooh": ["casual", "fancy"],
}


def template_guide(key: str) -> str:
    """One template, spelled out the way a model needs it to call correctly:
    when it's funny, exactly how many captions and which goes where, and an
    example set of captions.

    The example is captions, not a call written out as source: a call shape
    in prose is what a small model copies into its reply instead of making
    the tool call (see engines.payloads.strip_args_section).
    """
    spec = MEME_SPECS[key]
    slots = "; ".join(f"{i + 1}) {desc}" for i, desc in enumerate(spec.slots))
    example = " / ".join(spec.example)
    count = (
        f"{spec.required}" if spec.required == len(spec.slots)
        else f"{spec.required} to {len(spec.slots)}"
    )
    return (
        f"- {key}: {spec.use}.\n"
        f"    {count} captions: {slots}\n"
        f"    example captions: {example}"
    )


# Recently generated templates per channel, newest last. In memory only: it
# exists to stop the same template three times in a row, which is a
# conversation-scale problem, not one worth persisting.
RECENT_TEMPLATE_MEMORY = 4
_recent_templates: dict[int, deque[str]] = {}


def recent_templates(channel_id: int | None) -> list[str]:
    if channel_id is None:
        return []
    return list(_recent_templates.get(channel_id, ()))


def _remember_template(channel_id: int | None, key: str) -> None:
    if channel_id is None:
        return
    _recent_templates.setdefault(channel_id, deque(maxlen=RECENT_TEMPLATE_MEMORY)).append(key)


def suggest_templates(channel_id: int | None, count: int = 4) -> list[str]:
    """A random shortlist that skips what this channel just saw.

    Models pick the first familiar name in a list, and the first familiar
    name is always drake. Leading with a fresh random handful is what
    actually spreads the picks around.
    """
    recent = set(recent_templates(channel_id))
    fresh = [k for k in MEME_SPECS if k not in recent and k != "drake"]
    return random.sample(fresh, min(count, len(fresh)))


def _resolve_meme_slots(
    template: str,
    top_text: str = "",
    bottom_text: str = "",
    extra_text: str = "",
    fourth_text: str = "",
    middle_text: str = "",
    texts: list[str] | None = None,
    **kwargs: Any,
) -> list[str]:
    """Resolve indefinite text lists, keyword slots, or positional arguments into template slots."""
    raw_texts: list[str] = []

    # 1. texts list provided directly
    if texts and isinstance(texts, list):
        raw_texts = [str(t).strip() for t in texts]

    # 2. Named slot parameters in kwargs (e.g. initial_panik="...", kalm_relief="...")
    elif any(k in kwargs for k in TEMPLATE_SLOTS.get(template, [])):
        expected_slots = TEMPLATE_SLOTS.get(template, [])
        raw_texts = [str(kwargs.get(k, "")).strip() for k in expected_slots]

    # 3. Positional / keyword fallback
    else:
        pos_parts = []
        if top_text:
            pos_parts.append(top_text.strip())
        if middle_text:
            pos_parts.append(middle_text.strip())
        if bottom_text:
            pos_parts.append(bottom_text.strip())
        if extra_text:
            pos_parts.append(extra_text.strip())
        if fourth_text:
            pos_parts.append(fourth_text.strip())
        for k, v in kwargs.items():
            if isinstance(v, str) and v.strip() and v not in pos_parts:
                pos_parts.append(v.strip())
        raw_texts = pos_parts

    if not any(raw_texts):
        return []

    # Trim trailing empty strings while preserving interior ones
    while raw_texts and not raw_texts[-1]:
        raw_texts.pop()

    # Template-specific slot mapping and smart fallbacks
    if template == "distracted_boyfriend":
        # Slot 1: New distraction (red dress)
        # Slot 2: Distracted boyfriend (center)
        # Slot 3: Ignored girlfriend (blue dress)
        if len(raw_texts) == 1:
            return [raw_texts[0], "ME", ""]
        if len(raw_texts) == 2:
            return [raw_texts[0], "ME", raw_texts[1]]
        return raw_texts[:3]

    if template == "always_has_been":
        # Slot 1: Astronaut 1 ("Wait, it's all X?")
        # Slot 2: Astronaut 2 ("Always has been.")
        # Slot 3: Optional Earth label
        if len(raw_texts) == 1:
            return [raw_texts[0], "ALWAYS HAS BEEN."]
        return raw_texts

    if template == "this_is_fine":
        if len(raw_texts) == 1:
            return [raw_texts[0], "THIS IS FINE"]
        return raw_texts

    if template == "panik_kalm_panik":
        if len(raw_texts) == 1:
            return [raw_texts[0], "KALM", "PANIK"]
        if len(raw_texts) == 2:
            return [raw_texts[0], "KALM", raw_texts[1]]
        if len(raw_texts) >= 3:
            calm_words = ("kalm", "calm", "relief", "safe", "just", "whew", "phew", "ok", "fine", "fixed", "solved")
            panic_words = ("panik", "panic", "prod", "crash", "broke", "worse", "fired", "fail", "alert", "error", "dead")
            t2, t3 = raw_texts[1], raw_texts[2]
            t3_calm = any(w in t3.lower() for w in calm_words)
            t2_panic = any(w in t2.lower() for w in panic_words)
            if t3_calm or t2_panic:
                return [raw_texts[0], t3, t2]
            return [raw_texts[0], t2, t3]

    return raw_texts


def _build_meme_html(
    template: str,
    slots: list[str],
) -> str:
    import base64
    import html

    info = SUPPORTED_TEMPLATES[template]
    tpl_path = MEME_TEMPLATES_DIR / info["file"]
    b64_img = base64.b64encode(tpl_path.read_bytes()).decode("ascii")
    mime = info["mime"]
    w, h = info["w"], info["h"]

    t1 = html.escape(slots[0].strip().upper()) if len(slots) > 0 else ""
    t2 = html.escape(slots[1].strip().upper()) if len(slots) > 1 else ""
    t3 = html.escape(slots[2].strip().upper()) if len(slots) > 2 else ""
    t4 = html.escape(slots[3].strip().upper()) if len(slots) > 3 else ""

    if template == "drake":
        content = f"""
        <div class="box" style="top: 0; right: 0; width: 50%; height: 50%; padding: 40px; font-size: 46px; color: #111;">{t1}</div>
        <div class="box" style="top: 50%; right: 0; width: 50%; height: 50%; padding: 40px; font-size: 46px; color: #111;">{t2}</div>
        """
    elif template == "distracted_boyfriend":
        # Slot 1: girl in red (left), Slot 2: boyfriend (center), Slot 3: girlfriend in blue (right)
        content = f"""
        <div class="box outline" style="left: 4%; top: 56%; width: 34%; max-height: 40%; font-size: 38px;">{t1}</div>
        <div class="box outline" style="left: 42%; top: 32%; width: 28%; max-height: 35%; font-size: 34px;">{t2}</div>
        <div class="box outline" style="left: 68%; top: 54%; width: 30%; max-height: 40%; font-size: 38px;">{t3}</div>
        """
    elif template == "two_buttons":
        # Slot 1: left button, Slot 2: right button, Slot 3: sweating guy caption
        content = f"""
        <div class="box button-text" style="left: 60px; top: 110px; width: 180px; height: 110px; transform: rotate(-10deg); font-size: 22px;">{t1}</div>
        <div class="box button-text" style="left: 275px; top: 75px; width: 190px; height: 110px; transform: rotate(-10deg); font-size: 22px;">{t2}</div>
        <div class="box outline" style="left: 5%; bottom: 25px; width: 90%; max-height: 100px; font-size: 28px;">{t3}</div>
        """
    elif template == "buff_doge":
        # Slot 1: Buff Doge (left), Slot 2: Cheems (right)
        content = f"""
        <div class="box outline" style="left: 2%; top: 40px; width: 48%; max-height: 220px; font-size: 38px; padding: 15px;">{t1}</div>
        <div class="box outline" style="right: 2%; top: 100px; width: 48%; max-height: 220px; font-size: 34px; padding: 15px;">{t2}</div>
        """
    elif template == "expanding_brain":
        # 4 progressive stages on left side
        content = f"""
        <div class="box" style="top: 0; left: 0; width: 49%; height: 25%; font-size: 28px; padding: 25px; color: #111;">{t1}</div>
        <div class="box" style="top: 25%; left: 0; width: 49%; height: 25%; font-size: 28px; padding: 25px; color: #111;">{t2}</div>
        <div class="box" style="top: 50%; left: 0; width: 49%; height: 25%; font-size: 28px; padding: 25px; color: #111;">{t3}</div>
        <div class="box" style="top: 75%; left: 0; width: 49%; height: 25%; font-size: 28px; padding: 25px; color: #111;">{t4}</div>
        """
    elif template == "clown_makeup":
        # 4 progressive stages on left side
        content = f"""
        <div class="box" style="top: 0; left: 0; width: 50%; height: 25%; font-size: 26px; padding: 20px; color: #111;">{t1}</div>
        <div class="box" style="top: 25%; left: 0; width: 50%; height: 25%; font-size: 26px; padding: 20px; color: #111;">{t2}</div>
        <div class="box" style="top: 50%; left: 0; width: 50%; height: 25%; font-size: 26px; padding: 20px; color: #111;">{t3}</div>
        <div class="box" style="top: 75%; left: 0; width: 50%; height: 25%; font-size: 26px; padding: 20px; color: #111;">{t4}</div>
        """
    elif template == "woman_yelling_at_cat":
        # Slot 1: yelling woman (left), Slot 2: confused cat (right)
        content = f"""
        <div class="box outline" style="left: 3%; top: 25px; width: 44%; max-height: 180px; font-size: 32px; padding: 10px;">{t1}</div>
        <div class="box outline" style="right: 3%; top: 25px; width: 44%; max-height: 180px; font-size: 32px; padding: 10px;">{t2}</div>
        """
    elif template == "change_my_mind":
        # Slot 1 on the desk sign, optional Slot 2 as a header above
        sign_text = t1
        header_html = f'<div class="box outline" style="left: 5%; top: 25px; width: 90%; max-height: 120px; font-size: 32px;">{t2}</div>' if t2 else ""
        content = f"""
        {header_html}
        <div class="box" style="left: 235px; top: 290px; width: 310px; height: 140px; transform: rotate(-5deg); font-size: 24px; color: #1a1a1a; padding: 10px;">{sign_text}</div>
        """
    elif template == "panik_kalm_panik":
        # Slot 1: panik (top), Slot 2: kalm (middle), Slot 3: panik (bottom)
        p1 = t1
        p2 = t2 or "KALM"
        p3 = t3 or "PANIK"
        content = f"""
        <div class="box" style="top: 0; left: 0; width: 50%; height: 33.3%; font-size: 24px; padding: 18px; color: #111;">{p1}</div>
        <div class="box" style="top: 33.3%; left: 0; width: 50%; height: 33.3%; font-size: 24px; padding: 18px; color: #111;">{p2}</div>
        <div class="box" style="top: 66.6%; left: 0; width: 50%; height: 33.3%; font-size: 24px; padding: 18px; color: #111;">{p3}</div>
        """
    elif template == "always_has_been":
        # Slot 1: astronaut 1, Slot 2: astronaut 2 with gun, Slot 3: optional earth label
        earth_html = f'<div class="box outline" style="left: 2%; top: 38%; width: 26%; max-height: 120px; font-size: 28px;">{t3}</div>' if t3 else ""
        content = f"""
        {earth_html}
        <div class="box outline" style="left: 18%; top: 45px; width: 44%; max-height: 160px; font-size: 32px; padding: 10px;">{t1}</div>
        <div class="box outline" style="right: 4%; top: 60px; width: 36%; max-height: 160px; font-size: 32px; padding: 10px;">{t2}</div>
        """
    elif template == "spiderman_pointing":
        # Slot 1: left Spiderman, Slot 2: right Spiderman, Slot 3: optional bottom caption
        caption_html = f'<div class="box outline" style="bottom: 25px; left: 5%; width: 90%; max-height: 100px; font-size: 28px;">{t3}</div>' if t3 else ""
        content = f"""
        <div class="box outline" style="left: 4%; top: 18%; width: 38%; max-height: 200px; font-size: 32px; padding: 10px;">{t1}</div>
        <div class="box outline" style="right: 4%; top: 13%; width: 38%; max-height: 200px; font-size: 32px; padding: 10px;">{t2}</div>
        {caption_html}
        """
    elif template == "this_is_fine":
        # Slot 1: disaster circumstance, Slot 2: reaction
        sub_text = t2 or "THIS IS FINE"
        content = f"""
        <div class="box outline" style="left: 5%; top: 25px; width: 90%; max-height: 140px; font-size: 32px; padding: 10px;">{t1}</div>
        <div class="box outline" style="left: 5%; bottom: 25px; width: 90%; max-height: 140px; font-size: 34px; padding: 10px;">{sub_text}</div>
        """
    elif template == "disaster_girl":
        # Slot 1: fire / situation, Slot 2: girl / smirk
        content = f"""
        <div class="box outline" style="left: 4%; top: 30px; width: 55%; max-height: 180px; font-size: 32px; padding: 10px;">{t1}</div>
        <div class="box outline" style="right: 4%; bottom: 30px; width: 52%; max-height: 180px; font-size: 32px; padding: 10px;">{t2}</div>
        """
    elif template == "tuxedo_pooh":
        # Slot 1: regular version, Slot 2: fancy version
        content = f"""
        <div class="box" style="top: 0; right: 0; width: 56%; height: 50%; padding: 35px; font-size: 36px; color: #111;">{t1}</div>
        <div class="box" style="top: 50%; right: 0; width: 56%; height: 50%; padding: 35px; font-size: 36px; color: #111;">{t2}</div>
        """
    else:
        content = ""

    return f"""<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8">
<style>
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  body {{
    width: {w}px;
    height: {h}px;
    background-image: url('data:{mime};base64,{b64_img}');
    background-size: cover;
    background-position: center;
    font-family: Impact, "Arial Black", sans-serif;
    position: relative;
    overflow: hidden;
  }}
  .box {{
    position: absolute;
    display: flex;
    align-items: center;
    justify-content: center;
    text-align: center;
    line-height: 1.25;
    word-break: break-word;
  }}
  .outline {{
    color: white;
    -webkit-text-stroke: 2px black;
    text-shadow: 2px 2px 4px rgba(0, 0, 0, 0.85);
  }}
  .button-text {{
    color: #111;
    overflow: hidden;
    padding: 8px;
  }}
</style>
</head>
<body>
  {content}
  <script>
    document.querySelectorAll('.box').forEach(el => {{
      let size = parseInt(window.getComputedStyle(el).fontSize, 10);
      while ((el.scrollHeight > el.clientHeight || el.scrollWidth > el.clientWidth) && size > 14) {{
        size -= 1;
        el.style.fontSize = size + 'px';
      }}
    }});
  </script>
</body>
</html>"""


async def create_meme(
    template: MemeTemplate,
    texts: list[str],
    *more_texts: str,
    **slot_texts: Any,
) -> str:
    # Docstring is generated from MEME_SPECS below the function.
    from playwright.async_api import async_playwright
    from bananabot.browser import launch_browser
    from bananabot.tools.discord_context import current

    tpl_key = str(template).strip().lower().replace(" ", "_").replace("-", "_")
    if tpl_key not in MEME_SPECS:
        options = ", ".join(f"'{k}'" for k in MEME_SPECS)
        return f"Error: Unknown meme template '{template}'. Supported templates: {options}"
    spec = MEME_SPECS[tpl_key]

    # Positional extras and named slots are what models write when they
    # half-remember an older call shape; folded in rather than refused.
    captions = [*_coerce_texts(texts), *(str(t).strip() for t in more_texts)]
    slots = _resolve_meme_slots(template=tpl_key, texts=captions or None, **slot_texts)

    # Every refusal repeats the template's guide: the model is about to
    # retry, and the guide is exactly what it got wrong.
    if not any(slots):
        return (
            "Error: Please provide the captions as texts=[...], one string per slot.\n"
            + template_guide(tpl_key)
        )
    if len(slots) > len(spec.slots):
        return (
            f"Error: '{tpl_key}' has {len(spec.slots)} caption slots but got {len(slots)} captions. "
            "Merge or drop some, or pick a template with more panels.\n" + template_guide(tpl_key)
        )
    missing = [spec.slots[i] for i in range(spec.required) if i >= len(slots) or not slots[i]]
    if missing:
        return (
            f"Error: '{tpl_key}' needs a caption for: {'; '.join(missing)}.\n"
            + template_guide(tpl_key)
        )

    channel = current().channel
    channel_id = getattr(channel, "id", None)

    try:
        html_content = _build_meme_html(tpl_key, slots)
        info = SUPPORTED_TEMPLATES[tpl_key]
        w, h = info["w"], info["h"]

        async with async_playwright() as p:
            browser = await launch_browser(p)
            page = await browser.new_page(
                viewport={"width": w, "height": h},
                device_scale_factor=1,
            )
            await page.set_content(html_content)
            png_bytes = await page.screenshot(type="png")
            await browser.close()

        filename = f"meme_{tpl_key}.png"
        hold_image(filename, png_bytes, f"Custom meme: {tpl_key}")
        log.info(f"Generated custom meme '{tpl_key}' ({len(png_bytes) // 1024}KB)")
        _remember_template(channel_id, tpl_key)
        result = f"[Meme '{tpl_key}' created and attached to reply]"
        recent = recent_templates(channel_id)
        if len(recent) > 1:
            result += f" (Recent templates here: {', '.join(recent)}. Pick a different one next time.)"
        return result
    except Exception as exc:
        log.error(f"Failed to create meme '{template}': {exc}", exc_info=True)
        return f"Error creating meme: {exc}"


def _coerce_texts(texts: Any) -> list[str]:
    """`texts` as a list of strings, whatever shape it actually arrived in.

    The schema says array, but weaker models send one string, or the array
    JSON-encoded as a string. Both are unambiguous enough to accept.
    """
    if texts is None:
        return []
    if isinstance(texts, str):
        stripped = texts.strip()
        if stripped.startswith("["):
            try:
                parsed = json.loads(stripped)
            except ValueError:
                parsed = None
            if isinstance(parsed, list):
                return [str(t).strip() for t in parsed]
        return [stripped] if stripped else []
    if isinstance(texts, (list, tuple)):
        return [str(t).strip() for t in texts]
    return [str(texts).strip()]


create_meme.__doc__ = f"""
Generate an original captioned meme from a classic template and attach it to your reply.

HOW TO CALL: pick ONE template, then pass `texts` as a JSON array of strings,
one caption per slot, in the exact slot order listed for that template.
Optional slots can be left out. Never put two captions in one string, never
describe the image, and never write the tool call or its arguments as text
in your reply: make the actual tool call.

PICKING A TEMPLATE: match the joke's SHAPE, not its topic. Rotate: don't reuse
the template you just used, and avoid 'drake' unless nothing else fits — it
is the most overused one. If the tool result lists recent templates, choose
something else next time.

TEMPLATES:
{chr(10).join(template_guide(k) for k in MEME_SPECS)}

CAPTIONS: 1 to 8 words each, punchy, in the chat's language. Make it about
the real people and moments in the conversation (use their names), not a
generic joke. Each caption must match its character's role in the picture.

Args:
    template: Template id, chosen from the list above for the joke's shape.
    texts: Array of caption strings, one per slot, in the template's slot order.
"""

