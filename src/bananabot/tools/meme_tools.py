"""
tools/meme_tools.py — Fetch and attach Reddit memes using Meme-Api (meme-api.com).

Integrates https://github.com/D3vd/Meme_Api to allow BananaBot and the AI model
to retrieve random or topic-specific memes, download their image/GIF bytes, and
queue them for direct Discord attachment.
"""
from __future__ import annotations

import os
from pathlib import Path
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

SUPPORTED_TEMPLATES: dict[str, dict[str, Any]] = {
    "drake": {"file": "drake.jpg", "w": 1200, "h": 1200, "mime": "image/jpeg"},
    "distracted_boyfriend": {"file": "distracted_boyfriend.jpg", "w": 1200, "h": 800, "mime": "image/jpeg"},
    "two_buttons": {"file": "two_buttons.jpg", "w": 600, "h": 908, "mime": "image/jpeg"},
    "buff_doge": {"file": "buff_doge.png", "w": 937, "h": 720, "mime": "image/png"},
    "expanding_brain": {"file": "expanding_brain.jpg", "w": 857, "h": 1202, "mime": "image/jpeg"},
    "clown_makeup": {"file": "clown_makeup.jpg", "w": 750, "h": 798, "mime": "image/jpeg"},
    "woman_yelling_at_cat": {"file": "woman_yelling_at_cat.jpg", "w": 931, "h": 600, "mime": "image/jpeg"},
    "change_my_mind": {"file": "change_my_mind.jpg", "w": 754, "h": 600, "mime": "image/jpeg"},
    "panik_kalm_panik": {"file": "panik_kalm_panik.jpg", "w": 600, "h": 839, "mime": "image/jpeg"},
    "always_has_been": {"file": "always_has_been.jpg", "w": 1066, "h": 600, "mime": "image/jpeg"},
    "spiderman_pointing": {"file": "spiderman_pointing.jpg", "w": 838, "h": 600, "mime": "image/jpeg"},
    "this_is_fine": {"file": "this_is_fine.jpg", "w": 617, "h": 600, "mime": "image/jpeg"},
    "disaster_girl": {"file": "disaster_girl.jpg", "w": 800, "h": 600, "mime": "image/jpeg"},
    "tuxedo_pooh": {"file": "tuxedo_pooh.jpg", "w": 1000, "h": 600, "mime": "image/jpeg"},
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
        # Slot 1 on desk sign; if Slot 2 provided, Slot 1 is header and Slot 2 is sign text
        if t2:
            sign_text = t2
            header_html = f'<div class="box outline" style="left: 5%; top: 25px; width: 90%; max-height: 120px; font-size: 32px;">{t1}</div>'
        else:
            sign_text = t1
            header_html = ""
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
    template: Annotated[
        MemeTemplate,
        "The meme template identifier. Choose the template whose comedic tone uniquely matches the situation.",
    ],
    texts: Annotated[
        list[str] | None,
        "Ordered list of concise caption strings (UPPERCASE recommended) matching the template's visual panels. "
        "Keep captions punchy (1 to 6 words per slot).",
    ] = None,
    top_text: Annotated[str, "Optional legacy fallback: text for top panel or first slot."] = "",
    bottom_text: Annotated[str, "Optional legacy fallback: text for bottom panel or second slot."] = "",
    extra_text: Annotated[str, "Optional legacy fallback: extra caption."] = "",
    fourth_text: Annotated[str, "Optional legacy fallback: fourth caption."] = "",
    middle_text: Annotated[str, "Optional legacy fallback: middle caption."] = "",
    **kwargs: Any,
) -> str:
    """
    Generate an original captioned meme from a classic meme template.

    COMEDIC SITUATION & TEMPLATE SELECTION:
    Select the template that best fits the comedic premise — do NOT default to 'drake':
    - 'distracted_boyfriend': Tempted by a shiny distraction while neglecting duty.
      texts=['Shiny new thing (red dress)', 'Person making bad choice (center)', 'Duty/commitment ignored (blue dress)']
    - 'two_buttons': Sweating in agony over a difficult or contradictory choice.
      texts=['Option A (left button)', 'Option B (right button)', 'Optional sweating character label']
    - 'buff_doge': Comparing legendary/competent past vs weak/crying present.
      texts=['Buff Doge (hardcore past/old tech)', 'Cheems (fragile modern counterpart)']
    - 'woman_yelling_at_cat': Screaming emotional accusation vs deadpan, unbothered reaction.
      texts=['Woman (shrieking emotional outrage)', 'Smug Cat (calm literal or sassy fact)']
    - 'change_my_mind': Unapologetic controversial hot-take on a desk banner.
      texts=['Hot-take statement', 'Optional top header']
    - 'panik_kalm_panik': Crisis, followed by false sense of relief, followed by worse reality.
      texts=['Initial Panik (crisis)', 'Kalm (false workaround)', 'Realization Panik (worse catastrophe)']
    - 'always_has_been': Shocking conspiracy or hidden truth revealed at gunpoint.
      texts=['Astronaut 1: "Wait, it\'s all X?"', 'Astronaut 2: "Always has been."', 'Optional Earth label']
    - 'spiderman_pointing': Two members/things doing the exact same thing or hypocritically accusing each other.
      texts=['Left Spider-Man', 'Right Spider-Man', 'Optional bottom caption']
    - 'this_is_fine': Everything on fire and falling apart while pretending everything is completely fine.
      texts=['Unmitigated disaster circumstance', 'Nonchalant reaction ("THIS IS FINE")']
    - 'disaster_girl': Chaos or catastrophe unfolding while someone smiles with mischievous satisfaction.
      texts=['Burning disaster', 'Girl smirk / culprit thought']
    - 'tuxedo_pooh': Comparing ordinary/crude phrasing with overly fancy/pretentious phrasing.
      texts=['Casual / Slang version', 'Fancy / Aristocratic version']
    - 'expanding_brain': Escalating galaxy-brain logic from basic to transcendently absurd.
      texts=['Small brain (normal)', 'Glowing brain (clever)', 'Cosmic brain (galaxy)', 'Omniverse (chaotic genius)']
    - 'clown_makeup': Step-by-step descent into self-delusion and clown behavior.
      texts=['Stage 1 (innocent assumption)', 'Stage 2 (questionable concession)', 'Stage 3 (red flag ignored)', 'Stage 4 (full clown delusion)']
    - 'drake': Disapproval of one approach vs enthusiastic approval of another.
      texts=['Disapproved option (top)', 'Approved option (bottom)']

    MEME HUMOR GUIDELINES:
    1. Brevity is king: 1 to 6 words per slot. Avoid long paragraphs that ruin comedic timing.
    2. Respect the trope: Make sure labels correspond to the visual characters (do not invert roles).
    3. Ground in context: Satirize real chat moments, code ironies, or server quirks rather than generic jokes.

    The generated meme attaches directly to your Discord reply as a high-DPI image.

    Args:
        template: Meme template identifier (e.g. 'distracted_boyfriend', 'two_buttons', 'buff_doge').
        texts: Ordered list of captions matching template reading order.
        top_text: Optional legacy fallback for top panel or first slot.
        bottom_text: Optional legacy fallback for bottom panel or second slot.
        extra_text: Optional legacy fallback for third slot.
        fourth_text: Optional legacy fallback for fourth slot.
        middle_text: Optional legacy fallback for middle slot.
    """
    from playwright.async_api import async_playwright
    from bananabot.browser import launch_browser

    tpl_key = template.strip().lower().replace(" ", "_").replace("-", "_")
    if tpl_key not in SUPPORTED_TEMPLATES:
        options = ", ".join(f"'{k}'" for k in SUPPORTED_TEMPLATES)
        return f"Error: Unknown meme template '{template}'. Supported templates: {options}"

    slots = _resolve_meme_slots(
        template=tpl_key,
        top_text=top_text,
        bottom_text=bottom_text,
        extra_text=extra_text,
        fourth_text=fourth_text,
        middle_text=middle_text,
        texts=texts,
        **kwargs,
    )

    if not any(slots):
        return "Error: Please provide at least top_text or bottom_text (or texts) for the meme."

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
        return f"[Meme '{tpl_key}' created and attached to reply]"
    except Exception as exc:
        log.error(f"Failed to create meme '{template}': {exc}", exc_info=True)
        return f"Error creating meme: {exc}"

