"""
tools/meme_tools.py — Reddit memes (Meme-Api) and captioned template memes.

Integrates https://github.com/D3vd/Meme_Api to allow BananaBot and the AI model
to retrieve random or topic-specific memes, download their image/GIF bytes, and
queue them for direct Discord attachment. `create_meme` renders captions onto
the templates in meme_templates.py.
"""
from __future__ import annotations

from collections import deque
import difflib
import functools
import inspect
import json
import os
from pathlib import Path
import random
import re
from typing import Annotated, Any, Awaitable, Callable, TypedDict

import httpx

from bananabot.log import get_logger
from bananabot.tools.image_tools import destination_upload_limit, hold_image
from bananabot.tools.meme_templates import MEME_SPECS, MEME_TEMPLATES_DIR, MemeSpec, Slot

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
        from bananabot.platform.discord.request import current_discord as current_discord_context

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

# Impact isn't installed in the container, and the fallback is a thin regular
# sans that the black outline swallows. Anton (OFL) is shipped and embedded.
MEME_FONT_PATH = Path(__file__).parent.parent / "vendor" / "fonts" / "Anton-Regular.ttf"

# How many templates one request's tool description spells out. The whole
# catalogue would be thousands of tokens on every request, and a model shown
# everything picks the first familiar name anyway; a fresh random handful is
# what actually spreads the picks around.
SHORTLIST_SIZE = 6


class Caption(TypedDict):
    slot: Annotated[str, "Slot name, exactly as listed for the chosen template."]
    text: Annotated[str, "The caption printed in that slot."]


def _slot_note(slot: Slot) -> str:
    if slot.same_as:
        return f" (optional: repeats {slot.same_as} if left out)"
    if slot.default:
        return f" (optional, default: {slot.default})"
    if slot.optional:
        return " (optional)"
    return ""


def template_guide(key: str) -> str:
    """One template, spelled out the way a model needs it to call correctly:
    when it's funny, each slot with what it labels in the picture, and an
    example set of captions.

    The example is captions by slot, not a call written out as source: a
    call shape in prose is what a small model copies into its reply instead
    of making the tool call (see engines.payloads.strip_args_section).
    """
    spec = MEME_SPECS[key]
    lines = [f"- {key}: {spec.use}."]
    lines += [f"    {s.name}: {s.where}{_slot_note(s)}" for s in spec.slots]
    if spec.example:
        lines.append("    e.g. " + " | ".join(f"{k} → {v}" for k, v in spec.example.items()))
    return "\n".join(lines)


def _call_shape(key: str) -> str:
    """The exact `captions` value for this template, for error replies: by
    then the model has already tried once, and showing it the shape beats
    describing it again."""
    spec = MEME_SPECS[key]
    items = ", ".join(
        f'{{"slot": "{s.name}", "text": "..."}}' for s in spec.slots if s.required
    )
    return f"captions=[{items}]"


# Recently generated templates per channel, newest last. In memory only: it
# exists to stop the same template three times in a row, which is a
# conversation-scale problem, not one worth persisting.
RECENT_TEMPLATE_MEMORY = 8
_recent_templates: dict[int, deque[str]] = {}


def recent_templates(channel_id: int | None) -> list[str]:
    if channel_id is None:
        return []
    return list(_recent_templates.get(channel_id, ()))


def _remember_template(channel_id: int | None, key: str) -> None:
    if channel_id is None:
        return
    _recent_templates.setdefault(channel_id, deque(maxlen=RECENT_TEMPLATE_MEMORY)).append(key)


def suggest_templates(channel_id: int | None, count: int = SHORTLIST_SIZE) -> list[str]:
    """A random shortlist that skips what this channel just saw."""
    recent = set(recent_templates(channel_id))
    fresh = [k for k in MEME_SPECS if k not in recent]
    return random.sample(fresh, min(count, len(fresh)))


def _slot_key(raw: str) -> str:
    return re.sub(r"[\s\-]+", "_", raw.strip().lower())


def _resolve_slot(spec: MemeSpec, raw: str) -> str | None:
    names = [s.name for s in spec.slots]
    key = _slot_key(raw)
    if key in names:
        return key
    close = difflib.get_close_matches(key, names, n=1, cutoff=0.8)
    return close[0] if close else None


# "rejected: READING THE DOCS" — a label the model wrote into the string
# instead of the slot field. Only taken as a label when it names a real slot,
# so "MOM: WE HAVE FOOD AT HOME" stays one caption.
_INLINE_LABEL = re.compile(r"^\s*([A-Za-z][\w \-]{0,30}?)\s*[:=]\s*(.+)$", re.S)


def _caption_items(raw: Any) -> list[tuple[str | None, str]]:
    """`captions` as (slot or None, text) pairs, whatever shape it arrived in.

    The schema asks for [{"slot", "text"}], but models also send a
    {slot: text} mapping, the array JSON-encoded as a string, or bare
    strings. All of those are accepted; only bare strings lose the slot.
    """
    if raw is None:
        return []
    if isinstance(raw, str):
        stripped = raw.strip()
        if stripped[:1] in ("[", "{"):
            try:
                return _caption_items(json.loads(stripped))
            except ValueError:
                pass
        return [(None, stripped)] if stripped else []
    if isinstance(raw, dict):
        if any(k in raw for k in ("slot", "text", "caption")):
            return [_caption_item(raw)]
        return [(str(k), str(v).strip()) for k, v in raw.items()]
    if isinstance(raw, (list, tuple)):
        return [
            _caption_item(item) if isinstance(item, dict) else (None, str(item).strip())
            for item in raw
        ]
    return [(None, str(raw).strip())]


def _caption_item(item: dict) -> tuple[str | None, str]:
    slot = item.get("slot") or item.get("name") or item.get("position")
    text = item.get("text") or item.get("caption") or ""
    return (str(slot) if slot else None, str(text).strip())


def _parse_captions(key: str, raw: Any) -> dict[str, str] | str:
    """Captions by slot name, or an error message for the model.

    A caption without a slot is only placed when there's exactly one place it
    can go. Guessing from list order is how the wrong caption ends up on the
    wrong character, so that's refused and the model is told the slots.
    """
    spec = MEME_SPECS[key]
    guide = template_guide(key)
    labelled: list[tuple[str, str]] = []
    unlabelled: list[str] = []
    for slot, text in _caption_items(raw):
        if slot is None and (match := _INLINE_LABEL.match(text)) and _resolve_slot(spec, match[1]):
            slot, text = match[1], match[2].strip()
        if not text:
            continue
        if slot is None:
            unlabelled.append(text)
        else:
            labelled.append((slot, text))

    if unlabelled:
        required = [s.name for s in spec.slots if s.required]
        sole = [s.name for s in spec.slots] if len(spec.slots) == 1 else required
        if labelled or len(unlabelled) > 1 or len(sole) != 1:
            return (
                f"Error: Every caption needs its slot name, so it lands on the right part of the picture. "
                f"Use {_call_shape(key)}.\n{guide}"
            )
        labelled.append((sole[0], unlabelled[0]))

    filled: dict[str, str] = {}
    for raw_slot, text in labelled:
        slot = _resolve_slot(spec, raw_slot)
        if slot is None:
            names = ", ".join(s.name for s in spec.slots)
            return f"Error: '{key}' has no slot '{raw_slot}'. Its slots are: {names}.\n{guide}"
        if slot in filled:
            return f"Error: Two captions for slot '{slot}'. Give each slot one caption.\n{guide}"
        filled[slot] = text

    if not filled:
        return f"Error: No captions given. Use {_call_shape(key)}.\n{guide}"
    missing = [s.name for s in spec.slots if s.required and s.name not in filled]
    if missing:
        return (
            f"Error: '{key}' needs a caption for: {', '.join(missing)}. "
            f"Use {_call_shape(key)}.\n{guide}"
        )
    return filled


def _complete(key: str, filled: dict[str, str]) -> dict[str, str]:
    """Every slot that will be printed: the model's captions, then the
    template's defaults and repeated panels."""
    out: dict[str, str] = {}
    for slot in MEME_SPECS[key].slots:
        text = filled.get(slot.name) or (filled.get(slot.same_as, "") if slot.same_as else "") or slot.default
        if text:
            out[slot.name] = text
    return out


def _mock_case(text: str) -> str:
    out, upper = [], False
    for ch in text:
        if ch.isalpha():
            out.append(ch.upper() if upper else ch.lower())
            upper = not upper
        else:
            out.append(ch)
    return "".join(out)


@functools.lru_cache(maxsize=None)
def _image_size(file: str) -> tuple[int, int]:
    from PIL import Image

    with Image.open(MEME_TEMPLATES_DIR / file) as img:
        return img.size


_MIME = {".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".png": "image/png"}


def _build_meme_html(key: str, captions: dict[str, str]) -> str:
    import base64
    import html

    spec = MEME_SPECS[key]
    tpl_path = MEME_TEMPLATES_DIR / spec.file
    b64_img = base64.b64encode(tpl_path.read_bytes()).decode("ascii")
    b64_font = base64.b64encode(MEME_FONT_PATH.read_bytes()).decode("ascii")
    mime = _MIME.get(tpl_path.suffix.lower(), "image/jpeg")
    w, h = _image_size(spec.file)
    pad = max(4, round(min(w, h) * 0.012))
    # Short captions in a big panel would otherwise grow to fill it.
    cap = round(h * 0.085)

    boxes = []
    for slot in spec.slots:
        text = captions.get(slot.name)
        if not text:
            continue
        b = slot.box
        shown = _mock_case(text) if slot.mock else text.upper()
        max_size = max(10, min(cap, round(b.h * h) - 2 * pad))
        style = (
            f"left:{b.x * 100:.2f}%;top:{b.y * 100:.2f}%;"
            f"width:{b.w * 100:.2f}%;height:{b.h * 100:.2f}%;padding:{pad}px;"
        )
        # memegen's angles are counter-clockwise; CSS rotates clockwise.
        if b.angle:
            style += f"transform:rotate({-b.angle}deg);"
        boxes.append(
            f'<div class="box {b.style} v-{b.valign} a-{b.align}" '
            f'data-max="{max_size}" style="{style}">{html.escape(shown)}</div>'
        )
    content = "\n  ".join(boxes)

    return f"""<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8">
<style>
  @font-face {{
    font-family: "MemeFont";
    src: url('data:font/ttf;base64,{b64_font}') format('truetype');
    /* Anton's own ascent/descent overflow a 1.2 line box by a couple of
       pixels at every size, which the shrink-to-fit search reads as "never
       fits" and drives every caption down to the floor. */
    ascent-override: 95%;
    descent-override: 25%;
    line-gap-override: 0%;
  }}
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  body {{
    width: {w}px;
    height: {h}px;
    background-image: url('data:{mime};base64,{b64_img}');
    background-size: 100% 100%;
    font-family: "MemeFont", Impact, "Arial Black", sans-serif;
    position: relative;
    overflow: hidden;
  }}
  .box {{
    position: absolute;
    display: flex;
    justify-content: center;
    text-align: center;
    line-height: 1.2;
  }}
  /* Only once even the smallest size can't fit a word: until then a word
     that's too wide has to shrink the text, not be split in two. */
  .box.split {{ overflow-wrap: anywhere; }}
  .v-top {{ align-items: flex-start; }}
  .v-center {{ align-items: center; }}
  .v-bottom {{ align-items: flex-end; }}
  .a-left {{ justify-content: flex-start; text-align: left; }}
  .outline, .khaki {{
    color: white;
    /* Stroke scales with the fitted font and is painted under the fill, so
       only the outer half shows instead of eating into the letters. */
    -webkit-text-stroke: 0.12em black;
    paint-order: stroke fill;
    text-shadow: 0 0 3px rgba(0, 0, 0, 0.6);
  }}
  .khaki {{ color: #f0e68c; }}
  .dark {{ color: #111; }}
  .sign {{ color: #f5f5f5; }}
</style>
</head>
<body>
  {content}
  <script>
    // Measure with the embedded font, not the fallback it replaces; the
    // renderer waits for memeReady before taking the screenshot.
    const fits = el => el.scrollHeight <= el.clientHeight + 1 && el.scrollWidth <= el.clientWidth + 1;
    document.fonts.load('32px "MemeFont"').finally(() => {{
      document.querySelectorAll('.box').forEach(el => {{
        let lo = 10, hi = parseInt(el.dataset.max, 10);
        el.style.fontSize = hi + 'px';
        if (fits(el)) return;
        while (hi - lo > 1) {{
          const mid = (lo + hi) >> 1;
          el.style.fontSize = mid + 'px';
          if (fits(el)) lo = mid; else hi = mid;
        }}
        el.style.fontSize = lo + 'px';
        if (!fits(el)) el.classList.add('split');
      }});
      window.memeReady = true;
    }});
  </script>
</body>
</html>"""


async def render_meme(key: str, captions: dict[str, str]) -> bytes:
    """The meme as PNG bytes, every slot already resolved (see `_complete`)."""
    from playwright.async_api import async_playwright
    from bananabot.browser import launch_browser

    w, h = _image_size(MEME_SPECS[key].file)
    async with async_playwright() as p:
        browser = await launch_browser(p)
        try:
            page = await browser.new_page(viewport={"width": w, "height": h}, device_scale_factor=1)
            await page.set_content(_build_meme_html(key, captions))
            await page.wait_for_function("window.memeReady === true")
            return await page.screenshot(type="png")
        finally:
            await browser.close()


def _template_key(template: Any) -> str:
    return str(template).strip().lower().replace(" ", "_").replace("-", "_")


async def _create_meme(template: Any, captions: Any) -> str:
    from bananabot.platform.discord.request import current_discord as current

    key = _template_key(template)
    if key not in MEME_SPECS:
        close = difflib.get_close_matches(key, list(MEME_SPECS), n=3, cutoff=0.6)
        hint = f" Did you mean: {', '.join(close)}?" if close else ""
        return f"Error: Unknown meme template '{template}'.{hint} Pick one of the templates in the tool description."

    filled = _parse_captions(key, captions)
    if isinstance(filled, str):
        return filled

    channel_id = getattr(current().channel, "id", None)
    try:
        png_bytes = await render_meme(key, _complete(key, filled))
    except Exception as exc:
        log.error(f"Failed to create meme '{key}': {exc}", exc_info=True)
        return f"Error creating meme: {exc}"

    filename = f"meme_{key}.png"
    hold_image(filename, png_bytes, f"Custom meme: {key}")
    log.info(f"Generated custom meme '{key}' ({len(png_bytes) // 1024}KB)")
    _remember_template(channel_id, key)

    spec = MEME_SPECS[key]
    placed = "; ".join(
        f"{s.name} ({s.where}): {filled[s.name]}" for s in spec.slots if s.name in filled
    )
    return f"[Meme '{key}' created and attached to reply] Placed: {placed}"


def _tool_description(shortlist: list[str], offer_others: bool) -> str:
    picks = "\n".join(template_guide(k) for k in shortlist)
    others = ""
    if offer_others:
        rest = ", ".join(k for k in MEME_SPECS if k not in shortlist)
        others = (
            "\n\nOther template ids, only if the user asks for one by name: "
            f"{rest}. Call it with your best guess at the slots; if they're "
            "wrong, the tool replies with the right ones."
        )
    return f"""
Generate an original captioned meme from a template and attach it to your reply.

HOW TO CALL: pick ONE template, then pass `captions` as an array with one
{{"slot", "text"}} object per caption. Each slot name says which character,
panel or label the caption goes on: read where every slot sits in the picture
and give it the caption that belongs THERE. Slots marked optional can be left
out. Make the actual tool call; never write the call or its arguments in your
reply.

PICK BY THE JOKE'S SHAPE, not its topic. Today's templates:
{picks}{others}

CAPTIONS: 1 to 10 words each, punchy, in the chat's language. Make it about
the real people and moments in the conversation (use their names), not a
generic joke.

Args:
    template: Template id, one of the templates listed above.
    captions: One {{"slot", "text"}} object per caption, slot named exactly as listed for the template.
"""


def meme_tool_for(
    channel_id: int | None = None, templates: list[str] | None = None
) -> Callable[..., Awaitable[str]]:
    """`create_meme` for one request: its description shows a random
    shortlist (minus what this channel saw recently) or exactly `templates`.

    A new function object each time, because tool schemas are memoised on
    the callable (engines.payloads.describe_tool) and the description is the
    one thing that changes.
    """
    shortlist = [k for k in (templates or []) if k in MEME_SPECS] or suggest_templates(channel_id)

    async def create_meme(template: str, captions: list[Caption] | None = None, **extra: Any) -> str:
        # `extra` and the default swallow an older call shape (texts=,
        # top_text=...) so the model gets the template's slots back instead
        # of a TypeError.
        return await _create_meme(template, captions if captions else extra.get("texts"))

    create_meme.__doc__ = _tool_description(shortlist, offer_others=not templates)
    create_meme.__signature__ = inspect.signature(_advertised)
    create_meme.__annotations__ = dict(_advertised.__annotations__)
    return create_meme


# What the schema shows, to every engine (payloads reads the signature, the
# LM Studio SDK the annotations): just `template` and a required `captions`,
# so constrained-decoding backends always produce it, while the function
# itself still tolerates a call without it.
async def _advertised(template: str, captions: list[Caption]) -> str: ...


# The registered tool (TOOL_FAMILIES). Each request swaps in its own copy via
# __per_request__ (tools.for_request), so the shortlist changes per request
# and per channel; this one only serves callers that skip that.
create_meme = meme_tool_for()
create_meme.__per_request__ = meme_tool_for
