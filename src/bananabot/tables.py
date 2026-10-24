"""
tables.py — a table block or markdown table, rendered to a picture.

Renders Markdown and LaTeX tables into PNG images matching the Discord dark theme palette:
#313338 background, #2b2d31 header, #dbdee1 text, #4e5058 borders.

Nothing in here raises. A table that won't render costs the reply its picture and
nothing else: the source is attached as `table-N.md` either way, so what the model
wrote always reaches the channel.
"""
from __future__ import annotations

import io
import re
from typing import NamedTuple

import httpx
from PIL import Image, ImageDraw, ImageFont
import regex

from bananabot.log import get_logger

log = get_logger(__name__)

# Discord dark mode styling palette
DISCORD_BG = "#313338"
DISCORD_HEADER_BG = "#2b2d31"
DISCORD_ALT_ROW = "#2e3035"
DISCORD_TEXT = "#dbdee1"
DISCORD_HEADER_TEXT = "#f2f3f5"
DISCORD_BORDER = "#4e5058"


class TableData(NamedTuple):
    headers: list[str]
    rows: list[list[str]]
    alignments: list[str]  # "left", "center", "right"


class Segment(NamedTuple):
    text: str | None = None
    is_bold: bool = False
    is_italic: bool = False
    is_code: bool = False
    is_strikethrough: bool = False
    is_underline: bool = False
    emoji_img: Image.Image | None = None
    width: int = 0


class StyleState(NamedTuple):
    bold: bool = False
    italic: bool = False
    code: bool = False
    strikethrough: bool = False
    underline: bool = False


class FormattedLine(NamedTuple):
    segments: list[Segment]
    width: int


# Unicode Emoji pattern matching all emoji sequences, modifiers, flags, keycaps, and Discord custom emojis
EMOJI_PATTERN = regex.compile(
    r"(?:<a?:(?P<custom_name>[a-zA-Z0-9_]+):(?P<custom_id>[0-9]+)>)|"
    r"(?:[\U0001F1E6-\U0001F1FF]{2})|"
    r"(?:[0-9#*]\uFE0F?\u20E3)|"
    r"(?:\p{Extended_Pictographic}(?:\uFE0F|\uFE0E)?(?:[\U0001F3FB-\U0001F3FF])?(?:\u200D\p{Extended_Pictographic}(?:\uFE0F|\uFE0E)?(?:[\U0001F3FB-\U0001F3FF])?)*)"
)

# Markdown and HTML rich formatting patterns (inline code, bold, italic, underline, strikethrough, LaTeX)
RICH_SPAN_PATTERN = re.compile(
    r"(?P<code>`[^`]+`|<code>[\s\S]*?</code>|\\texttt\{[^}]*\})|"
    r"(?P<bi>\*\*\*[^*]+?\*\*\*)|"
    r"(?P<b>\*\*.*?\*\*|<b>[\s\S]*?</b>|<strong>[\s\S]*?</strong>|\\textbf\{[^}]*\})|"
    r"(?P<u>__.*?__|<u>[\s\S]*?</u>|<ins>[\s\S]*?</ins>)|"
    r"(?P<s>~~.*?~~|<s>[\s\S]*?</s>|<del>[\s\S]*?</del>|<strike>[\s\S]*?</strike>)|"
    r"(?P<i>\*[^*]+?\*|(?<!\w)_[^_]+?_(?!\w)|<i>[\s\S]*?</i>|<em>[\s\S]*?</em>|\\textit\{[^}]*\})",
    flags=re.IGNORECASE,
)


def _parse_formatting_spans(text: str, current_style: StyleState) -> list[tuple[str, StyleState]]:
    """Recursively parse rich formatting spans (inline code, bold, italic, underline, strike)."""
    if not text:
        return []
    match = RICH_SPAN_PATTERN.search(text)
    if not match:
        return [(text, current_style)]

    res: list[tuple[str, StyleState]] = []
    start, end = match.span()
    if start > 0:
        res.append((text[:start], current_style))

    matched_str = match.group(0)
    groups = match.groupdict()

    if groups.get("code"):
        if matched_str.startswith("`"):
            inner = matched_str[1:-1]
        elif matched_str.lower().startswith("<code>"):
            inner = matched_str[6:-7]
        else:
            inner = matched_str[8:-1]
        new_style = current_style._replace(code=True)
        if inner:
            res.append((inner, new_style))
    elif groups.get("bi"):
        inner = matched_str[3:-3]
        new_style = current_style._replace(bold=True, italic=True)
        res.extend(_parse_formatting_spans(inner, new_style))
    elif groups.get("b"):
        if matched_str.startswith("**"):
            inner = matched_str[2:-2]
        elif matched_str.lower().startswith("<b>"):
            inner = matched_str[3:-4]
        elif matched_str.lower().startswith("<strong>"):
            inner = matched_str[8:-9]
        else:
            inner = matched_str[8:-1]
        new_style = current_style._replace(bold=True)
        res.extend(_parse_formatting_spans(inner, new_style))
    elif groups.get("u"):
        if matched_str.startswith("__"):
            inner = matched_str[2:-2]
        elif matched_str.lower().startswith("<u>"):
            inner = matched_str[3:-4]
        else:
            inner = matched_str[5:-6]
        new_style = current_style._replace(underline=True)
        res.extend(_parse_formatting_spans(inner, new_style))
    elif groups.get("s"):
        if matched_str.startswith("~~"):
            inner = matched_str[2:-2]
        elif matched_str.lower().startswith("<s>"):
            inner = matched_str[3:-4]
        elif matched_str.lower().startswith("<del>"):
            inner = matched_str[5:-6]
        else:
            inner = matched_str[8:-9]
        new_style = current_style._replace(strikethrough=True)
        res.extend(_parse_formatting_spans(inner, new_style))
    elif groups.get("i"):
        if matched_str.startswith("*") or matched_str.startswith("_"):
            inner = matched_str[1:-1]
        elif matched_str.lower().startswith("<i>"):
            inner = matched_str[3:-4]
        elif matched_str.lower().startswith("<em>"):
            inner = matched_str[4:-5]
        else:
            inner = matched_str[8:-1]
        new_style = current_style._replace(italic=True)
        res.extend(_parse_formatting_spans(inner, new_style))

    if end < len(text):
        res.extend(_parse_formatting_spans(text[end:], current_style))

    return res

# Common shortcodes to unicode emoji
SHORTCODE_TO_EMOJI: dict[str, str] = {
    ":check:": "✅",
    ":white_check_mark:": "✅",
    ":heavy_check_mark:": "✔️",
    ":x:": "❌",
    ":cross_mark:": "❌",
    ":warning:": "⚠️",
    ":rocket:": "🚀",
    ":banana:": "🍌",
    ":star:": "⭐",
    ":sparkles:": "✨",
    ":fire:": "🔥",
    ":bulb:": "💡",
    ":tada:": "🎉",
    ":100:": "💯",
    ":thumbsup:": "👍",
    ":+1:": "👍",
    ":thumbsdown:": "👎",
    ":-1:": "👎",
    ":heart:": "❤️",
    ":smile:": "😄",
    ":grin:": "😁",
    ":gear:": "⚙️",
    ":wrench:": "🔧",
    ":chart_with_upwards_trend:": "📈",
    ":chart_with_downwards_trend:": "📉",
    ":bar_chart:": "📊",
    ":lock:": "🔒",
    ":unlock:": "🔓",
    ":key:": "🔑",
    ":memo:": "📝",
    ":hourglass:": "⌛",
    ":clock:": "🕒",
    ":bell:": "🔔",
    ":zap:": "⚡",
    ":information_source:": "ℹ️",
    ":question:": "❓",
    ":exclamation:": "❗",
    ":package:": "📦",
    ":link:": "🔗",
    ":green_circle:": "🟢",
    ":red_circle:": "🔴",
    ":yellow_circle:": "🟡",
    ":white_circle:": "⚪",
    ":black_circle:": "⚫",
    ":blue_circle:": "🔵",
    ":purple_circle:": "🟣",
}


def _parse_alignments(sep_line: str) -> list[str]:
    parts = [p.strip() for p in sep_line.strip().strip("|").split("|")]
    alignments = []
    for part in parts:
        left = part.startswith(":")
        right = part.endswith(":")
        if left and right:
            alignments.append("center")
        elif right:
            alignments.append("right")
        else:
            alignments.append("left")
    return alignments


def parse_markdown_table(text: str) -> TableData | None:
    """Parse a Markdown table into headers, rows, and column alignments."""
    lines = [line.strip() for line in text.strip().splitlines() if line.strip()]
    if len(lines) < 2:
        return None

    # Check for separator row (e.g. |---|---| or :---:|---:)
    sep_idx = -1
    sep_pattern = re.compile(r"^\|?(\s*:?-+:?\s*\|)+\s*:?-+:?\s*\|?$")
    for i, line in enumerate(lines[:3]):
        if sep_pattern.match(line):
            sep_idx = i
            break

    if sep_idx == -1 or sep_idx == 0:
        return None

    header_line = lines[sep_idx - 1]
    sep_line = lines[sep_idx]
    alignments = _parse_alignments(sep_line)

    def split_row(line: str) -> list[str]:
        raw = line.strip()
        if raw.startswith("|"):
            raw = raw[1:]
        if raw.endswith("|"):
            raw = raw[:-1]
        return [c.strip() for c in raw.split("|")]

    headers = split_row(header_line)
    num_cols = max(len(headers), len(alignments))
    while len(headers) < num_cols:
        headers.append("")
    while len(alignments) < num_cols:
        alignments.append("left")

    rows = []
    for line in lines[sep_idx + 1:]:
        if sep_pattern.match(line):
            continue
        cells = split_row(line)
        while len(cells) < num_cols:
            cells.append("")
        rows.append(cells[:num_cols])

    return TableData(headers=headers[:num_cols], rows=rows, alignments=alignments[:num_cols])


def parse_latex_tabular(text: str) -> TableData | None:
    """Parse basic LaTeX tabular format into headers and rows."""
    if r"\begin{tabular}" not in text:
        return None

    match = re.search(r"\\begin\{tabular\}\s*\{([^}]+)\}([\s\S]*?)\\end\{tabular\}", text)
    if not match:
        return None

    col_spec, body = match.groups()
    alignments = []
    for char in col_spec:
        if char == "l":
            alignments.append("left")
        elif char == "c":
            alignments.append("center")
        elif char == "r":
            alignments.append("right")

    raw_lines = [ln.strip() for ln in body.split(r"\\") if ln.strip()]
    cleaned_rows = []
    for raw in raw_lines:
        cleaned = re.sub(r"\\hline|\\toprule|\\midrule|\\bottomrule", "", raw).strip()
        if not cleaned:
            continue
        cells = [c.strip() for c in cleaned.split("&")]
        cleaned_rows.append(cells)

    if not cleaned_rows:
        return None

    headers = cleaned_rows[0]
    num_cols = max(len(headers), len(alignments))
    while len(headers) < num_cols:
        headers.append("")
    while len(alignments) < num_cols:
        alignments.append("left")

    rows = []
    for r in cleaned_rows[1:]:
        cells = list(r)
        while len(cells) < num_cols:
            cells.append("")
        rows.append(cells[:num_cols])

    return TableData(headers=headers[:num_cols], rows=rows, alignments=alignments[:num_cols])


_font_cache: dict[tuple[int, bool, bool, bool], ImageFont.FreeTypeFont | ImageFont.ImageFont] = {}


def _load_font(
    size: int = 14,
    bold: bool = False,
    italic: bool = False,
    mono: bool = False,
) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    """Load a clean system TrueType font if available, falling back to default."""
    cache_key = (size, bold, italic, mono)
    if cache_key in _font_cache:
        return _font_cache[cache_key]

    if mono:
        if bold and italic:
            candidates = [
                "DejaVuSansMono-BoldOblique.ttf",
                "/usr/share/fonts/TTF/DejaVuSansMono-BoldOblique.ttf",
                "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-BoldOblique.ttf",
                "DejaVuSansMono-Bold.ttf",
                "/usr/share/fonts/TTF/DejaVuSansMono-Bold.ttf",
            ]
        elif bold:
            candidates = [
                "DejaVuSansMono-Bold.ttf",
                "/usr/share/fonts/TTF/DejaVuSansMono-Bold.ttf",
                "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf",
                "/usr/share/fonts/noto/NotoSansMono-Bold.ttf",
                "/usr/share/fonts/liberation/LiberationMono-Bold.ttf",
            ]
        elif italic:
            candidates = [
                "DejaVuSansMono-Oblique.ttf",
                "/usr/share/fonts/TTF/DejaVuSansMono-Oblique.ttf",
                "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Oblique.ttf",
                "DejaVuSansMono.ttf",
                "/usr/share/fonts/TTF/DejaVuSansMono.ttf",
            ]
        else:
            candidates = [
                "DejaVuSansMono.ttf",
                "/usr/share/fonts/TTF/DejaVuSansMono.ttf",
                "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
                "/usr/share/fonts/noto/NotoSansMono-Regular.ttf",
                "/usr/share/fonts/liberation/LiberationMono-Regular.ttf",
            ]
    else:
        if bold and italic:
            candidates = [
                "DejaVuSans-BoldOblique.ttf",
                "/usr/share/fonts/TTF/DejaVuSans-BoldOblique.ttf",
                "/usr/share/fonts/truetype/dejavu/DejaVuSans-BoldOblique.ttf",
                "/usr/share/fonts/noto/NotoSans-BoldItalic.ttf",
                "/usr/share/fonts/liberation/LiberationSans-BoldItalic.ttf",
                "DejaVuSans-Bold.ttf",
                "/usr/share/fonts/TTF/DejaVuSans-Bold.ttf",
            ]
        elif bold:
            candidates = [
                "DejaVuSans-Bold.ttf",
                "/usr/share/fonts/TTF/DejaVuSans-Bold.ttf",
                "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
                "/usr/share/fonts/noto/NotoSans-Bold.ttf",
                "/usr/share/fonts/truetype/noto/NotoSans-Bold.ttf",
                "/usr/share/fonts/liberation/LiberationSans-Bold.ttf",
                "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
                "/usr/share/fonts/gnu-free/FreeSansBold.otf",
                "/usr/share/fonts/truetype/freefont/FreeSansBold.ttf",
            ]
        elif italic:
            candidates = [
                "DejaVuSans-Oblique.ttf",
                "/usr/share/fonts/TTF/DejaVuSans-Oblique.ttf",
                "/usr/share/fonts/truetype/dejavu/DejaVuSans-Oblique.ttf",
                "/usr/share/fonts/noto/NotoSans-Italic.ttf",
                "/usr/share/fonts/liberation/LiberationSans-Italic.ttf",
            ]
        else:
            candidates = [
                "DejaVuSans.ttf",
                "/usr/share/fonts/TTF/DejaVuSans.ttf",
                "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
                "/usr/share/fonts/noto/NotoSans-Regular.ttf",
                "/usr/share/fonts/truetype/noto/NotoSans-Regular.ttf",
                "/usr/share/fonts/liberation/LiberationSans-Regular.ttf",
                "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
                "/usr/share/fonts/gnu-free/FreeSans.otf",
                "/usr/share/fonts/truetype/freefont/FreeSans.ttf",
            ]

    for candidate in candidates:
        try:
            f = ImageFont.truetype(candidate, size)
            _font_cache[cache_key] = f
            return f
        except Exception:
            continue

    # Fallbacks
    if mono and (bold or italic):
        f = _load_font(size, bold=False, italic=False, mono=True)
        _font_cache[cache_key] = f
        return f
    if bold and italic:
        f = _load_font(size, bold=True, italic=False, mono=False)
        _font_cache[cache_key] = f
        return f
    if bold or italic:
        f = _load_font(size, bold=False, italic=False, mono=False)
        _font_cache[cache_key] = f
        return f
    if mono:
        f = _load_font(size, bold=False, italic=False, mono=False)
        _font_cache[cache_key] = f
        return f

    try:
        f = ImageFont.load_default(size=size)
    except TypeError:
        f = ImageFont.load_default()
    _font_cache[cache_key] = f
    return f


def _load_emoji_font() -> ImageFont.FreeTypeFont | None:
    """Load a system color emoji font if available."""
    candidates = [
        "NotoColorEmoji.ttf",
        "/usr/share/fonts/noto/NotoColorEmoji.ttf",
        "/usr/share/fonts/truetype/noto/NotoColorEmoji.ttf",
        "/usr/share/fonts/google-noto-color-emoji/NotoColorEmoji.ttf",
        "/System/Library/Fonts/Apple Color Emoji.ttc",
        "C:\\Windows\\Fonts\\seguiemj.ttf",
        "Apple Color Emoji",
        "Segoe UI Emoji",
    ]
    for c in candidates:
        for sz in [109, 128, 96, 64]:
            try:
                return ImageFont.truetype(c, sz)
            except Exception:
                continue
    return None


_emoji_font_instance: ImageFont.FreeTypeFont | None | bool = False
_emoji_cache: dict[tuple[str, int], Image.Image | None] = {}


def get_emoji_font() -> ImageFont.FreeTypeFont | None:
    global _emoji_font_instance
    if _emoji_font_instance is False:
        _emoji_font_instance = _load_emoji_font()
    return _emoji_font_instance


async def _get_emoji_image(
    emoji_key: str,
    target_size: int,
    emoji_font: ImageFont.ImageFont | None,
    is_custom: bool = False,
    custom_id: str | None = None,
) -> Image.Image | None:
    """Get a rendered and scaled PIL Image for a Unicode or Discord emoji."""
    cache_key = (emoji_key, target_size)
    if cache_key in _emoji_cache:
        return _emoji_cache[cache_key]

    # 1. Discord custom emoji
    if is_custom and custom_id:
        url = f"https://cdn.discordapp.com/emojis/{custom_id}.png"
        try:
            async with httpx.AsyncClient(timeout=2.0) as client:
                resp = await client.get(url)
                if resp.status_code == 200:
                    raw_img = Image.open(io.BytesIO(resp.content)).convert("RGBA")
                    w, h = raw_img.size
                    if w > 0 and h > 0:
                        scale = target_size / max(w, h)
                        new_w = max(1, int(w * scale))
                        new_h = max(1, int(h * scale))
                        res = raw_img.resize((new_w, new_h), Image.Resampling.LANCZOS)
                        _emoji_cache[cache_key] = res
                        return res
        except Exception as exc:
            log.debug("Failed to fetch Discord custom emoji %s: %s", custom_id, exc)
        _emoji_cache[cache_key] = None
        return None

    # 2. Unicode emoji: Try local system emoji font
    if emoji_font is not None:
        try:
            canvas = Image.new("RGBA", (180, 180), (0, 0, 0, 0))
            d = ImageDraw.Draw(canvas)
            d.text((10, 10), emoji_key, font=emoji_font, embedded_color=True)
            bbox = canvas.getbbox()
            if bbox:
                cropped = canvas.crop(bbox)
                w, h = cropped.size
                if w > 0 and h > 0:
                    scale = target_size / max(w, h)
                    new_w = max(1, int(w * scale))
                    new_h = max(1, int(h * scale))
                    res = cropped.resize((new_w, new_h), Image.Resampling.LANCZOS)
                    _emoji_cache[cache_key] = res
                    return res
        except Exception as exc:
            log.debug("Local emoji rendering failed for %s: %s", emoji_key, exc)

    # 3. Unicode emoji: Twemoji CDN fallback
    try:
        has_keycap = "\u20e3" in emoji_key
        codes = []
        for c in emoji_key:
            if c == "\ufe0f" and not has_keycap:
                continue
            codes.append(f"{ord(c):x}")
        code_str = "-".join(codes)
        if has_keycap and code_str.endswith("-fe0f-20e3"):
            code_str = code_str.replace("-fe0f-20e3", "-20e3")

        url = f"https://cdnjs.cloudflare.com/ajax/libs/twemoji/14.0.2/72x72/{code_str}.png"
        async with httpx.AsyncClient(timeout=2.0) as client:
            resp = await client.get(url)
            if resp.status_code == 200:
                raw_img = Image.open(io.BytesIO(resp.content)).convert("RGBA")
                w, h = raw_img.size
                if w > 0 and h > 0:
                    scale = target_size / max(w, h)
                    new_w = max(1, int(w * scale))
                    new_h = max(1, int(h * scale))
                    res = raw_img.resize((new_w, new_h), Image.Resampling.LANCZOS)
                    _emoji_cache[cache_key] = res
                    return res
    except Exception as exc:
        log.debug("Twemoji CDN fetch failed for %s: %s", emoji_key, exc)

    _emoji_cache[cache_key] = None
    return None


def _get_text_size(draw: ImageDraw.ImageDraw, text: str, font: ImageFont.ImageFont) -> tuple[int, int]:
    if not text:
        return 0, 0
    bbox = draw.textbbox((0, 0), text, font=font)
    try:
        width = int(draw.textlength(text, font=font))
    except Exception:
        width = bbox[2] - bbox[0]
    height = bbox[3] - bbox[1]
    return max(width, 0), max(height, 0)


def compute_table_scale(num_cols: int, num_rows: int, max_cell_len: int) -> int:
    """Determine canvas scale factor (2x for standard, 3x for complex)."""
    score = num_cols * 3 + num_rows * 2 + (max_cell_len // 20) * 3
    if score >= 35 or num_cols >= 6 or num_rows >= 12:
        return 3
    return 2


def _wrap_cell_text(
    draw: ImageDraw.ImageDraw,
    text: str,
    font: ImageFont.ImageFont,
    max_width: int,
) -> list[str]:
    """Wrap plain cell text into lines so it fits within max_width (backward compatibility)."""
    if not text:
        return [""]
    bbox = draw.textbbox((0, 0), text, font=font)
    if (bbox[2] - bbox[0]) <= max_width:
        return [text]

    words = text.split(" ")
    lines: list[str] = []
    current = words[0]
    for word in words[1:]:
        candidate = f"{current} {word}"
        bbox = draw.textbbox((0, 0), candidate, font=font)
        if (bbox[2] - bbox[0]) <= max_width:
            current = candidate
        else:
            lines.append(current)
            current = word
    lines.append(current)
    return lines


async def _wrap_rich_cell(
    draw: ImageDraw.ImageDraw,
    raw_text: str,
    is_header: bool,
    scaled_font_size: int,
    scale: int,
    emoji_target_size: int,
    emoji_font: ImageFont.ImageFont | None,
    max_width: int,
) -> list[FormattedLine]:
    """Parse rich cell text (bold, italic, code, underline, strikethrough, emojis) and wrap into FormattedLines."""
    text = raw_text.strip()
    if not text:
        return [FormattedLine(segments=[], width=0)]

    # Support <br> or <br/> for explicit multiline breaks
    sub_lines = re.split(r"<br\s*/?>", text, flags=re.IGNORECASE)
    all_formatted_lines: list[FormattedLine] = []

    for sub_line in sub_lines:
        line_text = sub_line.strip()
        # Replace emoji shortcodes with unicode emoji
        for sc, em in SHORTCODE_TO_EMOJI.items():
            if sc in line_text:
                line_text = line_text.replace(sc, em)

        if not line_text:
            all_formatted_lines.append(FormattedLine(segments=[], width=0))
            continue

        # 1. Parse formatting spans
        base_style = StyleState(bold=is_header)
        formatting_spans = _parse_formatting_spans(line_text, base_style)

        # 2. Within each span, parse emojis and build atomic word chunks
        word_chunks: list[list[Segment]] = []
        current_chunk: list[Segment] = []

        for span_text, style in formatting_spans:
            font = _load_font(scaled_font_size, bold=style.bold, italic=style.italic, mono=style.code)
            tokens: list[tuple[str, str, dict]] = []
            last_e_idx = 0
            for em_match in EMOJI_PATTERN.finditer(span_text):
                s_idx, e_idx = em_match.span()
                if s_idx > last_e_idx:
                    tokens.append(("text", span_text[last_e_idx:s_idx], {}))
                m_dict = em_match.groupdict()
                if m_dict.get("custom_id"):
                    tokens.append(("custom_emoji", span_text[s_idx:e_idx], m_dict))
                else:
                    tokens.append(("emoji", span_text[s_idx:e_idx], {}))
                last_e_idx = e_idx
            if last_e_idx < len(span_text):
                tokens.append(("text", span_text[last_e_idx:], {}))

            for tok_kind, tok_val, meta in tokens:
                if tok_kind == "custom_emoji":
                    c_id = meta.get("custom_id")
                    c_name = meta.get("custom_name") or "emoji"
                    em_img = await _get_emoji_image(c_name, emoji_target_size, emoji_font, is_custom=True, custom_id=c_id)
                    if em_img is not None:
                        em_w = em_img.size[0] + 4
                        current_chunk.append(
                            Segment(
                                text=None,
                                is_bold=style.bold,
                                is_italic=style.italic,
                                is_code=style.code,
                                is_strikethrough=style.strikethrough,
                                is_underline=style.underline,
                                emoji_img=em_img,
                                width=em_w,
                            )
                        )
                    else:
                        w, _ = _get_text_size(draw, f":{c_name}:", font)
                        if style.code:
                            w += 4 * scale
                        current_chunk.append(
                            Segment(
                                text=f":{c_name}:",
                                is_bold=style.bold,
                                is_italic=style.italic,
                                is_code=style.code,
                                is_strikethrough=style.strikethrough,
                                is_underline=style.underline,
                                emoji_img=None,
                                width=w,
                            )
                        )
                elif tok_kind == "emoji":
                    em_img = await _get_emoji_image(tok_val, emoji_target_size, emoji_font)
                    if em_img is not None:
                        em_w = em_img.size[0] + 4
                        current_chunk.append(
                            Segment(
                                text=None,
                                is_bold=style.bold,
                                is_italic=style.italic,
                                is_code=style.code,
                                is_strikethrough=style.strikethrough,
                                is_underline=style.underline,
                                emoji_img=em_img,
                                width=em_w,
                            )
                        )
                    else:
                        w, _ = _get_text_size(draw, tok_val, font)
                        if style.code:
                            w += 4 * scale
                        current_chunk.append(
                            Segment(
                                text=tok_val,
                                is_bold=style.bold,
                                is_italic=style.italic,
                                is_code=style.code,
                                is_strikethrough=style.strikethrough,
                                is_underline=style.underline,
                                emoji_img=None,
                                width=w,
                            )
                        )
                else:
                    parts = re.split(r"(\s+)", tok_val)
                    for part in parts:
                        if not part:
                            continue
                        if part.isspace():
                            if current_chunk:
                                word_chunks.append(current_chunk)
                                current_chunk = []
                        else:
                            w, _ = _get_text_size(draw, part, font)
                            if style.code:
                                w += 4 * scale
                            current_chunk.append(
                                Segment(
                                    text=part,
                                    is_bold=style.bold,
                                    is_italic=style.italic,
                                    is_code=style.code,
                                    is_strikethrough=style.strikethrough,
                                    is_underline=style.underline,
                                    emoji_img=None,
                                    width=w,
                                )
                            )

        if current_chunk:
            word_chunks.append(current_chunk)

        if not word_chunks:
            all_formatted_lines.append(FormattedLine(segments=[], width=0))
            continue

        space_font = _load_font(scaled_font_size, bold=is_header)
        space_w, _ = _get_text_size(draw, " ", space_font)
        space_seg = Segment(text=" ", is_bold=is_header, emoji_img=None, width=space_w)

        cur_line_segs: list[Segment] = []
        cur_line_w = 0

        for chunk in word_chunks:
            chunk_w = sum(s.width for s in chunk)
            needed_w = chunk_w if not cur_line_segs else (space_w + chunk_w)
            if not cur_line_segs:
                if chunk_w > max_width:
                    for seg in chunk:
                        if seg.text and seg.width > max_width:
                            sub_cur = ""
                            f = _load_font(scaled_font_size, bold=seg.is_bold, italic=seg.is_italic, mono=seg.is_code)
                            for ch in seg.text:
                                cand = sub_cur + ch
                                cand_w, _ = _get_text_size(draw, cand, f)
                                if seg.is_code:
                                    cand_w += 4 * scale
                                if cand_w <= max_width:
                                    sub_cur = cand
                                else:
                                    if sub_cur:
                                        sw, _ = _get_text_size(draw, sub_cur, f)
                                        if seg.is_code:
                                            sw += 4 * scale
                                        all_formatted_lines.append(
                                            FormattedLine(
                                                segments=[seg._replace(text=sub_cur, width=sw)],
                                                width=sw,
                                            )
                                        )
                                    sub_cur = ch
                            if sub_cur:
                                sw, _ = _get_text_size(draw, sub_cur, f)
                                if seg.is_code:
                                    sw += 4 * scale
                                cur_line_segs.append(seg._replace(text=sub_cur, width=sw))
                                cur_line_w += sw
                        else:
                            cur_line_segs.append(seg)
                            cur_line_w += seg.width
                else:
                    cur_line_segs.extend(chunk)
                    cur_line_w += chunk_w
            elif cur_line_w + needed_w <= max_width:
                cur_line_segs.append(space_seg)
                cur_line_segs.extend(chunk)
                cur_line_w += needed_w
            else:
                all_formatted_lines.append(FormattedLine(segments=cur_line_segs, width=cur_line_w))
                cur_line_segs = list(chunk)
                cur_line_w = chunk_w

        if cur_line_segs:
            all_formatted_lines.append(FormattedLine(segments=cur_line_segs, width=cur_line_w))

    return all_formatted_lines or [FormattedLine(segments=[], width=0)]


async def render_table(source: str) -> bytes | None:
    """Render a Markdown or LaTeX table into PNG image bytes with Discord palette, bold formatting, and emojis."""
    source = source.strip()
    if not source:
        return None

    try:
        data = parse_markdown_table(source)
        if data is None:
            data = parse_latex_tabular(source)
        if data is None:
            log.info("Could not parse table structure for rendering.")
            return None

        num_cols = len(data.headers)
        if num_cols == 0:
            return None

        # Calculate max cell length across headers and data
        max_cell_len = max(len(h) for h in data.headers)
        for row in data.rows:
            for cell in row:
                max_cell_len = max(max_cell_len, len(cell))

        # Complexity-based scale factor (2x standard high-res, 3x for complex)
        scale = compute_table_scale(num_cols, len(data.rows), max_cell_len)

        # Scale fonts and dimensions
        base_font_size = 15
        scaled_font_size = base_font_size * scale
        font_regular = _load_font(scaled_font_size, bold=False)
        font_bold = _load_font(scaled_font_size, bold=True)
        emoji_font = get_emoji_font()

        font_ascent, _ = font_regular.getmetrics()
        emoji_target_size = max(int(font_ascent * 0.95), 16)

        # Temporary draw to measure bounding boxes
        temp_img = Image.new("RGB", (1, 1))
        temp_draw = ImageDraw.Draw(temp_img)

        pad_x = 16 * scale
        pad_y = 10 * scale
        border_width = 1 * scale
        margin = 16 * scale
        min_col_width = 60 * scale
        max_col_width = 350 * scale
        min_table_width = 450 * scale

        # 1. Wrap headers and data cells to determine column widths and row heights
        wrapped_headers: list[list[FormattedLine]] = []
        for h in data.headers:
            lines = await _wrap_rich_cell(
                temp_draw, h, True, scaled_font_size, scale, emoji_target_size, emoji_font, max_col_width
            )
            wrapped_headers.append(lines)

        wrapped_rows: list[list[list[FormattedLine]]] = []
        for row in data.rows:
            wrapped_row: list[list[FormattedLine]] = []
            for cell in row:
                lines = await _wrap_rich_cell(
                    temp_draw, cell, False, scaled_font_size, scale, emoji_target_size, emoji_font, max_col_width
                )
                wrapped_row.append(lines)
            wrapped_rows.append(wrapped_row)

        # 2. Compute column widths based on wrapped lines
        col_widths = [min_col_width] * num_cols

        for i, lines in enumerate(wrapped_headers):
            for ln in lines:
                col_widths[i] = max(col_widths[i], ln.width + pad_x * 2)

        for w_row in wrapped_rows:
            for i, lines in enumerate(w_row):
                if i < num_cols:
                    for ln in lines:
                        col_widths[i] = max(col_widths[i], ln.width + pad_x * 2)

        # Distribute extra width if table width < min_table_width
        current_table_width = sum(col_widths)
        if current_table_width < min_table_width:
            extra_per_col = (min_table_width - current_table_width) // num_cols
            col_widths = [w + extra_per_col for w in col_widths]

        # 3. Calculate row heights based on number of wrapped lines
        _, base_line_h = _get_text_size(temp_draw, "Ag", font_regular)
        line_spacing = max(int(base_line_h * 1.3), 1)

        header_lines_count = max((len(lines) for lines in wrapped_headers), default=1)
        header_row_height = header_lines_count * line_spacing + pad_y * 2

        data_row_heights: list[int] = []
        for w_row in wrapped_rows:
            row_lines_count = max((len(lines) for lines in w_row), default=1)
            data_row_heights.append(row_lines_count * line_spacing + pad_y * 2)

        table_width = sum(col_widths) + (num_cols + 1) * border_width
        total_rows = 1 + len(data.rows)
        table_height = header_row_height + sum(data_row_heights) + (total_rows + 1) * border_width

        img_width = table_width + margin * 2
        img_height = table_height + margin * 2

        img = Image.new("RGBA", (img_width, img_height), color=DISCORD_BG)
        draw = ImageDraw.Draw(img)

        start_x = margin
        start_y = margin

        # Draw header row background
        header_rect = [
            start_x,
            start_y,
            start_x + table_width,
            start_y + header_row_height + border_width,
        ]
        draw.rectangle(header_rect, fill=DISCORD_HEADER_BG)

        # Draw alternating data rows backgrounds
        curr_y = start_y + header_row_height + border_width
        for idx, row_h in enumerate(data_row_heights):
            row_bg = DISCORD_ALT_ROW if idx % 2 == 1 else DISCORD_BG
            row_rect = [
                start_x,
                curr_y,
                start_x + table_width,
                curr_y + row_h,
            ]
            draw.rectangle(row_rect, fill=row_bg)
            curr_y += row_h + border_width

        # Draw horizontal grid lines
        y_line = start_y
        draw.line([(start_x, y_line), (start_x + table_width, y_line)], fill=DISCORD_BORDER, width=border_width)
        y_line += header_row_height + border_width
        draw.line([(start_x, y_line), (start_x + table_width, y_line)], fill=DISCORD_BORDER, width=border_width)

        for row_h in data_row_heights:
            y_line += row_h + border_width
            draw.line([(start_x, y_line), (start_x + table_width, y_line)], fill=DISCORD_BORDER, width=border_width)

        # Draw vertical grid lines
        x_line = start_x
        draw.line([(x_line, start_y), (x_line, start_y + table_height)], fill=DISCORD_BORDER, width=border_width)
        for w in col_widths:
            x_line += w + border_width
            draw.line([(x_line, start_y), (x_line, start_y + table_height)], fill=DISCORD_BORDER, width=border_width)

        def draw_formatted_line(line: FormattedLine, line_x: int, line_y: int, default_color: str) -> None:
            pos_x = line_x
            for seg in line.segments:
                if seg.emoji_img is not None:
                    em_h = seg.emoji_img.size[1]
                    em_y = line_y + (font_ascent - em_h)
                    img.paste(seg.emoji_img, (pos_x + 2, em_y), seg.emoji_img)
                    if seg.is_strikethrough:
                        strike_y = line_y + font_ascent // 2
                        draw.line([(pos_x, strike_y), (pos_x + seg.width, strike_y)], fill=default_color, width=max(1, scale))
                    if seg.is_underline:
                        under_y = line_y + font_ascent + 2 * scale
                        draw.line([(pos_x, under_y), (pos_x + seg.width, under_y)], fill=default_color, width=max(1, scale))
                    pos_x += seg.width
                elif seg.text:
                    f = _load_font(scaled_font_size, bold=seg.is_bold, italic=seg.is_italic, mono=seg.is_code)
                    if seg.is_code:
                        col = "#e0e1e5"
                    elif seg.is_bold:
                        col = DISCORD_HEADER_TEXT
                    else:
                        col = default_color

                    if seg.is_code:
                        pill_pad_v = 1 * scale
                        pill_x1 = pos_x
                        pill_y1 = line_y - pill_pad_v
                        pill_x2 = pos_x + seg.width
                        pill_y2 = line_y + base_line_h + pill_pad_v
                        try:
                            draw.rounded_rectangle([pill_x1, pill_y1, pill_x2, pill_y2], radius=3 * scale, fill="#202225")
                        except AttributeError:
                            draw.rectangle([pill_x1, pill_y1, pill_x2, pill_y2], fill="#202225")
                        draw.text((pos_x + 2 * scale, line_y), seg.text, fill=col, font=f)
                    else:
                        draw.text((pos_x, line_y), seg.text, fill=col, font=f)

                    if seg.is_strikethrough:
                        strike_y = line_y + font_ascent // 2
                        draw.line([(pos_x, strike_y), (pos_x + seg.width, strike_y)], fill=col, width=max(1, scale))

                    if seg.is_underline:
                        under_y = line_y + font_ascent + 2 * scale
                        draw.line([(pos_x, under_y), (pos_x + seg.width, under_y)], fill=col, width=max(1, scale))

                    pos_x += seg.width

        # Draw Header text
        curr_x = start_x + border_width
        header_text_y = start_y + border_width + pad_y
        for i, lines in enumerate(wrapped_headers):
            col_w = col_widths[i]
            align = data.alignments[i] if i < len(data.alignments) else "left"

            for line_idx, line in enumerate(lines):
                tw = line.width
                if align == "center":
                    tx = curr_x + (col_w - tw) // 2
                elif align == "right":
                    tx = curr_x + col_w - tw - pad_x
                else:
                    tx = curr_x + pad_x

                ty = header_text_y + line_idx * line_spacing
                draw_formatted_line(line, tx, ty, DISCORD_HEADER_TEXT)

            curr_x += col_w + border_width

        # Draw Data rows text
        row_y = start_y + header_row_height + border_width * 2 + pad_y
        for row_idx, w_row in enumerate(wrapped_rows):
            curr_x = start_x + border_width
            row_h = data_row_heights[row_idx]

            for i, lines in enumerate(w_row):
                col_w = col_widths[i]
                align = data.alignments[i] if i < len(data.alignments) else "left"

                for line_idx, line in enumerate(lines):
                    tw = line.width
                    if align == "center":
                        tx = curr_x + (col_w - tw) // 2
                    elif align == "right":
                        tx = curr_x + col_w - tw - pad_x
                    else:
                        tx = curr_x + pad_x

                    ty = row_y + line_idx * line_spacing
                    draw_formatted_line(line, tx, ty, DISCORD_TEXT)

                curr_x += col_w + border_width

            row_y += row_h + border_width

        buf = io.BytesIO()
        final_img = img.convert("RGB")
        final_img.save(buf, format="PNG")
        data_bytes = buf.getvalue()
        if not data_bytes.startswith(b"\x89PNG"):
            return None
        return data_bytes

    except Exception as exc:
        log.info(f"Failed to render table to PNG: {exc}")
        return None
