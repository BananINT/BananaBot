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

from PIL import Image, ImageDraw, ImageFont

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


def _load_font(size: int = 14) -> ImageFont.ImageFont:
    """Load a clean system TrueType font if available, falling back to default."""
    font_candidates = [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
        "/usr/share/fonts/truetype/freefont/FreeSans.ttf",
    ]
    for candidate in font_candidates:
        try:
            return ImageFont.truetype(candidate, size)
        except Exception:
            continue
    return ImageFont.load_default()


def _get_text_size(draw: ImageDraw.ImageDraw, text: str, font: ImageFont.ImageFont) -> tuple[int, int]:
    bbox = draw.textbbox((0, 0), text, font=font)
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
    """Wrap cell text into lines so it fits within max_width."""
    if not text:
        return [""]
    # Check if already fits in a single line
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


async def render_table(source: str) -> bytes | None:
    """Render a Markdown or LaTeX table into PNG image bytes with Discord palette and adaptive 2x/3x scaling."""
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
        font_regular = _load_font(scaled_font_size)
        font_bold = _load_font(scaled_font_size)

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
        wrapped_headers: list[list[str]] = []
        for h in data.headers:
            wrapped_headers.append(_wrap_cell_text(temp_draw, h, font_bold, max_col_width))

        wrapped_rows: list[list[list[str]]] = []
        for row in data.rows:
            wrapped_row: list[list[str]] = []
            for cell in row:
                wrapped_row.append(_wrap_cell_text(temp_draw, cell, font_regular, max_col_width))
            wrapped_rows.append(wrapped_row)

        # 2. Compute column widths based on wrapped lines
        col_widths = [min_col_width] * num_cols

        for i, lines in enumerate(wrapped_headers):
            for ln in lines:
                w, _ = _get_text_size(temp_draw, ln, font_bold)
                col_widths[i] = max(col_widths[i], w + pad_x * 2)

        for w_row in wrapped_rows:
            for i, lines in enumerate(w_row):
                if i < num_cols:
                    for ln in lines:
                        w, _ = _get_text_size(temp_draw, ln, font_regular)
                        col_widths[i] = max(col_widths[i], w + pad_x * 2)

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

        img = Image.new("RGB", (img_width, img_height), color=DISCORD_BG)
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

        # Draw Header text
        curr_x = start_x + border_width
        header_text_y = start_y + border_width + pad_y
        for i, lines in enumerate(wrapped_headers):
            col_w = col_widths[i]
            align = data.alignments[i] if i < len(data.alignments) else "left"

            for line_idx, line_text in enumerate(lines):
                tw, _ = _get_text_size(draw, line_text, font_bold)
                if align == "center":
                    tx = curr_x + (col_w - tw) // 2
                elif align == "right":
                    tx = curr_x + col_w - tw - pad_x
                else:
                    tx = curr_x + pad_x

                ty = header_text_y + line_idx * line_spacing
                draw.text((tx, ty), line_text, fill=DISCORD_HEADER_TEXT, font=font_bold)

            curr_x += col_w + border_width

        # Draw Data rows text
        row_y = start_y + header_row_height + border_width * 2 + pad_y
        for row_idx, w_row in enumerate(wrapped_rows):
            curr_x = start_x + border_width
            row_h = data_row_heights[row_idx]

            for i, lines in enumerate(w_row):
                col_w = col_widths[i]
                align = data.alignments[i] if i < len(data.alignments) else "left"

                for line_idx, line_text in enumerate(lines):
                    tw, _ = _get_text_size(draw, line_text, font_regular)
                    if align == "center":
                        tx = curr_x + (col_w - tw) // 2
                    elif align == "right":
                        tx = curr_x + col_w - tw - pad_x
                    else:
                        tx = curr_x + pad_x

                    ty = row_y + line_idx * line_spacing
                    draw.text((tx, ty), line_text, fill=DISCORD_TEXT, font=font_regular)

                curr_x += col_w + border_width

            row_y += row_h + border_width

        buf = io.BytesIO()
        img.save(buf, format="PNG")
        data_bytes = buf.getvalue()
        if not data_bytes.startswith(b"\x89PNG"):
            return None
        return data_bytes

    except Exception as exc:
        log.info(f"Failed to render table to PNG: {exc}")
        return None
