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


async def render_table(source: str) -> bytes | None:
    """Render a Markdown or LaTeX table into PNG image bytes with Discord palette."""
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

        # Setup styling dimensions
        font_regular = _load_font(15)
        font_bold = _load_font(15)

        # Temporary image to measure text bounding boxes
        temp_img = Image.new("RGB", (1, 1))
        temp_draw = ImageDraw.Draw(temp_img)

        pad_x = 16
        pad_y = 10
        min_col_width = 60

        num_cols = len(data.headers)
        col_widths = [min_col_width] * num_cols

        # Compute column widths from headers
        for i, h in enumerate(data.headers):
            w, _ = _get_text_size(temp_draw, h, font_bold)
            col_widths[i] = max(col_widths[i], w + pad_x * 2)

        # Compute column widths from data rows
        for row in data.rows:
            for i, cell in enumerate(row):
                if i < num_cols:
                    w, _ = _get_text_size(temp_draw, cell, font_regular)
                    col_widths[i] = max(col_widths[i], w + pad_x * 2)

        # Row heights
        _, h_height = _get_text_size(temp_draw, "Ag", font_bold)
        header_row_height = h_height + pad_y * 2

        _, r_height = _get_text_size(temp_draw, "Ag", font_regular)
        data_row_height = r_height + pad_y * 2

        border_width = 1
        margin = 12

        table_width = sum(col_widths) + (num_cols + 1) * border_width
        total_rows = 1 + len(data.rows)
        table_height = header_row_height + len(data.rows) * data_row_height + (total_rows + 1) * border_width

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
        for idx, _ in enumerate(data.rows):
            row_bg = DISCORD_ALT_ROW if idx % 2 == 1 else DISCORD_BG
            row_rect = [
                start_x,
                curr_y,
                start_x + table_width,
                curr_y + data_row_height,
            ]
            draw.rectangle(row_rect, fill=row_bg)
            curr_y += data_row_height + border_width

        # Draw horizontal grid lines
        y_line = start_y
        draw.line([(start_x, y_line), (start_x + table_width, y_line)], fill=DISCORD_BORDER, width=border_width)
        y_line += header_row_height + border_width
        draw.line([(start_x, y_line), (start_x + table_width, y_line)], fill=DISCORD_BORDER, width=border_width)

        for _ in data.rows:
            y_line += data_row_height + border_width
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
        for i, header_text in enumerate(data.headers):
            tw, _ = _get_text_size(draw, header_text, font_bold)
            col_w = col_widths[i]
            align = data.alignments[i] if i < len(data.alignments) else "left"

            if align == "center":
                tx = curr_x + (col_w - tw) // 2
            elif align == "right":
                tx = curr_x + col_w - tw - pad_x
            else:
                tx = curr_x + pad_x

            draw.text((tx, header_text_y), header_text, fill=DISCORD_HEADER_TEXT, font=font_bold)
            curr_x += col_w + border_width

        # Draw Data rows text
        row_y = start_y + header_row_height + border_width * 2 + pad_y
        for row in data.rows:
            curr_x = start_x + border_width
            for i, cell_text in enumerate(row):
                tw, _ = _get_text_size(draw, cell_text, font_regular)
                col_w = col_widths[i]
                align = data.alignments[i] if i < len(data.alignments) else "left"

                if align == "center":
                    tx = curr_x + (col_w - tw) // 2
                elif align == "right":
                    tx = curr_x + col_w - tw - pad_x
                else:
                    tx = curr_x + pad_x

                draw.text((tx, row_y), cell_text, fill=DISCORD_TEXT, font=font_regular)
                curr_x += col_w + border_width
            row_y += data_row_height + border_width

        buf = io.BytesIO()
        img.save(buf, format="PNG")
        data_bytes = buf.getvalue()
        if not data_bytes.startswith(b"\x89PNG"):
            return None
        return data_bytes

    except Exception as exc:
        log.info(f"Failed to render table to PNG: {exc}")
        return None
