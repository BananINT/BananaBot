"""
test_image_sizing.py — Unit tests for adaptive 2x/3x resolution scaling,
cell word-wrapping, and image padding across tables, diagrams, and latex.
"""
from __future__ import annotations

import io
from PIL import Image
import pytest

from bananabot.tables import compute_table_scale, _wrap_cell_text, _load_font, render_table
from bananabot.diagrams import compute_diagram_scale, _post_process_diagram
from bananabot.latex import compute_latex_params, _post_process_latex


def test_table_complexity_scaling():
    # Simple table (2-3 cols, few rows): scale 2
    assert compute_table_scale(3, 4, 15) == 2
    assert compute_table_scale(2, 5, 20) == 2

    # Complex table (many cols or rows or long content): scale 3
    assert compute_table_scale(6, 10, 15) == 3
    assert compute_table_scale(4, 15, 20) == 3
    assert compute_table_scale(7, 20, 60) == 3


def test_table_cell_word_wrapping():
    font = _load_font(15)
    temp = Image.new("RGB", (1, 1))
    from PIL import ImageDraw
    draw = ImageDraw.Draw(temp)

    short_text = "Hello world"
    lines = _wrap_cell_text(draw, short_text, font, max_width=300)
    assert lines == ["Hello world"]

    long_text = "This is a rather long sentence designed to test cell word wrapping in our table renderer."
    wrapped = _wrap_cell_text(draw, long_text, font, max_width=120)
    assert len(wrapped) > 1
    assert " ".join(wrapped) == long_text


@pytest.mark.asyncio
async def test_table_minimum_width_and_dimensions():
    simple_source = "| A | B |\n|---|---|\n| 1 | 2 |"
    data = await render_table(simple_source)
    assert data is not None
    img = Image.open(io.BytesIO(data))
    # At 2x scale, min table width is 450 * 2 = 900px + margins
    assert img.width >= 900
    assert img.height >= 100


@pytest.mark.asyncio
async def test_table_complex_dimensions():
    headers = " | ".join(f"Column_{i}" for i in range(7))
    seps = " | ".join("---" for _ in range(7))
    rows = "\n".join(
        " | ".join(f"data_{r}_{c}" for c in range(7))
        for r in range(12)
    )
    complex_source = f"| {headers} |\n| {seps} |\n| {rows} |"
    data = await render_table(complex_source)
    assert data is not None
    img = Image.open(io.BytesIO(data))
    # At 3x scale, width is large and high-res
    assert img.width > 1500
    assert img.height > 1000


def test_diagram_complexity_scaling():
    simple_source = "graph TD\nA-->B"
    assert compute_diagram_scale(simple_source) == 2

    complex_source = "graph TD\n" + "\n".join(f"Node{i}-->Node{i+1}" for i in range(25))
    assert compute_diagram_scale(complex_source) == 3


def test_diagram_post_processing_padding_and_upscale():
    # Create small dummy PNG (80x80)
    temp = Image.new("RGB", (80, 80), color=(50, 50, 50))
    buf = io.BytesIO()
    temp.save(buf, format="PNG")
    raw_bytes = buf.getvalue()

    processed_bytes = _post_process_diagram(raw_bytes, "graph TD\nA-->B")
    img = Image.open(io.BytesIO(processed_bytes))

    # Small diagram scaled up (at least 3x for <= 200px) + 24*2 padding
    assert img.width >= 80 * 3 + 48
    assert img.height >= 80 * 3 + 48


def test_latex_complexity_params():
    simple_formula = "E = mc^2"
    dpi, font_size = compute_latex_params(simple_formula)
    assert dpi == 300
    assert font_size == r"\huge"

    medium_formula = r"\int_{-\infty}^{\infty} e^{-x^2} dx = \sqrt{\pi}"
    dpi_m, font_size_m = compute_latex_params(medium_formula)
    assert dpi_m == 450
    assert font_size_m == r"\Large"

    multiline_matrix = r"\begin{pmatrix} a & b \\ c & d \end{pmatrix}"
    dpi_c, font_size_c = compute_latex_params(multiline_matrix)
    assert dpi_c == 600
    assert font_size_c == r"\normalsize"


def test_latex_post_processing_padding():
    temp = Image.new("RGB", (100, 50), color=(255, 255, 255))
    buf = io.BytesIO()
    temp.save(buf, format="PNG")
    raw_bytes = buf.getvalue()

    padded_bytes = _post_process_latex(raw_bytes)
    img = Image.open(io.BytesIO(padded_bytes))

    # 24px padding on each side: 100 + 48 = 148, 50 + 48 = 98
    assert img.width == 148
    assert img.height == 98
