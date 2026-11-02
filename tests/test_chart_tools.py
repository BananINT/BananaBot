"""
Tests for Chart.js Visualizer (render_chart).
"""
from __future__ import annotations

import os
from unittest.mock import patch

import pytest

os.environ.setdefault("DISCORD_TOKEN", "x")
os.environ.setdefault("ADMIN_USER_ID", "1")

from bananabot.tools.chart_tools import render_chart
from bananabot.tools.image_tools import start_collecting, take_pending


@pytest.fixture(autouse=True)
def image_collector():
    start_collecting()
    yield
    take_pending()


@pytest.mark.asyncio
async def test_render_chart_unsupported_type():
    res = await render_chart(
        chart_type="scatter",  # type: ignore[arg-type]
        title="Invalid",
        labels=["A", "B"],
        data=[1.0, 2.0],
    )
    assert "Error: Unsupported chart type" in res
    assert take_pending() == []


@pytest.mark.asyncio
async def test_render_chart_empty_labels_or_data():
    res_no_labels = await render_chart("bar", "Title", labels=[], data=[1.0])
    assert "Error: At least one label is required" in res_no_labels

    res_no_data = await render_chart("bar", "Title", labels=["A"], data=None, datasets_json="")
    assert "Error: Provide numeric values" in res_no_data


@pytest.mark.asyncio
@pytest.mark.usefixtures("browser_worker")
async def test_render_chart_bar_local():
    res = await render_chart(
        chart_type="bar",
        title="Languages",
        labels=["Python", "Rust", "Go"],
        data=[90.0, 85.0, 75.0],
        series_label="Score",
    )
    assert "[Chart 'Languages' (bar) rendered and attached to reply]" in res

    pending = take_pending()
    assert len(pending) == 1
    assert pending[0].filename == "languages_bar.png"
    assert pending[0].data.startswith(b"\x89PNG")
    assert len(pending[0].data) > 5000


@pytest.mark.asyncio
@pytest.mark.usefixtures("browser_worker")
async def test_render_chart_pie_and_radar():
    res_pie = await render_chart(
        chart_type="pie",
        title="Market Share",
        labels=["Product A", "Product B", "Product C"],
        data=[40.0, 35.0, 25.0],
    )
    assert "pie" in res_pie
    assert len(take_pending()) == 1

    res_radar = await render_chart(
        chart_type="radar",
        title="Stats",
        labels=["Speed", "Power", "Defense", "Range"],
        data=[80.0, 95.0, 70.0, 85.0],
    )
    assert "radar" in res_radar
    assert len(take_pending()) == 1


@pytest.mark.asyncio
@pytest.mark.usefixtures("browser_worker")
async def test_render_chart_multiseries_json():
    datasets = [
        {"label": "2024", "data": [10.0, 20.0]},
        {"label": "2025", "data": [15.0, 30.0]},
    ]
    import json
    res = await render_chart(
        chart_type="line",
        title="Growth",
        labels=["H1", "H2"],
        datasets_json=json.dumps(datasets),
    )
    assert "line" in res
    pending = take_pending()
    assert len(pending) == 1
    assert pending[0].filename == "growth_line.png"


@pytest.mark.asyncio
async def test_render_chart_quickchart_fallback_when_playwright_fails():
    fake_png = b"\x89PNG\r\n\x1a\nfakechartbytes"
    with patch("bananabot.tools.chart_tools._render_via_playwright", side_effect=RuntimeError("Playwright crashed")), \
         patch("bananabot.tools.chart_tools.is_external_chart_fallback_enabled", return_value=True), \
         patch("bananabot.tools.chart_tools._render_via_quickchart", return_value=fake_png) as mock_qc:
        res = await render_chart("bar", "Fallback Chart", labels=["X", "Y"], data=[1, 2])
        assert "[Chart 'Fallback Chart' (bar) rendered and attached to reply]" in res
        assert mock_qc.called
        pending = take_pending()
        assert len(pending) == 1
        assert pending[0].data == fake_png


@pytest.mark.asyncio
@pytest.mark.usefixtures("browser_worker")
async def test_render_chart_surface_formula():
    res = await render_chart(
        chart_type="surface",
        title="Sombrero Wave",
        datasets_json="sin(sqrt(x^2 + y^2))",
    )
    assert "[Chart 'Sombrero Wave' (surface) rendered and attached to reply]" in res
    pending = take_pending()
    assert len(pending) == 1
    assert pending[0].filename == "sombrero_wave_surface.png"
    assert pending[0].data.startswith(b"\x89PNG")
    assert len(pending[0].data) > 10000


@pytest.mark.asyncio
@pytest.mark.usefixtures("browser_worker")
async def test_render_chart_surface_2d_matrix():
    import json

    grid = [
        [1.0, 2.0, 3.0],
        [2.0, 4.0, 6.0],
        [3.0, 6.0, 9.0],
    ]
    res = await render_chart(
        chart_type="surface",
        title="Custom Matrix Surface",
        datasets_json=json.dumps(grid),
    )
    assert "[Chart 'Custom Matrix Surface' (surface) rendered and attached to reply]" in res
    pending = take_pending()
    assert len(pending) == 1
    assert pending[0].filename == "custom_matrix_surface_surface.png"
    assert pending[0].data.startswith(b"\x89PNG")


@pytest.mark.asyncio
@pytest.mark.usefixtures("browser_worker")
async def test_render_chart_surface_preset():
    res = await render_chart(
        chart_type="surface",
        title="Peaks Surface",
        series_label="peaks",
    )
    assert "surface" in res
    pending = take_pending()
    assert len(pending) == 1
    assert pending[0].data.startswith(b"\x89PNG")


@pytest.mark.asyncio
@pytest.mark.usefixtures("browser_worker")
async def test_render_chart_native_list_and_dict_datasets_json():
    # Pass native list directly (not json.dumps string)
    datasets = [
        {"label": "Direct Series 1", "data": [10.0, 20.0]},
        {"label": "Direct Series 2", "data": [15.0, 30.0]},
    ]
    res_list = await render_chart(
        chart_type="line",
        title="Direct List",
        labels=["H1", "H2"],
        datasets_json=datasets,  # type: ignore[arg-type]
    )
    assert "[Chart 'Direct List' (line) rendered and attached to reply]" in res_list
    assert len(take_pending()) == 1

    # Pass native dict directly for surface
    surface_dict = {
        "z": [[1.0, 2.0], [3.0, 4.0]],
        "x_title": "Custom X",
    }
    res_dict = await render_chart(
        chart_type="surface",
        title="Direct Dict",
        datasets_json=surface_dict,  # type: ignore[arg-type]
    )
    assert "[Chart 'Direct Dict' (surface) rendered and attached to reply]" in res_dict
    assert len(take_pending()) == 1


