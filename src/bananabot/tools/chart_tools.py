"""
tools/chart_tools.py — Render high-DPI dark-themed charts using Chart.js & Playwright.

Generates bar, line, pie, doughnut, and radar charts styled for Discord's #313338 dark theme
and attaches them directly to the outgoing reply.
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Literal

import httpx

from bananabot.browser import launch_browser
from bananabot.log import get_logger
from bananabot.tools.image_tools import hold_image

log = get_logger(__name__)

VENDOR_DIR = Path(__file__).parent.parent / "vendor"
CHART_JS_PATH = VENDOR_DIR / "chart.min.js"

DISCORD_DARK_BG = "#313338"
DISCORD_PALETTE = [
    "#5865F2",  # Blurple
    "#57F287",  # Green
    "#FEE75C",  # Yellow
    "#EB459E",  # Fuchsia
    "#00A8FC",  # Cyan
    "#ED4245",  # Red
    "#9B59B6",  # Purple
    "#E67E22",  # Orange
]


def _build_chart_config(
    chart_type: str,
    title: str,
    labels: list[str],
    data: list[float] | None = None,
    series_label: str = "Value",
    datasets_json: str = "",
) -> dict[str, Any]:
    """Construct a clean, dark-themed Chart.js v4 configuration dictionary."""
    is_circular = chart_type in ("pie", "doughnut", "radar")

    datasets: list[dict[str, Any]] = []
    if datasets_json and datasets_json.strip():
        try:
            parsed = json.loads(datasets_json)
            if isinstance(parsed, list):
                for idx, ds in enumerate(parsed):
                    if isinstance(ds, dict):
                        color = DISCORD_PALETTE[idx % len(DISCORD_PALETTE)]
                        ds.setdefault("borderColor", color)
                        if chart_type in ("line", "radar"):
                            ds.setdefault("backgroundColor", color + "33")
                            ds.setdefault("fill", True)
                        elif chart_type in ("pie", "doughnut"):
                            ds.setdefault("backgroundColor", DISCORD_PALETTE[: len(labels)])
                        else:
                            ds.setdefault("backgroundColor", color)
                            ds.setdefault("borderRadius", 6)
                        datasets.append(ds)
        except Exception as exc:
            log.warning(f"Failed to parse datasets_json: {exc}; falling back to single series.")

    if not datasets:
        values = data or []
        if chart_type in ("pie", "doughnut"):
            bg_colors = [DISCORD_PALETTE[i % len(DISCORD_PALETTE)] for i in range(len(labels))]
            datasets = [
                {
                    "label": series_label,
                    "data": values,
                    "backgroundColor": bg_colors,
                    "borderColor": DISCORD_DARK_BG,
                    "borderWidth": 2,
                }
            ]
        elif chart_type in ("line", "radar"):
            color = DISCORD_PALETTE[0]
            datasets = [
                {
                    "label": series_label,
                    "data": values,
                    "borderColor": color,
                    "backgroundColor": color + "33",
                    "borderWidth": 3,
                    "fill": True,
                    "tension": 0.3,
                }
            ]
        else:
            # Bar chart
            color = DISCORD_PALETTE[0]
            datasets = [
                {
                    "label": series_label,
                    "data": values,
                    "backgroundColor": color,
                    "borderRadius": 6,
                }
            ]

    config: dict[str, Any] = {
        "type": chart_type,
        "data": {
            "labels": labels,
            "datasets": datasets,
        },
        "options": {
            "animation": False,
            "responsive": False,
            "plugins": {
                "title": {
                    "display": bool(title),
                    "text": title,
                    "color": "#F2F3F5",
                    "font": {"size": 20, "weight": "bold", "family": "Arial, sans-serif"},
                    "padding": {"top": 12, "bottom": 16},
                },
                "legend": {
                    "display": len(datasets) > 1 or chart_type in ("pie", "doughnut"),
                    "labels": {
                        "color": "#DBDEE1",
                        "font": {"size": 13, "family": "Arial, sans-serif"},
                    },
                },
            },
        },
    }

    if not is_circular:
        config["options"]["scales"] = {
            "x": {
                "ticks": {"color": "#949BA4", "font": {"size": 12}},
                "grid": {"color": "rgba(255, 255, 255, 0.08)"},
            },
            "y": {
                "ticks": {"color": "#949BA4", "font": {"size": 12}},
                "grid": {"color": "rgba(255, 255, 255, 0.08)"},
            },
        }
    elif chart_type == "radar":
        config["options"]["scales"] = {
            "r": {
                "angleLines": {"color": "rgba(255, 255, 255, 0.12)"},
                "grid": {"color": "rgba(255, 255, 255, 0.08)"},
                "pointLabels": {"color": "#DBDEE1", "font": {"size": 13}},
                "ticks": {"color": "#949BA4", "backdropColor": "transparent"},
            }
        }

    return config


async def _render_via_playwright(chart_config: dict[str, Any], is_circular: bool) -> bytes:
    """Render the chart locally via Playwright Chromium + vendored Chart.js."""
    from playwright.async_api import async_playwright

    chart_js_code = CHART_JS_PATH.read_text(encoding="utf-8")
    w, h = (700, 520) if is_circular else (900, 500)
    canvas_w, canvas_h = w - 40, h - 40

    html = f"""<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8">
<style>
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  body {{
    background: {DISCORD_DARK_BG};
    width: {w}px;
    height: {h}px;
    display: flex;
    justify-content: center;
    align-items: center;
    overflow: hidden;
  }}
</style>
<script>{chart_js_code}</script>
</head>
<body>
  <canvas id="chart" width="{canvas_w}" height="{canvas_h}"></canvas>
  <script>
    new Chart(document.getElementById('chart'), {json.dumps(chart_config)});
  </script>
</body>
</html>"""

    async with async_playwright() as p:
        browser = await launch_browser(p)
        page = await browser.new_page(
            viewport={"width": w, "height": h},
            device_scale_factor=2,
        )
        await page.set_content(html)
        png_bytes = await page.screenshot(type="png")
        await browser.close()
        return png_bytes


async def _render_via_quickchart(chart_config: dict[str, Any]) -> bytes:
    """Fallback renderer via QuickChart if local Playwright fails."""
    async with httpx.AsyncClient(timeout=15.0) as client:
        resp = await client.post(
            "https://quickchart.io/chart",
            json={
                "chart": chart_config,
                "backgroundColor": DISCORD_DARK_BG,
                "devicePixelRatio": 2,
            },
        )
        resp.raise_for_status()
        return resp.content


async def render_chart(
    chart_type: Literal["bar", "line", "pie", "doughnut", "radar"],
    title: str,
    labels: list[str],
    data: list[float] | None = None,
    series_label: str = "Value",
    datasets_json: str = "",
) -> str:
    """
    Plot and attach a high-DPI dark-mode chart to your Discord reply.

    Args:
        chart_type: The type of chart: 'bar', 'line', 'pie', 'doughnut', or 'radar'.
        title: Title shown at the top of the chart.
        labels: Category labels for the X-axis or slices (e.g. ['Q1', 'Q2', 'Q3', 'Q4'] or ['Rust', 'Python', 'Go']).
        data: Numeric data points for a single series (e.g. [12.5, 45.0, 78.2]).
        series_label: Name for the data series (e.g. 'Revenue ($k)' or 'Popularity (%)').
        datasets_json: Optional JSON string for multiple series, e.g. '[{"label": "2024", "data": [1, 2]}, {"label": "2025", "data": [3, 4]}]'.
    """
    cleaned_type = chart_type.strip().lower()
    if cleaned_type not in ("bar", "line", "pie", "doughnut", "radar"):
        return f"Error: Unsupported chart type '{chart_type}'. Choose from 'bar', 'line', 'pie', 'doughnut', 'radar'."

    if not labels:
        return "Error: At least one label is required in 'labels'."

    if not data and not datasets_json:
        return "Error: Provide numeric values in 'data' or multi-series definitions in 'datasets_json'."

    config_dict = _build_chart_config(
        chart_type=cleaned_type,
        title=title,
        labels=labels,
        data=data,
        series_label=series_label,
        datasets_json=datasets_json,
    )

    is_circular = cleaned_type in ("pie", "doughnut", "radar")
    png_bytes: bytes | None = None

    # 1. Primary: Local Playwright + Vendored Chart.js
    try:
        png_bytes = await _render_via_playwright(config_dict, is_circular=is_circular)
    except Exception as exc:
        log.warning(f"Local Playwright chart rendering failed: {exc}; attempting QuickChart fallback.")

    # 2. Secondary Fallback: QuickChart
    if png_bytes is None:
        try:
            png_bytes = await _render_via_quickchart(config_dict)
        except Exception as fallback_exc:
            log.error(f"QuickChart fallback rendering also failed: {fallback_exc}", exc_info=True)
            return f"Error: Failed to render chart '{title}': {fallback_exc}"

    slug = re.sub(r"[^a-z0-9]+", "_", title.lower()).strip("_")[:30] or "chart"
    filename = f"{slug}_{cleaned_type}.png"

    hold_image(filename, png_bytes, f"Chart: {title}")
    log.info(f"Rendered chart '{title}' ({cleaned_type}, {len(png_bytes) // 1024}KB)")
    return f"[Chart '{title}' ({cleaned_type}) rendered and attached to reply]"
