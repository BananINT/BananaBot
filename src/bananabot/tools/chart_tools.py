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
from bananabot.external_services_state import is_external_chart_fallback_enabled
from bananabot.log import get_logger
from bananabot.expressions import evaluate
from bananabot.tools.image_tools import hold_image

log = get_logger(__name__)

VENDOR_DIR = Path(__file__).parent.parent / "vendor"
CHART_JS_PATH = VENDOR_DIR / "chart.min.js"
PLOTLY_JS_PATH = VENDOR_DIR / "plotly-gl3d.min.js"

DISCORD_DARK_BG = "#313338"
DISCORD_PANEL_BG = "#2b2d31"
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

SURFACE_PRESETS: dict[str, str] = {
    "sombrero": "sin(sqrt(x**2 + y**2) + 1e-6) / (sqrt(x**2 + y**2) + 1e-6)",
    "sinc": "sin(sqrt(x**2 + y**2) + 1e-6) / (sqrt(x**2 + y**2) + 1e-6)",
    "saddle": "x**2 - y**2",
    "paraboloid": "x**2 + y**2",
    "ripple": "cos(x) * sin(y)",
    "peaks": "3*(1-x)**2 * exp(-(x**2) - (y+1)**2) - 10*(x/5 - x**3 - y**5)*exp(-x**2 - y**2) - (1/3)*exp(-(x+1)**2 - y**2)",
    "gaussian": "exp(-(x**2 + y**2) / 4)",
    "wave": "sin(x) * cos(y)",
}


def _eval_surface_formula(
    expr: str,
    x_range: tuple[float, float] = (-5.0, 5.0),
    y_range: tuple[float, float] = (-5.0, 5.0),
    resolution: int = 35,
) -> tuple[list[float], list[float], list[list[float]]]:
    """Safely evaluate a mathematical surface expression z = f(x, y)."""
    import numpy as np

    clean_expr = expr.strip()
    if clean_expr.lower().startswith("z="):
        clean_expr = clean_expr[2:].strip()
    clean_expr = clean_expr.replace("^", "**")

    low = clean_expr.lower().strip()
    if low in SURFACE_PRESETS:
        clean_expr = SURFACE_PRESETS[low]

    x = np.linspace(x_range[0], x_range[1], resolution)
    y = np.linspace(y_range[0], y_range[1], resolution)
    X, Y = np.meshgrid(x, y)
    r = np.sqrt(X**2 + Y**2)

    safe_dict = {
        "x": X,
        "y": Y,
        "X": X,
        "Y": Y,
        "r": r,
        "R": r,
        "sin": np.sin,
        "cos": np.cos,
        "tan": np.tan,
        "sqrt": np.sqrt,
        "exp": np.exp,
        "log": np.log,
        "abs": np.abs,
        "pi": np.pi,
        "e": np.e,
        "sinh": np.sinh,
        "cosh": np.cosh,
        "tanh": np.tanh,
        "sinc": np.sinc,
    }

    with np.errstate(all="raise"):
        Z = evaluate(clean_expr, {k: v for k, v in safe_dict.items() if not callable(v)},
                     {k: v for k, v in safe_dict.items() if callable(v)})
    if isinstance(Z, (int, float)):
        Z = np.full_like(X, float(Z))
    if not isinstance(Z, np.ndarray) or Z.shape != X.shape:
        raise ValueError("Formula must produce a scalar or a value for each grid point")
    return x.round(2).tolist(), y.round(2).tolist(), Z.round(4).tolist()


def _build_surface_config(
    title: str,
    labels: list[str] | None = None,
    data: list[float] | None = None,
    series_label: str = "Value",
    datasets_json: str = "",
) -> tuple[list[float], list[float], list[list[float]], str, str, str, str]:
    """Parse 3D surface parameters into coordinate grids and styling."""
    x: list[float] = []
    y: list[float] = []
    z: list[list[float]] = []
    x_title = "X Axis"
    y_title = "Y Axis"
    z_title = series_label or "Z Axis"
    colorscale = "Viridis"

    parsed_json: Any = None
    if isinstance(datasets_json, (dict, list)):
        parsed_json = datasets_json
    elif isinstance(datasets_json, str) and datasets_json.strip():
        raw = datasets_json.strip()
        try:
            parsed_json = json.loads(raw)
        except Exception:
            parsed_json = raw

    if isinstance(parsed_json, dict):
        if "z" in parsed_json and isinstance(parsed_json["z"], list):
            z = parsed_json["z"]
            if "x" in parsed_json and isinstance(parsed_json["x"], list):
                x = parsed_json["x"]
            if "y" in parsed_json and isinstance(parsed_json["y"], list):
                y = parsed_json["y"]
            colorscale = parsed_json.get("colorscale", colorscale)
            x_title = parsed_json.get("x_title", x_title)
            y_title = parsed_json.get("y_title", y_title)
            z_title = parsed_json.get("z_title", z_title)
        elif "equation" in parsed_json or "formula" in parsed_json:
            eq = str(parsed_json.get("equation") or parsed_json.get("formula"))
            colorscale = parsed_json.get("colorscale", colorscale)
            x, y, z = _eval_surface_formula(eq)
    elif isinstance(parsed_json, list) and len(parsed_json) > 0 and isinstance(parsed_json[0], list):
        z = parsed_json
    elif isinstance(parsed_json, str) and parsed_json:
        x, y, z = _eval_surface_formula(parsed_json)
        z_title = parsed_json

    if not z and series_label:
        low_label = series_label.lower().strip()
        if low_label in SURFACE_PRESETS or any(
            k in low_label for k in ["sin", "cos", "x^", "x**", "sqrt", "exp", "peaks", "saddle"]
        ):
            x, y, z = _eval_surface_formula(series_label)
            z_title = series_label

    if not z and data:
        n = len(data)
        import math

        side = int(math.isqrt(n))
        if side * side == n and side >= 2:
            z = [data[i * side : (i + 1) * side] for i in range(side)]
        elif labels and len(labels) > 0 and n % len(labels) == 0:
            cols = len(labels)
            rows = n // cols
            z = [data[r * cols : (r + 1) * cols] for r in range(rows)]
        else:
            z = [data]

    if not z:
        raise ValueError("Provide a surface formula or numeric grid")

    rows = len(z)
    cols = len(z[0]) if rows > 0 and isinstance(z[0], list) else 1

    if not x:
        if labels and len(labels) == cols:
            try:
                x = [float(lbl) for lbl in labels]
            except ValueError:
                x = list(range(cols))
        else:
            x = [round(v, 2) for v in [i - (cols - 1) / 2 for i in range(cols)]]

    if not y:
        y = [round(v, 2) for v in [i - (rows - 1) / 2 for i in range(rows)]]

    return x, y, z, x_title, y_title, z_title, colorscale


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
    if datasets_json:
        try:
            if isinstance(datasets_json, list):
                parsed = datasets_json
            elif isinstance(datasets_json, str) and datasets_json.strip():
                parsed = json.loads(datasets_json.strip())
            else:
                parsed = None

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
</body>
</html>"""

    async with async_playwright() as p:
        browser = await launch_browser(p)
        page = await browser.new_page(
            viewport={"width": w, "height": h},
            device_scale_factor=2,
        )
        try:
            async def abort(route):
                await route.abort()
            await page.route("**/*", abort)
            await page.set_content(html)
            await page.evaluate("config => new Chart(document.getElementById('chart'), config)", chart_config)
            return await page.screenshot(type="png")
        finally:
            await browser.close()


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


async def _render_surface_via_playwright(
    title: str,
    x: list[float],
    y: list[float],
    z: list[list[float]],
    x_title: str = "X Axis",
    y_title: str = "Y Axis",
    z_title: str = "Z Axis",
    colorscale: str = "Viridis",
) -> bytes:
    """Render 3D surface plot using Playwright + vendored plotly-gl3d with Discord dark styling."""
    from playwright.async_api import async_playwright

    w, h = 900, 600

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
    font-family: Arial, sans-serif;
  }}
  #chart {{
    width: {w}px;
    height: {h}px;
  }}
</style>
</head>
<body>
<div id="chart"></div>
</body>
</html>"""

    async with async_playwright() as p:
        browser = await launch_browser(p)
        try:
            page = await browser.new_page(
                viewport={"width": w, "height": h},
                device_scale_factor=2,
            )
            await page.set_content(html)
            if not PLOTLY_JS_PATH.exists():
                raise RuntimeError("The local Plotly renderer is not installed")
            await page.add_script_tag(path=str(PLOTLY_JS_PATH.resolve()))

            plot_script = f"""async (input) => {{
                var data = [{{
                    type: 'surface',
                    x: input.x,
                    y: input.y,
                    z: input.z,
                    colorscale: input.colorscale,
                    contours: {{
                        z: {{
                            show: true,
                            usecolormap: true,
                            highlightcolor: '#ffffff',
                            project: {{ z: true }}
                        }}
                    }},
                    lighting: {{
                        ambient: 0.85,
                        diffuse: 0.8,
                        fresnel: 0.25,
                        roughness: 0.45,
                        specular: 0.35
                    }},
                    colorbar: {{
                        tickfont: {{ color: '#DBDEE1', family: 'Arial, sans-serif', size: 12 }},
                        title: {{ text: input.z_title, font: {{ color: '#F2F3F5', size: 13, family: 'Arial, sans-serif' }} }},
                        len: 0.8,
                        thickness: 18,
                        bgcolor: '{DISCORD_PANEL_BG}',
                        bordercolor: 'rgba(255, 255, 255, 0.1)'
                    }}
                }}];

                var layout = {{
                    title: {{
                        text: input.title,
                        font: {{ color: '#F2F3F5', size: 22, family: 'Arial, sans-serif' }},
                        pad: {{ t: 12, b: 12 }}
                    }},
                    paper_bgcolor: '{DISCORD_DARK_BG}',
                    plot_bgcolor: '{DISCORD_DARK_BG}',
                    margin: {{ l: 20, r: 20, b: 20, t: 60 }},
                    scene: {{
                        xaxis: {{
                            title: {{ text: input.x_title, font: {{ color: '#DBDEE1', size: 13, family: 'Arial, sans-serif' }} }},
                            tickfont: {{ color: '#949BA4', size: 11, family: 'Arial, sans-serif' }},
                            backgroundcolor: '{DISCORD_PANEL_BG}',
                            gridcolor: 'rgba(255, 255, 255, 0.12)',
                            zerolinecolor: 'rgba(255, 255, 255, 0.25)',
                            showbackground: true
                        }},
                        yaxis: {{
                            title: {{ text: input.y_title, font: {{ color: '#DBDEE1', size: 13, family: 'Arial, sans-serif' }} }},
                            tickfont: {{ color: '#949BA4', size: 11, family: 'Arial, sans-serif' }},
                            backgroundcolor: '{DISCORD_PANEL_BG}',
                            gridcolor: 'rgba(255, 255, 255, 0.12)',
                            zerolinecolor: 'rgba(255, 255, 255, 0.25)',
                            showbackground: true
                        }},
                        zaxis: {{
                            title: {{ text: input.z_title, font: {{ color: '#DBDEE1', size: 13, family: 'Arial, sans-serif' }} }},
                            tickfont: {{ color: '#949BA4', size: 11, family: 'Arial, sans-serif' }},
                            backgroundcolor: '{DISCORD_PANEL_BG}',
                            gridcolor: 'rgba(255, 255, 255, 0.12)',
                            zerolinecolor: 'rgba(255, 255, 255, 0.25)',
                            showbackground: true
                        }},
                        camera: {{
                            eye: {{ x: 1.5, y: -1.5, z: 1.2 }}
                        }}
                    }}
                }};

                await Plotly.newPlot('chart', data, layout, {{ staticPlot: true, responsive: false }});
                return true;
            }}"""
            await page.evaluate(plot_script, {
                "title": title, "x": x, "y": y, "z": z, "x_title": x_title,
                "y_title": y_title, "z_title": z_title, "colorscale": colorscale,
            })
            await page.wait_for_timeout(300)
            png_bytes = await page.screenshot(type="png")
            return png_bytes
        finally:
            await browser.close()


async def render_chart(
    chart_type: Literal["bar", "line", "pie", "doughnut", "radar", "surface"],
    title: str,
    labels: list[str] | None = None,
    data: list[float] | None = None,
    series_label: str = "Value",
    datasets_json: str = "",
) -> str:
    """
    Plot and attach a high-DPI dark-mode chart (2D or 3D surface) to your Discord reply.

    Supported chart types:
    - 'bar': Categorical comparisons with rounded bar corners.
    - 'line': Multi-point trend lines with smooth curves and area fill.
    - 'pie' / 'doughnut': Proportional circular distribution charts.
    - 'radar': Multi-axis spider chart comparing multivariate data.
    - 'surface': 3D surface plot with Discord dark-theme styling, realistic lighting, and contours.

    3D Surface inputs:
    - Mathematical equation in 'datasets_json' or 'series_label' (e.g. 'sin(sqrt(x^2 + y^2))', 'x^2 - y^2', 'peaks', 'sombrero', 'saddle').
    - 2D grid matrix of Z numbers in 'datasets_json' (e.g. '[[1, 2], [3, 4]]').
    - Optional JSON object: '{"z": [[...]], "x": [...], "y": [...], "colorscale": "Viridis"}'.

    Args:
        chart_type: The type of chart: 'bar', 'line', 'pie', 'doughnut', 'radar', or 'surface'.
        title: Title shown at the top of the chart.
        labels: Category labels for the X-axis (required for 2D charts, optional for surface).
        data: Numeric data points for a single series.
        series_label: Name for the data series or formula name.
        datasets_json: Optional JSON string for multiple series, 2D surface matrix, or formula.
    """
    cleaned_type = chart_type.strip().lower()
    if cleaned_type not in ("bar", "line", "pie", "doughnut", "radar", "surface", "surface3d", "3d_surface"):
        return f"Error: Unsupported chart type '{chart_type}'. Choose from 'bar', 'line', 'pie', 'doughnut', 'radar', 'surface'."

    # 3D Surface branch
    if cleaned_type in ("surface", "surface3d", "3d_surface"):
        cleaned_type = "surface"
        try:
            x, y, z, x_title, y_title, z_title, colorscale = _build_surface_config(
                title=title, labels=labels, data=data, series_label=series_label,
                datasets_json=datasets_json,
            )
        except (TypeError, ValueError, ArithmeticError) as exc:
            return f"Error: invalid surface formula or grid: {exc}"
        try:
            png_bytes = await _render_surface_via_playwright(
                title=title,
                x=x,
                y=y,
                z=z,
                x_title=x_title,
                y_title=y_title,
                z_title=z_title,
                colorscale=colorscale,
            )
            slug = re.sub(r"[^a-z0-9]+", "_", title.lower()).strip("_")[:30] or "surface"
            filename = f"{slug}_surface.png"
            hold_image(filename, png_bytes, f"3D Surface: {title}")
            log.info(f"Rendered 3D surface chart '{title}' ({len(png_bytes) // 1024}KB)")
            return f"[Chart '{title}' (surface) rendered and attached to reply]"
        except Exception as exc:
            log.error(f"Failed to render 3D surface chart '{title}': {exc}", exc_info=True)
            return f"Error creating 3D surface chart: {exc}"

    # 2D Charts branch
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
        if not is_external_chart_fallback_enabled():
            return f"Error rendering chart locally: {exc}"
        log.warning(f"Local Playwright chart rendering failed: {exc}; using enabled QuickChart fallback.")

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
