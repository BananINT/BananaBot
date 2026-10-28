"""Focused regressions for the tool trust boundaries."""
from __future__ import annotations

import os
from unittest.mock import AsyncMock, patch

import pytest

os.environ.setdefault("DISCORD_TOKEN", "x")
os.environ.setdefault("ADMIN_USER_ID", "1")

from bananabot.expressions import evaluate
from bananabot.network_safety import UnsafeURL, validate_public_url
from bananabot.tools.chart_tools import _eval_surface_formula, render_chart
from bananabot.tools.image_tools import start_collecting, take_pending


def test_expression_evaluator_rejects_python_escape() -> None:
    with pytest.raises(ValueError):
        evaluate("().__class__.__base__.__subclasses__()", {}, {})


@pytest.mark.asyncio
async def test_ssrf_guard_rejects_loopback_without_connecting() -> None:
    with pytest.raises(UnsafeURL):
        await validate_public_url("http://127.0.0.1:8000/health")


def test_invalid_surface_formula_does_not_become_a_sombrero() -> None:
    with pytest.raises(ValueError):
        _eval_surface_formula("not_a_formula")


@pytest.mark.asyncio
async def test_chart_never_uses_external_fallback_without_admin_opt_in() -> None:
    start_collecting()
    with patch("bananabot.tools.chart_tools._render_via_playwright", new=AsyncMock(side_effect=RuntimeError("missing"))), \
         patch("bananabot.tools.chart_tools._render_via_quickchart", new=AsyncMock()) as quickchart, \
         patch("bananabot.tools.chart_tools.is_external_chart_fallback_enabled", return_value=False):
        result = await render_chart("bar", "No upload", labels=["x"], data=[1])
    assert result.startswith("Error rendering chart locally:")
    quickchart.assert_not_awaited()
    assert take_pending() == []
