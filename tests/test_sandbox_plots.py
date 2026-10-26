"""
Tests for Sandbox Plot Auto-Attachment in sandbox_run_bash.
"""
from __future__ import annotations

import os
from unittest.mock import AsyncMock, patch

import pytest

os.environ.setdefault("DISCORD_TOKEN", "x")
os.environ.setdefault("ADMIN_USER_ID", "1")

from bananabot.tools.sandbox_tools import sandbox_run_bash, start_collecting, take_pending


@pytest.fixture(autouse=True)
def sandbox_collector():
    start_collecting()
    yield
    take_pending()


@pytest.mark.asyncio
async def test_sandbox_run_bash_auto_attaches_new_plot():
    pre_entries = {
        "entries": [
            {"name": "script.py", "path": "script.py", "type": "file", "size": 120},
        ]
    }
    post_entries = {
        "entries": [
            {"name": "script.py", "path": "script.py", "type": "file", "size": 120},
            {"name": "chart.png", "path": "chart.png", "type": "file", "size": 45000},
        ]
    }
    fake_png_data = b"\x89PNG\r\n\x1a\nplotdata"

    with patch("bananabot.sandbox_client.sandbox_client.list_files", side_effect=[pre_entries, post_entries]), \
         patch("bananabot.sandbox_client.sandbox_client.execute", new_callable=AsyncMock) as mock_exec, \
         patch("bananabot.sandbox_client.sandbox_client.download_file", new_callable=AsyncMock) as mock_dl:

        mock_exec.return_value = {
            "exit_code": 0,
            "stdout": "Plot saved to chart.png",
            "stderr": "",
            "duration": 0.8,
            "timed_out": False,
        }
        mock_dl.return_value = fake_png_data

        output = await sandbox_run_bash("python3 script.py", workspace="test-ws")

        assert "Auto-attached plot(s): `chart.png`" in output
        assert mock_dl.called
        mock_dl.assert_called_once_with(path="chart.png", workspace="test-ws")

        pending = take_pending()
        assert len(pending) == 1
        assert pending[0].filename == "chart.png"
        assert pending[0].data == fake_png_data
        assert pending[0].workspace == "test-ws"


@pytest.mark.asyncio
async def test_sandbox_run_bash_no_plots_attached_when_no_images():
    entries = {
        "entries": [
            {"name": "output.txt", "path": "output.txt", "type": "file", "size": 50},
        ]
    }

    with patch("bananabot.sandbox_client.sandbox_client.list_files", side_effect=[entries, entries]), \
         patch("bananabot.sandbox_client.sandbox_client.execute", new_callable=AsyncMock) as mock_exec:

        mock_exec.return_value = {
            "exit_code": 0,
            "stdout": "Done",
            "stderr": "",
            "duration": 0.2,
            "timed_out": False,
        }

        output = await sandbox_run_bash("echo hi")
        assert "Auto-attached" not in output
        assert take_pending() == []
