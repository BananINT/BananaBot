"""
Tests for Sandbox Plot Auto-Attachment in Bash.
"""
from __future__ import annotations

from unittest.mock import AsyncMock, patch

import pytest


from bananabot.tools.sandbox_tools import Bash, start_collecting, take_pending


@pytest.fixture(autouse=True)
def sandbox_collector():
    start_collecting()
    yield
    take_pending()


@pytest.mark.asyncio
async def test_bash_auto_attaches_new_plot():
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

        output = await Bash("python3 script.py")

        assert "Auto-attached plot(s): `chart.png`" in output
        assert mock_dl.called
        mock_dl.assert_called_once_with(path="chart.png", workspace="default")

        pending = take_pending()
        assert len(pending) == 1
        assert pending[0].filename == "chart.png"
        assert pending[0].data == fake_png_data
        assert pending[0].workspace == "default"


@pytest.mark.asyncio
async def test_bash_no_plots_attached_when_no_images():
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

        output = await Bash("echo hi")
        assert "Auto-attached" not in output
        assert take_pending() == []


@pytest.mark.asyncio
async def test_a_host_nobody_approved_is_said_with_what_works_without_approval():
    """`curl -s` prints nothing about it and the command can still exit 0."""
    async def execute(on_auth_request, **_):
        for host in ("drive.google.com", "drive.google.com"):
            assert await on_auth_request("a1", host) is False  # no chat bound: nobody to ask
        return {"exit_code": 0, "stdout": "", "stderr": "", "duration": 60.0}

    with patch("bananabot.tools.sandbox_tools.sandbox_client") as client:
        client.list_files = AsyncMock(return_value={"entries": []})
        client.execute = execute
        output = await Bash("curl -sL https://drive.google.com/uc?id=1 -o logo.png")
        assert output.count("drive.google.com") == 1
        assert "Not approved" in output and "attach_images" in output

        client.execute = AsyncMock(return_value={"exit_code": 0, "stdout": "ok", "stderr": "", "duration": 0.1})
        assert "Not approved" not in await Bash("echo ok")
