"""
Tests for sandbox_load_discord_file tool.
"""
from __future__ import annotations

import os
from unittest.mock import AsyncMock, MagicMock, patch

import discord
import pytest

os.environ.setdefault("DISCORD_TOKEN", "x")
os.environ.setdefault("ADMIN_USER_ID", "1")

from bananabot.tools.discord_context import bind
from bananabot.tools.sandbox_tools import sandbox_load_discord_file


@pytest.mark.asyncio
async def test_sandbox_load_discord_file_no_context():
    res = await sandbox_load_discord_file("data.csv")
    assert "Error: no active Discord channel found" in res


@pytest.mark.asyncio
async def test_sandbox_load_discord_file_empty_filename():
    channel_mock = MagicMock()
    with bind(bot=None, channel=channel_mock):
        res = await sandbox_load_discord_file("   ")
        assert "Error: no filename provided" in res


@pytest.mark.asyncio
async def test_sandbox_load_discord_file_from_target_message():
    att = MagicMock(spec=discord.Attachment)
    att.filename = "dataset.csv"
    att.size = 12500

    target_msg = MagicMock(spec=discord.Message)
    target_msg.attachments = [att]

    channel_mock = MagicMock()
    channel_mock.fetch_message = AsyncMock(return_value=target_msg)

    fake_bytes = b"id,val\n1,100\n2,200\n"

    with bind(bot=None, channel=channel_mock, anchor_message_id=999), \
         patch("bananabot.attachments.download_attachment_bytes", new_callable=AsyncMock) as mock_dl, \
         patch("bananabot.tools.sandbox_tools.sandbox_client.upload_file", new_callable=AsyncMock) as mock_upload:

        mock_dl.return_value = fake_bytes
        mock_upload.return_value = {"status": "ok", "bytes_written": len(fake_bytes)}

        res = await sandbox_load_discord_file("dataset.csv", workspace="analysis")

        assert "[File 'dataset.csv'" in res
        assert "loaded successfully into sandbox workspace 'analysis' at 'dataset.csv'" in res
        mock_dl.assert_called_once_with(att, raise_errors=True)
        mock_upload.assert_called_once_with(path="dataset.csv", data=fake_bytes, workspace="analysis")


@pytest.mark.asyncio
async def test_sandbox_load_discord_file_from_channel_history_with_destination():
    att1 = MagicMock(spec=discord.Attachment)
    att1.filename = "report.pdf"

    att2 = MagicMock(spec=discord.Attachment)
    att2.filename = "my_model.py"

    msg1 = MagicMock(spec=discord.Message)
    msg1.attachments = [att1]

    msg2 = MagicMock(spec=discord.Message)
    msg2.attachments = [att2]

    async def fake_history(limit=50):
        yield msg1
        yield msg2

    channel_mock = MagicMock()
    channel_mock.history = fake_history

    fake_py_code = b"import sys\nprint(sys.version)\n"

    with bind(bot=None, channel=channel_mock), \
         patch("bananabot.attachments.download_attachment_bytes", new_callable=AsyncMock) as mock_dl, \
         patch("bananabot.tools.sandbox_tools.sandbox_client.upload_file", new_callable=AsyncMock) as mock_upload:

        mock_dl.return_value = fake_py_code
        mock_upload.return_value = {"status": "ok"}

        # Fuzzy match without extension
        res = await sandbox_load_discord_file("my_model", destination_path="scripts/runner.py", workspace="ml")

        assert "my_model.py" in res
        assert "loaded successfully into sandbox workspace 'ml' at 'scripts/runner.py'" in res
        mock_dl.assert_called_once_with(att2, raise_errors=True)
        mock_upload.assert_called_once_with(path="scripts/runner.py", data=fake_py_code, workspace="ml")


@pytest.mark.asyncio
async def test_sandbox_load_discord_file_not_found():
    att = MagicMock(spec=discord.Attachment)
    att.filename = "photo.jpg"

    msg = MagicMock(spec=discord.Message)
    msg.attachments = [att]

    async def fake_history(limit=50):
        yield msg

    channel_mock = MagicMock()
    channel_mock.history = fake_history

    with bind(bot=None, channel=channel_mock):
        res = await sandbox_load_discord_file("missing_archive.zip")
        assert "Error: no attachment matching 'missing_archive.zip' found" in res
        assert "'photo.jpg'" in res


@pytest.mark.parametrize("reason", [
    "The file International.zip is 110000 KB, over the 102400 KB limit",
    "Discord download returned HTTP 403 (Forbidden)",
    "Discord attachment download timed out",
])
async def test_import_preserves_download_failure_without_uploading(reason):
    from bananabot.attachments import AttachmentError

    att = MagicMock(spec=discord.Attachment)
    att.filename = "International.zip"
    message = MagicMock(attachments=[att])
    channel = MagicMock(fetch_message=AsyncMock(return_value=message))
    with bind(bot=None, channel=channel, anchor_message_id=999), \
         patch("bananabot.attachments.download_attachment_bytes", side_effect=AttachmentError(reason)), \
         patch("bananabot.tools.sandbox_tools.sandbox_client.upload_file", new_callable=AsyncMock) as upload:
        result = await sandbox_load_discord_file("International.zip")

    assert reason in result
    assert "No file was uploaded" in result
    upload.assert_not_awaited()
