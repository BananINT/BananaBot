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


def _att(filename: str, att_id: int) -> MagicMock:
    att = MagicMock(spec=discord.Attachment)
    att.filename = filename
    att.id = att_id
    att.size = 12500
    return att


def _channel(*messages) -> MagicMock:
    async def fake_history(limit=200):
        for msg in messages:
            yield msg

    channel = MagicMock()
    channel.history = fake_history
    return channel


def _msg(*attachments, msg_id: int = 1) -> MagicMock:
    msg = MagicMock(spec=discord.Message)
    msg.id = msg_id
    msg.attachments = list(attachments)
    msg.author = MagicMock(display_name="Alice")
    msg.created_at = None
    return msg


@pytest.mark.asyncio
async def test_sandbox_load_discord_file_no_context():
    res = await sandbox_load_discord_file("1300000000000000001")
    assert "Error: no channel" in res


@pytest.mark.asyncio
async def test_sandbox_load_discord_file_empty_id():
    with bind(bot=None, channel=_channel()):
        res = await sandbox_load_discord_file("   ")
        assert "Error: no attachment given" in res


@pytest.mark.asyncio
async def test_sandbox_load_discord_file_by_id():
    att = _att("dataset.csv", 1300000000000000001)
    fake_bytes = b"id,val\n1,100\n2,200\n"

    with bind(bot=None, channel=_channel(_msg(att))), \
         patch("bananabot.attachments.download_attachment_bytes", new_callable=AsyncMock) as mock_dl, \
         patch("bananabot.tools.sandbox_tools.sandbox_client.upload_file", new_callable=AsyncMock) as mock_upload:

        mock_dl.return_value = fake_bytes
        mock_upload.return_value = {"status": "ok", "bytes_written": len(fake_bytes)}

        res = await sandbox_load_discord_file(str(att.id), workspace="analysis")

        assert "[File 'dataset.csv'" in res
        assert "loaded successfully into sandbox workspace 'analysis' at 'dataset.csv'" in res
        mock_dl.assert_called_once_with(att, raise_errors=True)
        mock_upload.assert_called_once_with(path="dataset.csv", data=fake_bytes, workspace="analysis")


@pytest.mark.asyncio
async def test_sandbox_load_discord_file_unique_name_with_destination():
    att1 = _att("report.pdf", 1300000000000000001)
    att2 = _att("my_model.py", 1300000000000000002)
    fake_py_code = b"import sys\nprint(sys.version)\n"

    with bind(bot=None, channel=_channel(_msg(att1), _msg(att2, msg_id=2))), \
         patch("bananabot.attachments.download_attachment_bytes", new_callable=AsyncMock) as mock_dl, \
         patch("bananabot.tools.sandbox_tools.sandbox_client.upload_file", new_callable=AsyncMock) as mock_upload:

        mock_dl.return_value = fake_py_code
        mock_upload.return_value = {"status": "ok"}

        res = await sandbox_load_discord_file("my_model", destination_path="scripts/runner.py", workspace="ml")

        assert "my_model.py" in res
        assert "loaded successfully into sandbox workspace 'ml' at 'scripts/runner.py'" in res
        mock_dl.assert_called_once_with(att2, raise_errors=True)
        mock_upload.assert_called_once_with(path="scripts/runner.py", data=fake_py_code, workspace="ml")


@pytest.mark.asyncio
async def test_sandbox_load_discord_file_ambiguous_name_uploads_nothing():
    a = _att("data.csv", 1300000000000000001)
    b = _att("data.csv", 1300000000000000002)
    with bind(bot=None, channel=_channel(_msg(a), _msg(b, msg_id=2))), \
         patch("bananabot.tools.sandbox_tools.sandbox_client.upload_file", new_callable=AsyncMock) as upload:
        res = await sandbox_load_discord_file("data.csv")
    assert res.startswith("Error: 2 attachments match 'data.csv'")
    assert f"id={a.id}" in res and f"id={b.id}" in res
    upload.assert_not_awaited()


@pytest.mark.asyncio
async def test_sandbox_load_discord_file_not_found():
    att = _att("photo.jpg", 1300000000000000001)
    with bind(bot=None, channel=_channel(_msg(att))):
        res = await sandbox_load_discord_file("missing_archive.zip")
        assert "Error: no attachment matching 'missing_archive.zip'" in res
        assert f"id={att.id} photo.jpg" in res


@pytest.mark.parametrize("reason", [
    "The file International.zip is 110000 KB, over the 102400 KB limit",
    "Discord download returned HTTP 403 (Forbidden)",
    "Discord attachment download timed out",
])
async def test_import_preserves_download_failure_without_uploading(reason):
    from bananabot.attachments import AttachmentError

    att = _att("International.zip", 1300000000000000001)
    with bind(bot=None, channel=_channel(_msg(att))), \
         patch("bananabot.attachments.download_attachment_bytes", side_effect=AttachmentError(reason)), \
         patch("bananabot.tools.sandbox_tools.sandbox_client.upload_file", new_callable=AsyncMock) as upload:
        result = await sandbox_load_discord_file(str(att.id))

    assert reason in result
    assert "No file was uploaded" in result
    upload.assert_not_awaited()
