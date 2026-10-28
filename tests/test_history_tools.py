"""
Tests for tools/history_tools.py — on-demand attachment retrieval from channel history.
"""
from __future__ import annotations

import os
from unittest.mock import patch

import discord
import pytest

os.environ.setdefault("DISCORD_TOKEN", "x")
os.environ.setdefault("ADMIN_USER_ID", "1")

from bananabot.engines.payloads import describe_tool
from bananabot.tools.discord_context import bind
from bananabot.tools.history_tools import (
    read_attachment,
    read_file,
    recall_attachment,
    recall_history,
    reload_file,
    reload_image,
    start_collecting,
    take_pending,
)


class FakeAuthor:
    def __init__(self, id: int, name: str) -> None:
        self.id = id
        self.display_name = name


class FakeAttachment:
    def __init__(self, filename: str, *, content_type: str | None = None) -> None:
        self.filename = filename
        self.content_type = content_type
        self.size = 100
        self.url = f"https://cdn.example/{filename}"


class FakeMessage:
    def __init__(self, id: int, author: FakeAuthor, content: str, attachments: list[FakeAttachment] | None = None) -> None:
        self.id = id
        self.author = author
        self.content = content
        self.attachments = attachments or []


class FakeChannel:
    def __init__(self, messages: list[FakeMessage]) -> None:
        self.messages = messages
        self.name = "general"

    def history(self, limit: int = 200, before: discord.Object | None = None):
        async def gen():
            msgs = self.messages
            if before is not None:
                msgs = [m for m in msgs if m.id < before.id]
            for m in reversed(msgs[-limit:]):
                yield m
        return gen()


async def test_recall_attachment_text_file():
    txt_att = FakeAttachment("Questionnaire_wattmeter_softmeter.txt", content_type="text/plain")
    msg = FakeMessage(1, FakeAuthor(1, "Griss"), "voici le questionnaire", [txt_att])
    channel = FakeChannel([msg])

    sample_content = b"Question 1: What is a wattmeter?\nQuestion 2: What is a softmeter?"
    with bind(bot=None, channel=channel):
        with patch("bananabot.attachments.download_attachment_bytes", return_value=sample_content):
            result = await recall_attachment("Questionnaire_wattmeter_softmeter.txt")

    assert '<FILE name="Questionnaire_wattmeter_softmeter.txt">' in result
    assert "Question 1: What is a wattmeter?" in result
    assert "</FILE>" in result


@pytest.mark.parametrize("filename", ["International.zip", "report.pdf"])
async def test_recall_attachment_exposes_download_failure(filename):
    from bananabot.attachments import AttachmentError

    channel = FakeChannel([
        FakeMessage(1, FakeAuthor(1, "User"), "", [FakeAttachment(filename)])
    ])
    with bind(bot=None, channel=channel), patch(
        "bananabot.attachments.download_attachment_bytes",
        side_effect=AttachmentError("Discord download returned HTTP 403 (Forbidden)"),
    ):
        result = await recall_attachment(filename)

    assert filename in result
    assert "HTTP 403" in result


async def test_recall_attachment_case_insensitive_and_stem():
    txt_att = FakeAttachment("Questionnaire_wattmeter_softmeter.txt", content_type="text/plain")
    msg = FakeMessage(1, FakeAuthor(1, "Griss"), "voici le questionnaire", [txt_att])
    channel = FakeChannel([msg])

    sample_content = b"Content of questionnaire"
    with bind(bot=None, channel=channel):
        with patch("bananabot.attachments.download_attachment_bytes", return_value=sample_content):
            # Test without extension and lowercase
            result = await recall_attachment("questionnaire_wattmeter_softmeter")

    assert '<FILE name="Questionnaire_wattmeter_softmeter.txt">' in result
    assert "Content of questionnaire" in result


async def test_recall_attachment_pdf():
    pdf_att = FakeAttachment("exam.pdf", content_type="application/pdf")
    msg = FakeMessage(1, FakeAuthor(1, "Prof"), "slides", [pdf_att])
    channel = FakeChannel([msg])

    with bind(bot=None, channel=channel):
        with patch("bananabot.attachments.download_attachment_bytes", return_value=b"%PDF-1.4..."):
            with patch("bananabot.attachments._pdf_text", return_value="Extracted PDF exam questions"):
                result = await recall_attachment("exam.pdf")

    assert '<FILE name="exam.pdf">' in result
    assert "Extracted PDF exam questions" in result


async def test_recall_attachment_image():
    start_collecting()
    img_att = FakeAttachment("diagram.png", content_type="image/png")
    msg = FakeMessage(1, FakeAuthor(1, "Alice"), "look at this chart", [img_att])
    channel = FakeChannel([msg])

    fake_b64 = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg=="
    with bind(bot=None, channel=channel):
        with patch("bananabot.attachments.download_image_as_base64", return_value=fake_b64):
            # 1. Vision capable (default): attaches directly without OCR
            result = await recall_attachment("diagram.png")

    assert result == "[Image 'diagram.png' retrieved and attached]"
    assert "is back in view" not in result
    assert "just above" not in result

    pending = take_pending()
    assert len(pending) == 1
    assert pending[0].name == "diagram.png"
    assert pending[0].data == fake_b64


async def test_recall_attachment_image_text_only_fallback():
    start_collecting()
    img_att = FakeAttachment("diagram.png", content_type="image/png")
    msg = FakeMessage(1, FakeAuthor(1, "Alice"), "look at this chart", [img_att])
    channel = FakeChannel([msg])

    fake_b64 = "abc"
    with bind(bot=None, channel=channel):
        with patch("bananabot.attachments.download_image_as_base64", return_value=fake_b64):
            with patch("bananabot.attachments.download_attachment_bytes", return_value=b"pngbytes"):
                with patch("bananabot.attachments._ocr_text", return_value="Chart Title: CPU Usage"):
                    with patch("bananabot.model_state.model_supports_vision", return_value=False):
                        result = await recall_attachment("diagram.png")

    assert '<IMAGE_TEXT name="diagram.png">' in result
    assert "Chart Title: CPU Usage" in result


async def test_recall_attachment_image_no_ocr():
    start_collecting()
    img_att = FakeAttachment("photo.jpg", content_type="image/jpeg")
    msg = FakeMessage(1, FakeAuthor(1, "Alice"), "look at photo", [img_att])
    channel = FakeChannel([msg])

    fake_b64 = "abc"
    with bind(bot=None, channel=channel):
        with patch("bananabot.attachments.download_image_as_base64", return_value=fake_b64):
            with patch("bananabot.attachments.download_attachment_bytes", return_value=b"bytes"):
                with patch("bananabot.attachments._ocr_text", return_value=""):
                    result = await recall_attachment("photo.jpg")

    assert result == "[Image 'photo.jpg' retrieved and attached]"
    assert "just above" not in result


async def test_recall_attachment_pagination():
    long_text = ("line " * 200).encode("utf-8")  # ~1000 chars
    txt_att = FakeAttachment("log.txt", content_type="text/plain")
    msg = FakeMessage(1, FakeAuthor(1, "Bob"), "here is log", [txt_att])
    channel = FakeChannel([msg])

    with bind(bot=None, channel=channel):
        with patch("bananabot.attachments.download_attachment_bytes", return_value=long_text):
            result = await recall_attachment("log.txt", offset=10, max_chars=100)

    assert "File truncated" in result
    assert "offset=110" in result


async def test_recall_attachment_missing_file_suggests_recent():
    att1 = FakeAttachment("report.pdf")
    att2 = FakeAttachment("photo.jpg")
    msg = FakeMessage(1, FakeAuthor(1, "Charlie"), "files", [att1, att2])
    channel = FakeChannel([msg])

    with bind(bot=None, channel=channel):
        result = await recall_attachment("nonexistent.txt")

    assert "Error: no attachment matching 'nonexistent.txt' found" in result
    assert "'report.pdf'" in result
    assert "'photo.jpg'" in result


def test_aliases_match():
    assert reload_image is recall_attachment
    assert read_file is recall_attachment
    assert reload_file is recall_attachment
    assert read_attachment is recall_attachment


def test_schema_generation():
    schema = describe_tool(recall_attachment)
    assert schema.name == "recall_attachment"
    assert schema.parameters["required"] == ["filename"]
    assert "offset" in schema.parameters["properties"]
    assert "max_chars" in schema.parameters["properties"]
    assert "Args:" not in schema.description


def test_normalize_name_edge_cases():
    from bananabot.tools.history_tools import _normalize_name

    assert _normalize_name("FILE ") == ""
    assert _normalize_name("IMAGE ") == ""
    assert _normalize_name("<FILE >") == ""
    assert _normalize_name("FILE document.pdf") == "document.pdf"
    assert _normalize_name("IMAGE picture.png") == "picture.png"
    assert _normalize_name('name="test.txt"') == "test.txt"
    assert _normalize_name("") == ""
    assert _normalize_name(None) == ""


async def test_recall_history_negative_ordinals():
    messages = [
        FakeMessage(10, FakeAuthor(1, "Alice"), "First older message"),
        FakeMessage(20, FakeAuthor(2, "Bob"), "Second older message", [FakeAttachment("chart.png", content_type="image/png")]),
        FakeMessage(30, FakeAuthor(3, "Charlie"), "Third older message", [FakeAttachment("data.pdf", content_type="application/pdf")]),
        FakeMessage(40, FakeAuthor(4, "Dave"), "Current window start"),
    ]
    channel = FakeChannel(messages)

    # Ambient window starts at message 40, so anchor is message 40
    with bind(bot=None, channel=channel, anchor_message_id=40):
        res = await recall_history(limit=3)

    assert "<OLDER_HISTORY" in res
    assert "<M -3 Alice>First older message</M>" in res
    assert '<M -2 Bob>Second older message <IMAGE name="chart.png"></IMAGE></M>' in res
    assert '<M -1 Charlie>Third older message <FILE name="data.pdf"></FILE></M>' in res
    assert "</OLDER_HISTORY>" in res


async def test_recall_history_advances_anchor_across_tool_tasks():
    channel = FakeChannel([
        FakeMessage(i, FakeAuthor(1, "User"), f"message {i}") for i in range(1, 11)
    ])
    with bind(bot=None, channel=channel, anchor_message_id=11):
        first = await recall_history(limit=3)
        second = await recall_history(limit=3)
    assert "message 10" in first and "message 8" in first
    assert "message 7" in second and "message 5" in second


async def test_recall_history_outside_context():
    res = await recall_history()
    assert "Error: no channel" in res
