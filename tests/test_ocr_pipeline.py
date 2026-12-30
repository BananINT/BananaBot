"""
Tests for the OCR worker client and vision-first attachment routing.
"""
from __future__ import annotations

import io
from unittest.mock import MagicMock, patch

import httpx
import pytest

from bananabot.pipeline.attachments import _handle_image, _handle_pdf, _ocr_text, _pdf_text
from bananabot.workers.services import SERVICES, set_service_url

OCR_URL = SERVICES["ocr"].default


@pytest.fixture(autouse=True)
def _default_worker_url():
    set_service_url("ocr", "")
    yield
    set_service_url("ocr", "")


def _response(status: int, **kwargs) -> httpx.Response:
    return httpx.Response(status, request=httpx.Request("POST", f"{OCR_URL}/ocr"), **kwargs)


def test_ocr_text_posts_bytes_to_worker():
    """_ocr_text sends the raw image bytes to the worker and returns its text."""
    response = _response(200, json={"text": "Bonjour le monde\nÉléphant d'Afrique"})
    with patch("bananabot.workers.ocr_client.httpx.post", return_value=response) as post:
        result = _ocr_text(b"png-bytes")

    assert result == "Bonjour le monde\nÉléphant d'Afrique"
    assert post.call_args.args[0] == f"{OCR_URL}/ocr"
    assert post.call_args.kwargs["content"] == b"png-bytes"


def test_ocr_text_worker_down_returns_empty():
    """A worker that isn't running costs the text, never the request."""
    with patch("bananabot.workers.ocr_client.httpx.post", side_effect=httpx.ConnectError("refused")):
        assert _ocr_text(b"png-bytes") == ""


def test_ocr_text_worker_error_returns_empty():
    """A worker that rejects the image (e.g. unreadable bytes) yields ""."""
    with patch("bananabot.workers.ocr_client.httpx.post", return_value=_response(400, json={"error": "Unreadable"})):
        assert _ocr_text(b"not-an-image") == ""


def test_ocr_text_uses_the_admins_worker():
    set_service_url("ocr", "http://gpu-box:9000/")
    with patch("bananabot.workers.ocr_client.httpx.post", side_effect=httpx.ConnectError("refused")) as post:
        _ocr_text(b"png-bytes")
    assert post.call_args.args[0] == "http://gpu-box:9000/ocr"


# ── PDFs ──────────────────────────────────────────────────────────────────────

def _pdf(text: str | None) -> bytes:
    """A one-page PDF: with a text layer when `text` is given, a bare page (a "scan") otherwise."""
    from pypdf import PdfWriter
    from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject

    writer = PdfWriter()
    page = writer.add_blank_page(200, 200)
    if text:
        font = DictionaryObject({
            NameObject("/Type"): NameObject("/Font"),
            NameObject("/Subtype"): NameObject("/Type1"),
            NameObject("/BaseFont"): NameObject("/Helvetica"),
        })
        page[NameObject("/Resources")] = DictionaryObject({
            NameObject("/Font"): DictionaryObject({NameObject("/F1"): writer._add_object(font)})
        })
        stream = DecodedStreamObject()
        stream.set_data(f"BT /F1 12 Tf 20 100 Td ({text}) Tj ET".encode())
        page[NameObject("/Contents")] = writer._add_object(stream)
    buf = io.BytesIO()
    writer.write(buf)
    return buf.getvalue()


def test_pdf_text_layer_skips_ocr():
    with patch("bananabot.workers.ocr_client.transcribe_pdf") as ocr:
        assert _pdf_text(_pdf("Hello PDF")) == "Hello PDF"
    ocr.assert_not_called()


def test_scanned_pdf_falls_back_to_ocr():
    with patch("bananabot.workers.ocr_client.transcribe_pdf", return_value=["Page one", "", "Page three"]) as ocr:
        assert _pdf_text(_pdf(None), max_chars=500) == "Page one\nPage three"
    assert ocr.call_args.args[1] == 500


class _FakeStream:
    def __init__(self, lines: list[str], error: Exception | None = None):
        self.lines, self.error = lines, error

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def raise_for_status(self):
        pass

    def iter_lines(self):
        yield from self.lines
        if self.error:
            raise self.error


def test_transcribe_pdf_streams_pages_and_passes_max_chars():
    from bananabot.workers.ocr_client import transcribe_pdf

    lines = ['{"page": 1, "text": "Un"}', "", '{"page": 2, "text": ""}', '{"page": 3, "text": " Trois "}']
    with patch("bananabot.workers.ocr_client.httpx.stream", return_value=_FakeStream(lines)) as stream:
        assert transcribe_pdf(b"%PDF", max_chars=2000) == ["Un", "", "Trois"]
    assert stream.call_args.args[:2] == ("POST", f"{OCR_URL}/ocr/pdf")
    assert stream.call_args.kwargs["params"] == {"max_chars": "2000"}


def test_transcribe_pdf_keeps_pages_before_a_failure():
    from bananabot.workers.ocr_client import transcribe_pdf

    stream = _FakeStream(['{"page": 1, "text": "Un"}'], error=httpx.ReadTimeout("slow page"))
    with patch("bananabot.workers.ocr_client.httpx.stream", return_value=stream):
        assert transcribe_pdf(b"%PDF") == ["Un"]


@pytest.mark.asyncio
async def test_unreadable_scanned_pdf_says_so():
    fake_att = MagicMock()
    fake_att.filename = "scan.pdf"
    with patch("bananabot.workers.ocr_client.transcribe_pdf", return_value=[]):
        blobs = await _handle_pdf(fake_att, _pdf(None))
    assert "OCR of its pages found none" in blobs[0].text


@pytest.mark.asyncio
async def test_handle_image_vision_model_no_ocr():
    """Vision-capable models must receive ONLY the multimodal IMAGE blob, with zero OCR."""
    fake_att = MagicMock()
    fake_att.filename = "chart.png"
    raw_bytes = b"fake-png-bytes"

    with patch("bananabot.models.model_state.model_supports_vision", return_value=True):
        with patch("bananabot.pipeline.attachments._ocr_text") as mock_ocr:
            blobs = await _handle_image(fake_att, raw_bytes)
            # OCR function must NEVER be called
            mock_ocr.assert_not_called()

    assert len(blobs) == 1
    assert blobs[0].kind == "IMAGE"
    assert blobs[0].name == "chart.png"


@pytest.mark.asyncio
async def test_handle_image_text_only_model_runs_ocr():
    """Text-only models must NOT receive base64 IMAGE blobs; they receive OCR IMAGE_TEXT."""
    fake_att = MagicMock()
    fake_att.filename = "terminal.png"
    raw_bytes = b"fake-png-bytes"

    with patch("bananabot.models.model_state.model_supports_vision", return_value=False):
        with patch("bananabot.pipeline.attachments._ocr_text", return_value="System ready"):
            blobs = await _handle_image(fake_att, raw_bytes)

    assert len(blobs) == 1
    # Must NOT be IMAGE
    assert blobs[0].kind == "IMAGE_TEXT"
    assert blobs[0].name == "terminal.png"
    assert "System ready" in blobs[0].text
