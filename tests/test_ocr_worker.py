"""
Tests for the OCR worker (docker/ocr): image preprocessing, PaddleOCR
output parsing, and the HTTP server. Paddle and PDFium are mocked, so
these run without either installed.
"""
from __future__ import annotations

import importlib.util
import io
import json
import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

from aiohttp.test_utils import TestClient, TestServer
import numpy as np
from PIL import Image, ImageDraw
import pytest

_WORKER = Path(__file__).resolve().parents[1] / "docker" / "ocr"
sys.path.insert(0, str(_WORKER))

import engine  # noqa: E402

# Loaded under its own name: the piper worker has a server.py too.
_spec = importlib.util.spec_from_file_location("ocr_server", _WORKER / "server.py")
server = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(server)


def _create_test_image(dark_mode: bool = False, has_alpha: bool = False) -> Image.Image:
    mode = "RGBA" if has_alpha else "RGB"
    bg = (20, 20, 20, 255) if dark_mode else (240, 240, 240, 255)
    fg = (255, 255, 255, 255) if dark_mode else (10, 10, 10, 255)
    img = Image.new(mode, (200, 100), bg)
    draw = ImageDraw.Draw(img)
    draw.text((20, 40), "TEST OCR", fill=fg)
    return img


def _png_bytes(img: Image.Image) -> bytes:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def test_preprocess_alpha_transparency_composited_on_white():
    """Alpha transparency should be composited onto a solid white background."""
    # Completely transparent image
    alpha_img = Image.new("RGBA", (100, 100), (0, 0, 0, 0))
    processed = engine.preprocess_image(alpha_img)
    assert processed.mode == "RGB"
    assert processed.size == (100, 100)
    # Background should now be pure white
    assert processed.getpixel((10, 10)) == (255, 255, 255)


def test_preprocess_rgb_preserved():
    """Standard RGB images should retain RGB mode and dimensions without distortion."""
    img = _create_test_image(dark_mode=False)
    processed = engine.preprocess_image(img)
    assert processed.mode == "RGB"
    assert processed.size == (200, 100)


def test_preprocess_dark_mode_preserved():
    """Dark-mode images are preserved as RGB since PaddleOCR DBNet handles dark backgrounds natively."""
    dark_img = _create_test_image(dark_mode=True)
    processed = engine.preprocess_image(dark_img)
    assert processed.mode == "RGB"
    assert processed.getpixel((5, 5)) == (20, 20, 20)


def test_transcribe_predict_parsing():
    """transcribe parses dictionary output from PaddleOCR predict()."""
    mock_engine = MagicMock()
    mock_engine.predict.return_value = [
        {"rec_texts": ["Bonjour le monde", "Éléphant d'Afrique"], "rec_scores": [0.99, 0.98]}
    ]

    with patch("engine.get_engine", return_value=mock_engine):
        result = engine.transcribe(engine.decode(_png_bytes(_create_test_image())))

    assert "Bonjour le monde" in result
    assert "Éléphant d'Afrique" in result


def test_transcribe_legacy_ocr_parsing():
    """transcribe parses legacy nested tuple output if returned by engine."""
    mock_engine = MagicMock()
    del mock_engine.predict  # Simulate engine without predict()
    mock_engine.ocr.return_value = [
        [
            [[0, 0]], ("Texte reconnu", 0.95),
        ],
        [
            [[0, 0]], ("Deuxième ligne", 0.92),
        ],
    ]

    with patch("engine.get_engine", return_value=mock_engine):
        result = engine.transcribe(engine.decode(_png_bytes(_create_test_image())))

    assert result == "Texte reconnu\nDeuxième ligne"


@pytest.fixture
async def client():
    async with TestClient(TestServer(server.create_app())) as c:
        yield c


async def test_server_returns_text(client):
    mock_engine = MagicMock()
    mock_engine.predict.return_value = [{"rec_texts": ["System ready"]}]

    with patch("engine.get_engine", return_value=mock_engine):
        resp = await client.post("/ocr", data=_png_bytes(_create_test_image()))

    assert resp.status == 200
    assert await resp.json() == {"text": "System ready"}


async def test_server_rejects_unreadable_bytes(client):
    with patch("engine.get_engine") as get_engine:
        resp = await client.post("/ocr", data=b"not-an-image")
        get_engine.assert_not_called()

    assert resp.status == 400


async def test_server_reports_engine_failure(client):
    with patch("engine.get_engine", side_effect=RuntimeError("model missing")):
        resp = await client.post("/ocr", data=_png_bytes(_create_test_image()))

    assert resp.status == 500


async def test_server_accepts_large_images(client):
    """No body limit of the server's own: aiohttp's default would reject over 1 MB."""
    big = _png_bytes(Image.effect_noise((1200, 1200), 64).convert("RGB"))
    assert len(big) > 1024 * 1024
    mock_engine = MagicMock()
    mock_engine.predict.return_value = []

    with patch("engine.get_engine", return_value=mock_engine):
        resp = await client.post("/ocr", data=big)

    assert resp.status == 200


async def test_health(client):
    resp = await client.get("/health")
    assert resp.status == 200
    assert (await resp.json())["status"] == "ok"


def _fake_pdf(page_texts: list[str]):
    """Patches standing in for PDFium and Paddle: page i reads page_texts[i]."""
    engine_mock = MagicMock()
    engine_mock.predict.side_effect = lambda arr: [{"rec_texts": [page_texts[int(arr[0, 0, 0])]]}]
    return (
        patch("engine.open_pdf", return_value=("doc", len(page_texts))),
        patch("engine.render_page", side_effect=lambda doc, i: np.full((4, 4, 3), i, dtype=np.uint8)),
        patch("engine.close_pdf"),
        patch("engine.get_engine", return_value=engine_mock),
    )


async def _pdf_pages(resp) -> list[dict]:
    body = await resp.text()
    return [json.loads(line) for line in body.splitlines() if line]


async def test_pdf_streams_one_line_per_page(client):
    patches = _fake_pdf(["Un", "Deux", "Trois"])
    with patches[0], patches[1], patches[2] as close_pdf, patches[3]:
        resp = await client.post("/ocr/pdf", data=b"%PDF")
        pages = await _pdf_pages(resp)

    assert resp.status == 200
    assert resp.headers["Content-Type"].startswith("application/x-ndjson")
    assert pages == [{"page": 1, "text": "Un"}, {"page": 2, "text": "Deux"}, {"page": 3, "text": "Trois"}]
    close_pdf.assert_called_once_with("doc")


async def test_pdf_stops_at_max_chars(client):
    patches = _fake_pdf(["0123456789", "0123456789", "never read"])
    with patches[0], patches[1] as render_page, patches[2], patches[3]:
        resp = await client.post("/ocr/pdf?max_chars=15", data=b"%PDF")
        pages = await _pdf_pages(resp)

    assert [p["page"] for p in pages] == [1, 2]
    assert render_page.call_count == 2


async def test_pdf_unreadable_is_400(client):
    with patch("engine.open_pdf", side_effect=Exception("Data format error")):
        resp = await client.post("/ocr/pdf", data=b"not a pdf")
    assert resp.status == 400


async def test_pdf_bad_max_chars_is_400(client):
    resp = await client.post("/ocr/pdf?max_chars=lots", data=b"%PDF")
    assert resp.status == 400
