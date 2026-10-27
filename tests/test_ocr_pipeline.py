"""
Tests for image OCR preprocessing, PaddleOCR parsing, and vision-first attachment routing.
"""
from __future__ import annotations

import io
from unittest.mock import MagicMock, patch

from PIL import Image, ImageDraw
import pytest

from bananabot.attachments import (
    _handle_image,
    _ocr_text,
    _preprocess_image_for_ocr,
)


def _create_test_image(dark_mode: bool = False, has_alpha: bool = False) -> Image.Image:
    mode = "RGBA" if has_alpha else "RGB"
    bg = (20, 20, 20, 255) if dark_mode else (240, 240, 240, 255)
    fg = (255, 255, 255, 255) if dark_mode else (10, 10, 10, 255)
    img = Image.new(mode, (200, 100), bg)
    draw = ImageDraw.Draw(img)
    draw.text((20, 40), "TEST OCR", fill=fg)
    return img


def test_preprocess_alpha_transparency_composited_on_white():
    """Alpha transparency should be composited onto a solid white background."""
    # Completely transparent image
    alpha_img = Image.new("RGBA", (100, 100), (0, 0, 0, 0))
    processed = _preprocess_image_for_ocr(alpha_img)
    assert processed.mode == "RGB"
    assert processed.size == (100, 100)
    # Background should now be pure white
    assert processed.getpixel((10, 10)) == (255, 255, 255)


def test_preprocess_rgb_preserved():
    """Standard RGB images should retain RGB mode and dimensions without distortion."""
    img = _create_test_image(dark_mode=False)
    processed = _preprocess_image_for_ocr(img)
    assert processed.mode == "RGB"
    assert processed.size == (200, 100)


def test_preprocess_dark_mode_preserved():
    """Dark-mode images are preserved as RGB since PaddleOCR DBNet handles dark backgrounds natively."""
    dark_img = _create_test_image(dark_mode=True)
    processed = _preprocess_image_for_ocr(dark_img)
    assert processed.mode == "RGB"
    assert processed.getpixel((5, 5)) == (20, 20, 20)


def test_ocr_text_predict_parsing():
    """_ocr_text parses dictionary output from PaddleOCR predict()."""
    mock_engine = MagicMock()
    mock_engine.predict.return_value = [
        {"rec_texts": ["Bonjour le monde", "Éléphant d'Afrique"], "rec_scores": [0.99, 0.98]}
    ]

    img = _create_test_image()
    buf = io.BytesIO()
    img.save(buf, format="PNG")

    with patch("bananabot.attachments._get_ocr_engine", return_value=mock_engine):
        result = _ocr_text(buf.getvalue())

    assert "Bonjour le monde" in result
    assert "Éléphant d'Afrique" in result


def test_ocr_text_legacy_ocr_parsing():
    """_ocr_text parses legacy nested tuple output if returned by engine."""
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

    img = _create_test_image()
    buf = io.BytesIO()
    img.save(buf, format="PNG")

    with patch("bananabot.attachments._get_ocr_engine", return_value=mock_engine):
        result = _ocr_text(buf.getvalue())

    assert result == "Texte reconnu\nDeuxième ligne"


def test_ocr_text_corrupt_bytes_returns_empty():
    """Invalid image bytes return empty string safely."""
    assert _ocr_text(b"not-an-image") == ""


@pytest.mark.asyncio
async def test_handle_image_vision_model_no_ocr():
    """Vision-capable models must receive ONLY the multimodal IMAGE blob, with zero OCR."""
    fake_att = MagicMock()
    fake_att.filename = "chart.png"
    raw_bytes = b"fake-png-bytes"

    with patch("bananabot.model_state.model_supports_vision", return_value=True):
        with patch("bananabot.attachments._ocr_text") as mock_ocr:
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

    with patch("bananabot.model_state.model_supports_vision", return_value=False):
        with patch("bananabot.attachments._ocr_text", return_value="System ready"):
            blobs = await _handle_image(fake_att, raw_bytes)

    assert len(blobs) == 1
    # Must NOT be IMAGE
    assert blobs[0].kind == "IMAGE_TEXT"
    assert blobs[0].name == "terminal.png"
    assert "System ready" in blobs[0].text
