"""
Tests for image OCR preprocessing, dark-mode inversion, and vision-first attachment routing.
"""
from __future__ import annotations

import io
from unittest.mock import AsyncMock, MagicMock, patch

from PIL import Image, ImageDraw
import pytest

from bananabot.attachments import (
    _handle_image,
    _preprocess_image_for_ocr,
)
from bananabot.model_state import model_supports_vision


def _create_test_image(dark_mode: bool = False, has_alpha: bool = False) -> Image.Image:
    mode = "RGBA" if has_alpha else "RGB"
    bg = (20, 20, 20, 255) if dark_mode else (240, 240, 240, 255)
    fg = (255, 255, 255, 255) if dark_mode else (10, 10, 10, 255)
    img = Image.new(mode, (200, 100), bg)
    draw = ImageDraw.Draw(img)
    draw.text((20, 40), "TEST OCR", fill=fg)
    return img


def test_preprocess_dark_mode_inversion():
    """Dark-mode images (light text on dark background) must be inverted for Tesseract."""
    dark_img = _create_test_image(dark_mode=True)
    processed = _preprocess_image_for_ocr(dark_img)
    assert processed.mode == "L"
    # Inverted: background should now be light (> 128)
    bg_pixel = processed.getpixel((5, 5))
    assert bg_pixel > 150


def test_preprocess_light_mode_not_inverted():
    """Light-mode images should remain light background with dark text."""
    light_img = _create_test_image(dark_mode=False)
    processed = _preprocess_image_for_ocr(light_img)
    assert processed.mode == "L"
    bg_pixel = processed.getpixel((5, 5))
    assert bg_pixel > 150


def test_preprocess_handles_alpha_transparency():
    """Alpha transparency should be composited onto a solid white background."""
    alpha_img = _create_test_image(dark_mode=False, has_alpha=True)
    processed = _preprocess_image_for_ocr(alpha_img)
    assert processed.mode == "L"


def test_preprocess_upscaling():
    """Small screen-resolution images must be upscaled 2x for better character recognition."""
    small_img = Image.new("RGB", (300, 200), (255, 255, 255))
    processed = _preprocess_image_for_ocr(small_img)
    assert processed.size == (600, 400)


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
