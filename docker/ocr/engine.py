"""
engine.py — the PaddleOCR engine and the image handling around it.

Kept apart from server.py so the image build can bake the models by
constructing the engine (`python -c "import engine; engine.get_engine()"`)
without copying the HTTP server first: editing server.py then doesn't
invalidate the model layer, while editing the engine's options here does.
"""
from __future__ import annotations

import io
import os
import threading
from typing import Any

import numpy as np
from PIL import Image

# Prevent Paddle 3.3.x PIR/OneDNN bug on CPU and skip redundant network latency checks
os.environ.setdefault("FLAGS_use_mkldnn", "0")
os.environ.setdefault("PADDLE_PDX_ENABLE_MKLDNN_BYDEFAULT", "0")
os.environ.setdefault("PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK", "True")

_engine: Any = None
_engine_lock = threading.Lock()
# One prediction at a time: the engine isn't safe to share across threads,
# and on a CPU-only box two at once just take twice as long each.
_predict_lock = threading.Lock()
# PDFium isn't thread-safe at all, across documents included.
_pdfium_lock = threading.Lock()
# Pages render at 144 dpi: small print stays legible to the recogniser
# without a full-page bitmap the size of a poster.
PDF_RENDER_SCALE = 2.0


def is_loaded() -> bool:
    return _engine is not None


def get_engine() -> Any:
    global _engine
    if _engine is None:
        with _engine_lock:
            if _engine is None:
                from paddleocr import PaddleOCR

                # Document orientation and unwarping are for photographed
                # paper. On screenshots and memes UVDoc's dewarp crops the
                # edges, eating the first letter of a line ("onjour").
                _engine = PaddleOCR(
                    use_textline_orientation=True,
                    use_doc_orientation_classify=False,
                    use_doc_unwarping=False,
                    lang="fr",
                )
    return _engine


def preprocess_image(img: Image.Image) -> Image.Image:
    """Preprocess a PIL image for PaddleOCR.

    Screenshots and Discord images frequently contain alpha transparency (PNGs, stickers).
    This flattens alpha transparency onto a solid white background and ensures a 3-channel
    RGB image ready for deep-learning scene text detection.
    """
    if img.mode in ("RGBA", "LA") or (img.mode == "P" and "transparency" in img.info):
        alpha_img = img.convert("RGBA")
        background = Image.new("RGBA", alpha_img.size, (255, 255, 255, 255))
        composite = Image.alpha_composite(background, alpha_img)
        return composite.convert("RGB")
    return img.convert("RGB")


def extract_lines(result: Any) -> list[str]:
    """Extract recognized text lines from either PaddleOCR 3.x dicts or legacy 2.x nested tuples."""
    lines: list[str] = []
    if not result:
        return lines

    def _add_line(text: Any) -> None:
        t = str(text).strip()
        if len(t) > 1 or (len(t) == 1 and t.isalnum()):
            lines.append(t)

    def _process_node(node: Any) -> None:
        if isinstance(node, dict):
            for t in node.get("rec_texts", []):
                _add_line(t)
        elif isinstance(node, (list, tuple)):
            if (
                len(node) == 2
                and isinstance(node[1], (list, tuple))
                and len(node[1]) >= 1
                and isinstance(node[1][0], str)
            ):
                _add_line(node[1][0])
            elif len(node) == 2 and isinstance(node[1], str):
                _add_line(node[1])
            else:
                for sub in node:
                    _process_node(sub)

    _process_node(result)
    return lines


def decode(data: bytes) -> np.ndarray:
    """Image bytes to the RGB array the engine reads. Raises on anything PIL can't open."""
    with Image.open(io.BytesIO(data)) as raw_img:
        return np.array(preprocess_image(raw_img))


def transcribe(img_arr: np.ndarray) -> str:
    """Transcribe a decoded image (French + English). Blocking."""
    engine = get_engine()
    with _predict_lock:
        result = engine.predict(img_arr) if hasattr(engine, "predict") else engine.ocr(img_arr)
    return "\n".join(extract_lines(result)).strip()


def open_pdf(data: bytes) -> tuple[Any, int]:
    """The document and its page count. Raises on anything PDFium can't open."""
    import pypdfium2 as pdfium

    with _pdfium_lock:
        doc = pdfium.PdfDocument(data)
        return doc, len(doc)


def render_page(doc: Any, index: int) -> np.ndarray:
    """One page as the RGB array the engine reads."""
    with _pdfium_lock:
        page = doc[index]
        try:
            img = page.render(scale=PDF_RENDER_SCALE).to_pil()
        finally:
            page.close()
    return np.array(preprocess_image(img))


def close_pdf(doc: Any) -> None:
    with _pdfium_lock:
        doc.close()
