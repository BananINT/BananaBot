"""
ocr_client.py — client for the OCR worker (docker/ocr, see services.py).

Two jobs: an image's text, for a chat model that can't see pixels, and a
scanned PDF's text, for anything that reads PDFs — a PDF without a text
layer has nothing else to offer. Both block, so callers run them through
asyncio.to_thread.

Every failure transcribes to nothing: a missing worker costs the text of a
picture, never the request it came with.
"""
from __future__ import annotations

import json

import httpx

from bananabot.settings.config import config
from bananabot.log import get_logger
from bananabot.workers.services import CONNECT_TIMEOUT_SECONDS, get_service_url

log = get_logger(__name__)


def _timeout() -> httpx.Timeout:
    # The read timeout runs per page for a PDF, which the worker streams.
    return httpx.Timeout(config.tool_timeout_seconds, connect=CONNECT_TIMEOUT_SECONDS)


def transcribe(data: bytes) -> str:
    """An image's text (French + English); "" for every failure mode."""
    url = f"{get_service_url('ocr')}/ocr"
    try:
        resp = httpx.post(url, content=data, timeout=_timeout())
    except httpx.TransportError as exc:
        log.warning(f"OCR worker unreachable at {url} ({type(exc).__name__}: {exc})")
        return ""
    try:
        resp.raise_for_status()
        return str(resp.json().get("text", "")).strip()
    except Exception as exc:
        log.debug(f"OCR produced nothing ({type(exc).__name__}: {exc})")
        return ""


def transcribe_pdf(data: bytes, max_chars: int | None = None) -> list[str]:
    """Each page's OCR text, in order, blank pages kept as "" so numbering holds.

    `max_chars` stops once that much text is in hand: the caller can only use
    so much, and every further page costs seconds of CPU. Whatever arrived
    before a failure is still returned.
    """
    url = f"{get_service_url('ocr')}/ocr/pdf"
    params = {"max_chars": str(max_chars)} if max_chars else None
    pages: list[str] = []
    try:
        with httpx.stream("POST", url, content=data, params=params, timeout=_timeout()) as resp:
            resp.raise_for_status()
            for line in resp.iter_lines():
                if line.strip():
                    pages.append(str(json.loads(line).get("text", "")).strip())
    except httpx.TransportError as exc:
        log.warning(f"OCR worker failed on a PDF at {url} ({type(exc).__name__}: {exc})")
    except Exception as exc:
        log.debug(f"PDF OCR produced nothing more ({type(exc).__name__}: {exc})")
    return pages
