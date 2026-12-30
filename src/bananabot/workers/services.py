"""
services.py — where the bot's worker containers are.

The heavy parts run in containers of their own, so the bot's image carries
none of their weight and updating the bot never means rebuilding them:
  - ocr      PaddleOCR, for images and scanned PDFs     (docker/ocr)
  - browser  a Playwright server with Chromium          (docker/browser)
  - piper    Piper text-to-speech                       (docker/piper)
  - mcp      MCP servers started by a command           (docker/mcp)

Each address persists in data/config.json under one key and is set from
the web admin's Settings page. The defaults are the compose services;
clearing one restores its default.
"""
from __future__ import annotations

import asyncio
from dataclasses import dataclass
from urllib.parse import urlsplit

from bananabot.log import get_logger
from bananabot.settings.persisted_state import load_dict, save_dict

log = get_logger(__name__)

_KEY = "service_urls"
# A worker that isn't running should cost a beat, not a timeout.
CONNECT_TIMEOUT_SECONDS = 2.0


@dataclass(frozen=True)
class Service:
    key: str
    label: str  # shown in the admin panel
    default: str
    schemes: tuple[str, ...]


SERVICES: dict[str, Service] = {
    "ocr": Service("ocr", "OCR worker", "http://ocr:8000", ("http", "https")),
    "browser": Service("browser", "Browser worker", "ws://browser:3000/", ("ws", "wss")),
    "piper": Service("piper", "Piper worker", "http://piper:8000", ("http", "https")),
    "mcp": Service("mcp", "MCP worker", "http://mcp:8000", ("http", "https")),
}


def get_service_url(key: str) -> str:
    """The service's base URL: the admin's choice, else the default."""
    value = load_dict(_KEY).get(key)
    if isinstance(value, str) and value.strip():
        return value.strip()
    return SERVICES[key].default


def is_default(key: str) -> bool:
    return get_service_url(key) == SERVICES[key].default


def set_service_url(key: str, value: str) -> None:
    """A URL in one of the service's schemes, or "" to restore the default."""
    service = SERVICES[key]
    cleaned = value.strip()
    if cleaned and service.schemes[0].startswith("http"):
        cleaned = cleaned.rstrip("/")
    if cleaned:
        parts = urlsplit(cleaned)
        if parts.scheme not in service.schemes or not parts.hostname:
            schemes = " or ".join(f"{s}://" for s in service.schemes)
            raise ValueError(f"The {service.label} must be a {schemes} URL.")

    urls = load_dict(_KEY)
    if cleaned and cleaned != service.default:
        urls[key] = cleaned
    else:
        urls.pop(key, None)
    save_dict(_KEY, urls)
    log.info(f"🔌 {service.label} set to {cleaned or 'the default'} by admin.")


async def is_reachable(key: str) -> bool:
    """Whether something accepts connections at the service's address."""
    parts = urlsplit(get_service_url(key))
    if not parts.hostname:
        return False
    port = parts.port or (443 if parts.scheme in ("https", "wss") else 80)
    try:
        _, writer = await asyncio.wait_for(
            asyncio.open_connection(parts.hostname, port), CONNECT_TIMEOUT_SECONDS
        )
    except (OSError, asyncio.TimeoutError):
        return False
    writer.close()
    return True
