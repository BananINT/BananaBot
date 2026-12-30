"""
outbound_proxy.py — send the bot's own web traffic through rotating proxies.

Fetching a page, watching a video or searching DuckDuckGo directly hands the
host's IP address to whatever site a chat message pointed at. With proxies
configured (admin panel → Tools → Outbound proxies), each of those requests
goes out through one picked at random, so no single site sees the same
address every time — and none sees the host's.

Covers what the bot itself fetches on a model's behalf: WebFetch
(direct and rendered in the browser worker), the DuckDuckGo search fallback,
the remote reader fallback and watch_video. It does not cover SearXNG's own
egress (configure `outgoing.proxies` in data/searxng/settings.yml), the
sandbox, Discord itself, or model providers.

Persisted in data/config.json; an empty list means direct connections, which
is the default. http://, https://, socks5:// and socks5h:// URLs are
accepted, with credentials if the proxy needs them.
"""
from __future__ import annotations

import random
from typing import Any
from urllib.parse import urlparse

import aiohttp

from bananabot.log import get_logger
from bananabot.settings.persisted_state import load_dict, save_dict

log = get_logger(__name__)

_KEY = "outbound_proxies"
_SCHEMES = {"http", "https", "socks4", "socks5", "socks5h"}
MAX_PROXIES = 50


_MASK = ":***@"


def proxies() -> list[str]:
    stored = load_dict(_KEY)
    urls = stored.get("urls") if isinstance(stored, dict) else None
    return [u for u in urls if isinstance(u, str) and u] if isinstance(urls, list) else []


def _parse(text: str) -> tuple[list[str], list[str]]:
    urls: list[str] = []
    bad: list[str] = []
    for raw in text.replace(",", "\n").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        parsed = urlparse(line)
        if parsed.scheme.lower() not in _SCHEMES or not parsed.hostname or not parsed.port:
            bad.append(line)
        elif line not in urls:
            urls.append(line)
    return urls, bad


def set_proxies(text: str) -> str:
    """Replace the list from one-per-line text. Returns an error, or "" on success.
    A line as `shown_proxies` gives it (its password masked) keeps the stored URL."""
    stored = {_redact(u): u for u in proxies()}
    lines = [stored.get(line.strip(), line.strip()) for line in (text or "").replace(",", "\n").splitlines()]
    if any(_MASK in line for line in lines):
        return "A line has a masked password (***) that matches no saved proxy; type the real password."
    urls, bad = _parse("\n".join(lines))
    if bad:
        shown = ", ".join(_redact(b) for b in bad[:3])
        return (
            f"Not a proxy URL: {shown}. Use scheme://host:port, e.g. "
            "socks5://10.0.0.2:1080 or http://user:pass@proxy.example:8080."
        )
    if len(urls) > MAX_PROXIES:
        return f"At most {MAX_PROXIES} proxies."
    save_dict(_KEY, {"urls": urls})
    log.info(f"Outbound proxies set ({len(urls)} configured).")
    return ""


def shown_proxies() -> list[str]:
    """The proxies for display: passwords masked."""
    return [_redact(u) for u in proxies()]


def _redact(url: str) -> str:
    parsed = urlparse(url)
    if parsed.password:
        return url.replace(f":{parsed.password}@", _MASK)
    return url


def describe() -> str:
    """One line for the admin panel."""
    urls = proxies()
    if not urls:
        return "direct (no proxy)"
    return f"{len(urls)} proxy(ies), one picked at random per request"


def pick_proxy() -> str | None:
    """A random configured proxy, or None for a direct connection."""
    urls = proxies()
    return random.choice(urls) if urls else None


def aiohttp_session(proxy: str | None = None, **kwargs: Any) -> tuple[aiohttp.ClientSession, str | None]:
    """A ClientSession routed through `proxy`, plus the `proxy=` value each
    request must pass (None when the connector already handles it).

    aiohttp speaks HTTP proxies natively, per request; SOCKS needs a
    connector (aiohttp-socks), set on the session instead.
    """
    if proxy and urlparse(proxy).scheme.lower().startswith("socks"):
        from aiohttp_socks import ProxyConnector

        return aiohttp.ClientSession(connector=ProxyConnector.from_url(proxy, rdns=True), **kwargs), None
    return aiohttp.ClientSession(**kwargs), proxy


def playwright_proxy(proxy: str | None) -> dict[str, str] | None:
    """`proxy` in the shape Playwright's new_context(proxy=…) takes."""
    if not proxy:
        return None
    parsed = urlparse(proxy)
    scheme = "socks5" if parsed.scheme.lower().startswith("socks5") else parsed.scheme.lower()
    out = {"server": f"{scheme}://{parsed.hostname}:{parsed.port}"}
    if parsed.username:
        out["username"] = parsed.username
    if parsed.password:
        out["password"] = parsed.password
    return out
