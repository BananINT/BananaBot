"""Small, shared SSRF guard for tools which fetch user-controlled URLs."""
from __future__ import annotations

import asyncio
import inspect
import ipaddress
import socket
from urllib.parse import urljoin, urlparse

import aiohttp


class UnsafeURL(ValueError):
    pass


def _is_public(address: str) -> bool:
    ip = ipaddress.ip_address(address)
    return not (
        ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_multicast
        or ip.is_reserved or ip.is_unspecified or getattr(ip, "is_site_local", False)
    )


async def validate_public_url(url: str) -> str:
    parsed = urlparse(url)
    if parsed.scheme not in {"http", "https"} or not parsed.hostname:
        raise UnsafeURL("URL must be an absolute http(s) URL")
    if parsed.username or parsed.password:
        raise UnsafeURL("URLs with credentials are not allowed")
    try:
        literal = ipaddress.ip_address(parsed.hostname)
    except ValueError:
        literal = None
    if literal is not None:
        if not _is_public(str(literal)):
            raise UnsafeURL("private, loopback, or otherwise unsafe network addresses are not allowed")
        return url
    try:
        infos = await asyncio.wait_for(asyncio.get_running_loop().run_in_executor(
            None, socket.getaddrinfo, parsed.hostname, parsed.port or 443, 0, socket.SOCK_STREAM
        ), timeout=3.0)
    except (asyncio.TimeoutError, socket.gaierror) as exc:
        raise UnsafeURL("host could not be resolved") from exc
    addresses = {item[4][0] for item in infos}
    if not addresses or any(not _is_public(address) for address in addresses):
        raise UnsafeURL("private, loopback, or otherwise unsafe network addresses are not allowed")
    return url


async def get_public(
    session: aiohttp.ClientSession, url: str, *, max_redirects: int = 5, proxy: str | None = None,
) -> aiohttp.ClientResponse:
    """Fetch a public URL, validating every DNS lookup and redirect hop.

    The caller owns and closes the returned response. Redirects are followed
    manually so aiohttp cannot connect to an internal destination first.
    `proxy` is an HTTP proxy for aiohttp to use per request (outbound_proxy).
    """
    current = await validate_public_url(url)
    extra = {"proxy": proxy} if proxy else {}
    for _ in range(max_redirects + 1):
        req = session.get(current, allow_redirects=False, **extra)
        if inspect.isawaitable(req):
            response = await req
        elif hasattr(req, "__aenter__"):
            response = await req.__aenter__()
        else:
            response = req
        if response.status not in {301, 302, 303, 307, 308}:
            return response
        location = response.headers.get("Location")
        if hasattr(response, "release"):
            rel = response.release()
            if inspect.isawaitable(rel):
                await rel
        if not location:
            raise UnsafeURL("redirect response had no destination")
        current = await validate_public_url(urljoin(current, location))
    raise UnsafeURL("too many redirects")
