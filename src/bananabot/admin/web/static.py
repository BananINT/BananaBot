"""static.py — the two static assets, served from a path next to the package."""
from __future__ import annotations

from pathlib import Path

from aiohttp import web

_STATIC_DIR = Path(__file__).resolve().parent.parent / "static"
# Exactly these two files are served under /static/. Read from a path next to
# this module (the Docker image installs with --no-install-project, so there is
# no package-data lookup); no directory listing, no other paths.
_STATIC_FILES = {
    "/static/admin.js": ("admin.js", "text/javascript; charset=utf-8"),
    "/static/admin.css": ("admin.css", "text/css; charset=utf-8"),
}


async def static_file(request: web.Request) -> web.Response:
    name, content_type = _STATIC_FILES[request.path]
    try:
        body = (_STATIC_DIR / name).read_bytes()
    except OSError:
        raise web.HTTPNotFound()
    return web.Response(body=body, headers={"Content-Type": content_type})


ROUTES = [web.get(path, static_file) for path in _STATIC_FILES]
