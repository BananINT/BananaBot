"""
google_drive.py — publicly shared Google Drive links, read without an account.

A shared folder's own page is an app: read as HTML it gives the names of the
first 50 entries and no way to open any. The view Drive offers for embedding
lists every entry with its link, and needs no sign-in either.
"""
from __future__ import annotations

import asyncio
import html
import re
from typing import Awaitable, Callable, NamedTuple

_FOLDER = re.compile(
    r"^https?://drive\.google\.com/(?:drive/(?:u/\d+/|mobile/)*folders/|(?:embedded)?folderview\?(?:[^#]*&)?id=)([\w-]{10,})",
    re.IGNORECASE,
)
_FILE = re.compile(
    r"^https?://(?:drive|docs)\.google\.com/(?:file/(?:u/\d+/)?d/|(?:open|uc)\?(?:[^#]*&)?id=)([\w-]{10,})",
    re.IGNORECASE,
)
_VIEW = "https://drive.google.com/embeddedfolderview?id="
_TITLE = re.compile(r"<title>([^<]*)</title>", re.IGNORECASE)
_ENTRY = re.compile(
    r'<div class="flip-entry" id="entry-.*?href="([^"]+)".*?class="flip-entry-title">([^<]*)<', re.DOTALL
)

# Subfolders are opened along with the folder, a few at a time, for as long as
# leaves a web tool time to answer; the rest are listed by their link.
_PARALLEL = 8
_SUBFOLDER_SECONDS = 15.0


class Entry(NamedTuple):
    name: str
    url: str

    @property
    def is_folder(self) -> bool:
        return "/folders/" in self.url


class Folder(NamedTuple):
    name: str
    entries: list[Entry]


# Reads one URL; None when it isn't there, or not for everyone.
Fetch = Callable[[str], Awaitable[str | None]]


def folder_id(url: str) -> str | None:
    found = _FOLDER.match(url or "")
    return found.group(1) if found else None


def direct_url(url: str) -> str:
    """The address of the file itself for a Drive file link; any other as it is."""
    found = _FILE.match(url or "")
    if not found:
        return url
    return f"https://drive.usercontent.google.com/download?id={found.group(1)}&export=download&confirm=t"


def parse_folder(page: str) -> Folder:
    title = _TITLE.search(page)
    return Folder(
        html.unescape(title.group(1)).strip() if title else "Google Drive",
        [
            Entry(html.unescape(name).strip(), html.unescape(url).split("?usp=")[0])
            for url, name in _ENTRY.findall(page)
        ],
    )


async def _open(fetch: Fetch, wanted: str) -> Folder | None:
    page = await fetch(_VIEW + wanted)
    return parse_folder(page) if page and "flip-entries" in page else None


def _lines(entries: list[Entry]) -> list[str]:
    return [f"- {e.name}{'/' if e.is_folder else ''} {e.url}" for e in entries]


async def list_folder(wanted: str, fetch: Fetch) -> tuple[str, str] | str | None:
    """`(name, listing)` of a shared folder and the folders directly in it, as
    markdown with a section per folder. None when it isn't there for everyone,
    or what went wrong when Drive answered with something else than a listing:
    that says nothing about who may open the folder."""
    page = await fetch(_VIEW + wanted)
    if page is None:
        return None
    if "flip-entries" not in page:
        if "accounts.google.com" in page and "signin" in page.lower():
            return None
        return "Google Drive answered, but not with a list of files this tool can read. The folder may well be public."
    root = parse_folder(page)
    gate = asyncio.Semaphore(_PARALLEL)
    opened: dict[str, Folder] = {}

    async def look_into(entry: Entry) -> None:
        async with gate:
            if (inside := await _open(fetch, folder_id(entry.url) or "")) is not None:
                opened[entry.url] = inside

    folders = [e for e in root.entries if e.is_folder]
    if folders:
        tasks = [asyncio.ensure_future(look_into(e)) for e in folders]
        try:
            await asyncio.wait(tasks, timeout=_SUBFOLDER_SECONDS)
        finally:
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)

    top = [e for e in root.entries if e.url not in opened]
    lines = [f"# {root.name}", *_lines(top)]
    if not root.entries:
        lines.append("(empty)")
    for entry in folders:
        if (inside := opened.get(entry.url)) is not None:
            lines += ["", f"## {entry.name}/", *(_lines(inside.entries) or ["(empty)"])]
    return root.name, "\n".join(lines)
