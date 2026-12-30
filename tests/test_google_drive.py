"""Shared Google Drive folders and files, read without an account."""
from __future__ import annotations

import asyncio

import pytest

from bananabot.network import google_drive
from bananabot.network.google_drive import direct_url, folder_id, list_folder

ROOT, SUB, LOCKED = "root0000000000", "sub00000000000", "locked00000000"


def _entry(name: str, url: str) -> str:
    return (
        f'<div class="flip-entry" id="entry-x" tabindex="0" role="link"><div class="flip-entry-info">'
        f'<a href="{url}" target="_blank"><div class="flip-entry-title">{name}</div></a></div></div>'
    )


def _page(title: str, *entries: str) -> str:
    return f'<html><title>{title}</title><div class="flip-entries">{"".join(entries)}</div></html>'


PAGES = {
    ROOT: _page(
        "Logos",
        _entry("echec&amp;mint", f"https://drive.google.com/drive/folders/{SUB}"),
        _entry("private", f"https://drive.google.com/drive/folders/{LOCKED}"),
        _entry("read me.txt", "https://drive.google.com/file/d/file0000000000/view?usp=drive_web"),
    ),
    SUB: _page("echec&amp;mint", _entry("logo.png", "https://drive.google.com/file/d/logo0000000000/view?usp=drive_web")),
    LOCKED: '<html><title>Sign in</title><form action="https://accounts.google.com/v3/signin"></form></html>',
}


async def _fetch(url: str) -> str | None:
    return PAGES.get(url.split("id=")[1])


@pytest.mark.parametrize("url", [
    f"https://drive.google.com/drive/folders/{ROOT}",
    f"https://drive.google.com/drive/folders/{ROOT}?usp=sharing",
    f"https://drive.google.com/drive/u/0/folders/{ROOT}",
    f"https://drive.google.com/embeddedfolderview?id={ROOT}#list",
    f"https://drive.google.com/folderview?usp=sharing&id={ROOT}",
])
def test_folder_links(url):
    assert folder_id(url) == ROOT
    assert direct_url(url) == url


@pytest.mark.parametrize("url", [
    "https://drive.google.com/file/d/logo0000000000/view?usp=drive_web",
    "https://drive.google.com/open?id=logo0000000000",
    "https://drive.google.com/uc?export=download&id=logo0000000000",
])
def test_file_links_become_the_file(url):
    assert folder_id(url) is None
    assert direct_url(url).startswith("https://drive.usercontent.google.com/download?id=logo0000000000&")


def test_other_links_are_left_alone():
    for url in ("https://example.com/drive/folders/abcdefghijkl", "https://docs.google.com/document/d/abcdefghijkl/edit", ""):
        assert folder_id(url) is None
        assert direct_url(url) == url


async def test_a_folder_lists_its_files_and_those_one_level_down_with_links():
    name, listing = await list_folder(ROOT, _fetch)
    assert name == "Logos"
    assert "- read me.txt https://drive.google.com/file/d/file0000000000/view\n" in listing
    assert "## echec&mint/\n- logo.png https://drive.google.com/file/d/logo0000000000/view" in listing
    # One that can't be opened is still named, with its link.
    assert f"- private/ https://drive.google.com/drive/folders/{LOCKED}" in listing


async def test_a_folder_that_is_not_shared_is_none():
    assert await list_folder(LOCKED, _fetch) is None
    assert await list_folder("missing0000000", _fetch) is None


async def test_an_unknown_answer_is_not_called_private():
    async def redesigned(url: str) -> str:
        return "<html><title>Logos</title><div class='new'>logo.png</div></html>"

    said = await list_folder(ROOT, redesigned)
    assert isinstance(said, str) and "may well be public" in said


async def test_slow_subfolders_do_not_lose_the_listing(monkeypatch):
    monkeypatch.setattr(google_drive, "_SUBFOLDER_SECONDS", 0.05)

    async def slow(url: str) -> str | None:
        if ROOT not in url:
            await asyncio.sleep(30)
        return await _fetch(url)

    _, listing = await asyncio.wait_for(list_folder(ROOT, slow), 5)
    assert f"- echec&mint/ https://drive.google.com/drive/folders/{SUB}" in listing
    assert "- read me.txt" in listing
