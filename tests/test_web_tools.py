"""
tests/test_web_tools.py — Automated tests for WebSearch and WebFetch.
"""
from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock, patch

import pytest


from bananabot.engines.payloads import describe_tool
from bananabot.interfaces.search import SearchHit, SearchUnavailable
from bananabot.tools.web_tools import (
    _close_code_fences,
    _extract_domain,
    _extract_headings,
    _format_search_hits,
    _score_section,
    _segment_by_headings,
    _structure_document,
    WebFetch,
    normalize_url,
    WebSearch,
)


_SEARXNG = "bananabot.tools.web_search.searxng_search.SearxngSearch"
_DDG = "bananabot.tools.web_search.duckduckgo_search.DuckDuckGoSearch"


# ── Domain & Search Hit Formatting ────────────────────────────────────────────

def test_extract_domain():
    assert _extract_domain("https://docs.python.org/3/whatsnew/3.12.html") == "docs.python.org"
    assert _extract_domain("https://www.github.com/BananINT/BananaBot") == "github.com"
    assert _extract_domain("not-a-valid-url") == "web"


def test_format_search_hits_searxng():
    hits = [
        SearchHit(
            title="Python 3.12 Release",
            url="https://www.python.org/downloads/release/python-3120/",
            snippet="Python 3.12 is now available.",
            date="2023-10-02",
            engine="google, brave",
        )
    ]
    res = _format_search_hits(hits, "python 3.12", backend="searxng")
    assert '<SEARCH q="python 3.12" total="1" backend="searxng">' in res
    assert "[1] Python 3.12 Release | python.org" in res
    assert "Source: python.org | Engine: google, brave | Date: 2023-10-02" in res
    assert "URL: https://www.python.org/downloads/release/python-3120/" in res
    assert "Summary: Python 3.12 is now available." in res
    assert "</SEARCH>" in res


def test_format_search_hits_empty():
    res = _format_search_hits([], "missing query", backend="searxng")
    assert "No results found for 'missing query'." in res


# ── Web Search: SearXNG & Fallback ────────────────────────────────────────────

@pytest.mark.asyncio
async def test_web_search_empty_query():
    res = await WebSearch("")
    assert "Error: query cannot be empty." in res


@pytest.mark.asyncio
async def test_web_search_searxng_success():
    fake_searx_response = {
        "results": [
            {
                "title": "Python 3.12 Release Highlights",
                "url": "https://docs.python.org/3/whatsnew/3.12.html",
                "content": "New features include PEP 695 and PEP 701.",
                "publishedDate": "2023-10-02",
                "engines": ["google", "duckduckgo"],
            }
        ]
    }

    mock_resp = AsyncMock()
    mock_resp.status = 200
    mock_resp.json = AsyncMock(return_value=fake_searx_response)

    mock_get = MagicMock()
    mock_get.__aenter__ = AsyncMock(return_value=mock_resp)
    mock_get.__aexit__ = AsyncMock(return_value=None)

    mock_session = MagicMock()
    mock_session.get.return_value = mock_get
    mock_session_cls = MagicMock()
    mock_session_cls.return_value.__aenter__ = AsyncMock(return_value=mock_session)
    mock_session_cls.return_value.__aexit__ = AsyncMock(return_value=None)

    with patch("aiohttp.ClientSession", mock_session_cls):
        result = await WebSearch("python 3.12", category="it", time_range="month")

    assert 'backend="searxng"' in result
    assert "Python 3.12 Release Highlights" in result
    assert "docs.python.org" in result
    assert "Engine: google, duckduckgo" in result
    assert "Date: 2023-10-02" in result


@pytest.mark.asyncio
async def test_web_search_fallback_to_ddg():
    # Make SearXNG fail with connection error
    with patch(f"{_SEARXNG}._request", AsyncMock(side_effect=SearchUnavailable("down"))):
        mock_ddg_hits = [
            SearchHit(
                title="DuckDuckGo Python Result",
                url="https://python.org",
                snippet="Python programming language homepage.",
                engine="duckduckgo",
            )
        ]
        with patch(f"{_DDG}._search_sync", MagicMock(return_value=mock_ddg_hits)):
            result = await WebSearch("python tutorial")

    assert 'backend="duckduckgo"' in result
    assert "DuckDuckGo Python Result" in result


# ── Webpage Structure & Focus Filtering ───────────────────────────────────────

def test_extract_headings():
    md = "# Title\nSome text\n## Section 1[¶]\nMore text\n### Subsection A\n"
    headings = _extract_headings(md)
    assert headings == ["Title", "Section 1", "Subsection A"]


def test_segment_by_headings():
    md = "# Section 1\nLine 1\nLine 2\n# Section 2\nLine 3"
    sections = _segment_by_headings(md)
    assert len(sections) == 2
    assert sections[0][0] == "Section 1"
    assert "Line 1\nLine 2" in sections[0][1]
    assert sections[1][0] == "Section 2"
    assert "Line 3" in sections[1][1]


def test_score_section():
    score_match = _score_section("Performance Benchmarks", "Here are the benchmark results.", ["benchmark"])
    score_miss = _score_section("Installation Guide", "Run pip install.", ["benchmark"])
    assert score_match > 10.0
    assert score_miss == 0.0


def test_close_code_fences():
    unclosed = "Some code:\n```python\ndef foo(): pass\n"
    closed = _close_code_fences(unclosed)
    assert closed.endswith("```")

    already_closed = "Some code:\n```python\ndef foo(): pass\n```"
    assert _close_code_fences(already_closed) == already_closed


def test_structure_document_with_focus():
    long_doc = (
        "# Overview\nWelcome to the tool.\n\n"
        "# Performance and Benchmarks\nBenchmark tests show 10x throughput improvement.\n\n"
        "# License\nMIT License.\n"
    )
    structured = _structure_document(
        clean_text=long_doc,
        meta_header="Title: Test Doc",
        focus="benchmarks",
        max_chars=200,
    )
    assert "Title: Test Doc" in structured
    assert "### Focused Sections for 'benchmarks':" in structured
    assert "Benchmark tests show 10x throughput improvement" in structured


# ── Fetch Webpage Tests ───────────────────────────────────────────────────────

@pytest.mark.asyncio
async def test_fetch_webpage_invalid_url():
    res = await WebFetch("ftp://invalid.url")
    assert "Error: Invalid URL" in res


@pytest.mark.asyncio
async def test_fetch_webpage_mocked_html():
    sample_html = """
    <!DOCTYPE html>
    <html>
    <head>
        <title>Asyncio Guide</title>
        <meta name="description" content="A guide to asynchronous programming in Python.">
    </head>
    <body>
        <article>
            <h1>Asyncio in Depth</h1>
            <p>Asyncio is a library to write concurrent code using the async/await syntax.</p>
            <h2>Event Loop</h2>
            <p>The event loop is the core of every asyncio application.</p>
        </article>
    </body>
    </html>
    """

    mock_resp = AsyncMock()
    mock_resp.status = 200
    mock_resp.headers = {"Content-Type": "text/html"}
    mock_resp.text = AsyncMock(return_value=sample_html)

    mock_get = MagicMock()
    mock_get.__aenter__ = AsyncMock(return_value=mock_resp)
    mock_get.__aexit__ = AsyncMock(return_value=None)

    mock_session = MagicMock()
    mock_session.get.return_value = mock_get
    mock_session_cls = MagicMock()
    mock_session_cls.return_value.__aenter__ = AsyncMock(return_value=mock_session)
    mock_session_cls.return_value.__aexit__ = AsyncMock(return_value=None)

    with patch("aiohttp.ClientSession", mock_session_cls):
        result = await WebFetch("https://example.com/asyncio-guide")

    assert '<WEB url="https://example.com/asyncio-guide"' in result
    assert "Title: Asyncio Guide" in result or "Title: Asyncio in Depth" in result
    assert "Asyncio is a library to write concurrent code" in result
    assert "</WEB>" in result


# ── Tool Schema Derivation (describe_tool) ────────────────────────────────────

def test_web_search_schema():
    schema = describe_tool(WebSearch)
    assert schema.name == "WebSearch"
    assert "Args:" not in schema.description
    assert "Search the web" in schema.description
    assert schema.parameters["required"] == ["query"]
    assert "query" in schema.parameters["properties"]
    assert "category" in schema.parameters["properties"]
    assert "time_range" in schema.parameters["properties"]


def test_fetch_webpage_schema():
    schema = describe_tool(WebFetch)
    assert schema.name == "WebFetch"
    assert "Args:" not in schema.description
    assert schema.parameters["required"] == ["url"]
    assert "url" in schema.parameters["properties"]
    assert "prompt" in schema.parameters["properties"]
    assert "force_js_fallback" in schema.parameters["properties"]


@pytest.mark.asyncio
async def test_fetch_webpage_json_api():
    dog_ceo_json = '{"message": "https://images.dog.ceo/breeds/hound-english/n02089973_1132.jpg", "status": "success"}'

    mock_resp = AsyncMock()
    mock_resp.status = 200
    mock_resp.headers = {"Content-Type": "application/json; charset=utf-8"}
    mock_resp.text = AsyncMock(return_value=dog_ceo_json)

    mock_get = MagicMock()
    mock_get.__aenter__ = AsyncMock(return_value=mock_resp)
    mock_get.__aexit__ = AsyncMock(return_value=None)

    mock_session = MagicMock()
    mock_session.get.return_value = mock_get
    mock_session_cls = MagicMock()
    mock_session_cls.return_value.__aenter__ = AsyncMock(return_value=mock_session)
    mock_session_cls.return_value.__aexit__ = AsyncMock(return_value=None)

    with patch("aiohttp.ClientSession", mock_session_cls):
        result = await WebFetch("https://dog.ceo/api/breeds/image/random")

    assert '<WEB url="https://dog.ceo/api/breeds/image/random" type="json">' in result
    assert "Type: JSON API Response" in result
    assert "Site: dog.ceo" in result
    assert "https://images.dog.ceo/breeds/hound-english/n02089973_1132.jpg" in result
    assert "```json" in result
    assert "</WEB>" in result


@pytest.mark.asyncio
async def test_fetch_webpage_plain_text():
    sample_text = "This is a raw text file from an endpoint.\nLine 2 contains details."

    mock_resp = AsyncMock()
    mock_resp.status = 200
    mock_resp.headers = {"Content-Type": "text/plain; charset=utf-8"}
    mock_resp.text = AsyncMock(return_value=sample_text)

    mock_get = MagicMock()
    mock_get.__aenter__ = AsyncMock(return_value=mock_resp)
    mock_get.__aexit__ = AsyncMock(return_value=None)

    mock_session = MagicMock()
    mock_session.get.return_value = mock_get
    mock_session_cls = MagicMock()
    mock_session_cls.return_value.__aenter__ = AsyncMock(return_value=mock_session)
    mock_session_cls.return_value.__aexit__ = AsyncMock(return_value=None)

    with patch("aiohttp.ClientSession", mock_session_cls):
        result = await WebFetch("https://example.com/data.txt")

    assert '<WEB url="https://example.com/data.txt"' in result
    assert "This is a raw text file from an endpoint." in result
    assert "</WEB>" in result


@pytest.mark.asyncio
async def test_fetch_webpage_unsupported_type():
    mock_resp = AsyncMock()
    mock_resp.status = 200
    mock_resp.headers = {"Content-Type": "application/octet-stream"}

    mock_get = MagicMock()
    mock_get.__aenter__ = AsyncMock(return_value=mock_resp)
    mock_get.__aexit__ = AsyncMock(return_value=None)

    mock_session = MagicMock()
    mock_session.get.return_value = mock_get
    mock_session_cls = MagicMock()
    mock_session_cls.return_value.__aenter__ = AsyncMock(return_value=mock_session)
    mock_session_cls.return_value.__aexit__ = AsyncMock(return_value=None)

    with patch("aiohttp.ClientSession", mock_session_cls):
        result = await WebFetch("https://example.com/binary.bin")

    assert "Error: Cannot read this type of file (application/octet-stream)" in result


def test_normalize_url_github():
    gh_url = "https://github.com/pallets/flask/blob/main/src/flask/app.py"
    raw_url = normalize_url(gh_url)
    assert raw_url == "https://raw.githubusercontent.com/pallets/flask/main/src/flask/app.py"

    plain = "https://example.com/index.html"
    assert normalize_url(plain) == plain


@pytest.mark.asyncio
async def test_fetch_webpage_pdf(monkeypatch):
    mock_resp = AsyncMock()
    mock_resp.status = 200
    mock_resp.headers = {"Content-Type": "application/pdf"}
    mock_resp.read = AsyncMock(return_value=b"%PDF-fake-bytes")

    mock_get = MagicMock()
    mock_get.__aenter__ = AsyncMock(return_value=mock_resp)
    mock_get.__aexit__ = AsyncMock(return_value=None)

    mock_session = MagicMock()
    mock_session.get.return_value = mock_get
    mock_session_cls = MagicMock()
    mock_session_cls.return_value.__aenter__ = AsyncMock(return_value=mock_session)
    mock_session_cls.return_value.__aexit__ = AsyncMock(return_value=None)

    def mock_extract(data: bytes):
        return "Page 1 Content\nImportant Research Results", 1

    monkeypatch.setattr("bananabot.tools.web_tools._extract_pdf_text", mock_extract)

    with patch("aiohttp.ClientSession", mock_session_cls):
        result = await WebFetch("https://example.com/report.pdf")

    assert '<WEB url="https://example.com/report.pdf" type="pdf"' in result
    assert "Important Research Results" in result
    assert "Type: PDF Document (1 pages)" in result


@pytest.mark.asyncio
async def test_fetch_webpage_403_fallback(monkeypatch):
    mock_resp = AsyncMock()
    mock_resp.status = 403
    mock_resp.headers = {}

    mock_get = MagicMock()
    mock_get.__aenter__ = AsyncMock(return_value=mock_resp)
    mock_get.__aexit__ = AsyncMock(return_value=None)

    mock_session = MagicMock()
    mock_session.get.return_value = mock_get
    mock_session_cls = MagicMock()
    mock_session_cls.return_value.__aenter__ = AsyncMock(return_value=mock_session)
    mock_session_cls.return_value.__aexit__ = AsyncMock(return_value=None)

    async def mock_playwright(url, **kwargs):
        return "Cloudflare bypassed text content"

    monkeypatch.setattr("bananabot.tools.web_tools._fetch_via_playwright", mock_playwright)

    with patch("aiohttp.ClientSession", mock_session_cls), \
         patch("bananabot.network.network_safety.validate_public_url", new=AsyncMock(side_effect=lambda u: u)), \
         patch("bananabot.tools.web_tools.validate_public_url", new=AsyncMock(side_effect=lambda u: u)):
        result = await WebFetch("https://cloudflare-protected.com/")

    assert "Cloudflare bypassed text content" in result


@pytest.mark.asyncio
async def test_fetch_webpage_offset_pagination():
    text = "A" * 6000
    mock_resp = AsyncMock()
    mock_resp.status = 200
    mock_resp.headers = {"Content-Type": "text/plain"}
    mock_resp.text = AsyncMock(return_value=text)

    mock_get = MagicMock()
    mock_get.__aenter__ = AsyncMock(return_value=mock_resp)
    mock_get.__aexit__ = AsyncMock(return_value=None)

    mock_session = MagicMock()
    mock_session.get.return_value = mock_get
    mock_session_cls = MagicMock()
    mock_session_cls.return_value.__aenter__ = AsyncMock(return_value=mock_session)
    mock_session_cls.return_value.__aexit__ = AsyncMock(return_value=None)

    with patch("aiohttp.ClientSession", mock_session_cls):
        # Read second page
        result = await WebFetch("https://example.com/long.txt", offset=3000, max_chars=2000)

    assert "Showing characters 3,000 to" in result



def test_structure_document_focus_on_flat_list_returns_matching_lines():
    domains = "\n".join(f"domain-{i}x.fr" for i in range(5000))
    flat = f"# Création : 01/10/2026\n# TLD : .fr\n#BOF\n{domains}\nincendies2026.fr\nnetra2026.fr\n#EOF"
    structured = _structure_document(
        clean_text=flat, meta_header="", focus="2026.fr", max_chars=5000
    )
    assert "incendies2026.fr" in structured
    assert "netra2026.fr" in structured
    assert "2 matching line(s)" in structured
    assert "domain-42x.fr" not in structured
    assert len(structured) < 6000


def test_structure_document_focus_says_when_nothing_matches():
    flat = "# Création : 28/10/2026\n#BOF\n" + "\n".join(f"site-{i}x.fr" for i in range(3000))
    structured = _structure_document(
        clean_text=flat, meta_header="", focus="2026.fr", max_chars=5000
    )
    assert "No section or line contains '2026.fr'" in structured
    # ...and the page is still read, from the start, rather than dropped.
    assert "site-0x.fr" in structured
    assert "Showing characters 0 to" in structured


def test_structure_document_missed_focus_still_returns_the_page():
    """A focus in words the page doesn't use (a French request on a page whose
    headings are English) used to return a table of contents and nothing else."""
    page = "## Song Lyrics\nVerse one line\nVerse two line\n\n## About\nWritten in 2026.\n\n## Comments\nNice."
    structured = _structure_document(
        clean_text=page, meta_header="Title: A song", focus="paroles thème résumé", max_chars=5000
    )
    assert structured.startswith("Title: A song\n\n[No section or line contains 'paroles thème résumé'")
    assert "Verse two line" in structured and "Written in 2026." in structured


def test_structure_document_missed_focus_stays_within_budget():
    """The note comes out of the page's budget instead of being added on top of it."""
    page = "plain words without any heading " * 2000  # cut by characters, not sections
    for budget in (2000, 5000):
        structured = _structure_document(
            clean_text=page, meta_header="Title: Long", focus="nowhere-to-be-found", max_chars=budget
        )
        assert "No section or line contains 'nowhere-to-be-found'" in structured
        assert len(structured) <= budget


def test_reading_on_from_the_offset_skips_nothing():
    """Following each page's own offset gives back the whole document."""
    import re

    page = "\n\n".join(f"## Part {n}\n" + f"line {n} " * (40 + 300 * (n % 3 == 0)) for n in range(12))
    offset, read = 0, ""
    for _ in range(100):
        shown = _structure_document(clean_text=page, meta_header="Title: Long", max_chars=1500, offset=offset)
        body = re.sub(r"^Title: Long\n\n(?:Table of Contents:\n(?:•.*\n)*\n)?", "", shown)
        body = re.sub(r"\n\n\n?\[(?:Showing|Characters).*\]$", "", body)
        read += body
        more = re.search(r"offset (\d+) to continue", shown)
        if not more:
            break
        assert int(more[1]) > offset
        offset = int(more[1])
    assert "".join(read.split()) == "".join(page.split())


def test_a_question_looks_for_its_own_words_only():
    page = "## Intro\nWhat the project is and what it does.\n\n## Installation\nRun pip install banana.\n\n" + "## Other\n" + "the and is " * 400
    shown = _structure_document(clean_text=page, meta_header="", focus="What are the installation steps?", max_chars=1000)
    assert "pip install banana" in shown and "the and is the and is" not in shown


def test_normalize_url_github_repo_root_reads_readme():
    expected = "https://raw.githubusercontent.com/Hypnoz2026/banana-crawler/HEAD/README.md"
    assert normalize_url("https://github.com/Hypnoz2026/banana-crawler") == expected
    assert normalize_url("https://github.com/Hypnoz2026/banana-crawler/") == expected
    assert normalize_url("https://github.com/Hypnoz2026/banana-crawler.git") == expected
    tree = "https://github.com/Hypnoz2026/banana-crawler/tree/main/src"
    assert normalize_url(tree) == tree


# ── Pictures ──────────────────────────────────────────────────────────────────

PAGE_WITH_PICTURES = """<html><head>
<meta property="og:image" content="/share.jpg"><link rel="shortcut icon" href="/favicon.ico"></head><body>
<header><img src="/logo.svg" alt="The club's logo"></header>
<img src="data:image/gif;base64,AAAA" data-src="photo-small.jpg" srcset="photo-480.jpg 480w, photo-960.jpg 960w">
</body></html>"""


def test_pictures_of_a_page_include_what_reading_its_text_drops():
    from bananabot.tools.web_tools import _pictures

    listed = _pictures(PAGE_WITH_PICTURES, "https://club.example/about/")
    assert "- https://club.example/logo.svg (The club's logo)" in listed
    assert "- https://club.example/about/photo-960.jpg" in listed and "photo-480" not in listed
    assert "- https://club.example/share.jpg" in listed and "- https://club.example/favicon.ico" in listed
    assert "data:" not in listed
    assert _pictures("<html><body><p>No picture.</p></body></html>", "https://club.example/") == ""


def test_blank_lines_left_by_the_layout_are_cut_but_not_in_code():
    from bananabot.tools.web_tools import _without_gaps

    assert _without_gaps("a\n   \n\n \t\nb\n\nc") == "a\n\nb\n\nc"
    code = "```\nx\n\n\n\ny\n```"
    assert _without_gaps(f"a\n\n\n\n{code}") == f"a\n\n{code}"


async def test_image_search_gives_the_address_of_each_picture():
    found = [{"title": "Logo", "url": "https://club.example/", "image": "https://club.example/logo.png", "width": 800, "height": 600}]
    with patch(f"{_SEARXNG}._request", AsyncMock(return_value=[])) as searx, \
         patch("bananabot.tools.web_search.duckduckgo_search.DDGS") as ddgs:
        ddgs.return_value.images.return_value = found
        result = await WebSearch("club logo", category="images")
    assert "Picture: https://club.example/logo.png (800x600)" in result
    assert searx.await_count == 1  # an ordinary web search has no pictures to fall back on


async def test_a_drive_folder_is_read_as_its_list_of_files():
    listing = "# Logos\n\n## bpm/\n- logo.png https://drive.google.com/file/d/logo0000000000/view"
    with patch("bananabot.tools.web_tools.google_drive.list_folder", AsyncMock(return_value=("Logos", listing))):
        result = await WebFetch("https://drive.google.com/drive/folders/root0000000000", prompt="logos")
    assert 'title="Logos"' in result and listing in result
    with patch("bananabot.tools.web_tools.google_drive.list_folder", AsyncMock(return_value=None)):
        result = await WebFetch("https://drive.google.com/drive/folders/root0000000000")
    assert result.startswith("Error:") and "isn't shared" in result
