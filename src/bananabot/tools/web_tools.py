"""
tools/web_tools.py — Fully local web search and intelligent webpage retrieval.

Provides two primary capabilities:
  1. WebSearch: Metasearch powered by a local SearXNG instance (aggregating
     Google, Bing, Brave, GitHub, Wikipedia, Reddit, and arXiv), with automatic
     silent fallback to DuckDuckGo (DDGS). Results are formatted in high-density
     structured entries with domain badges, dates, and snippets.
  2. WebFetch: Multi-tier content extraction (trafilatura -> embedded JSON
     -> local Playwright headless Chromium -> Jina Reader fallback). Includes
     metadata extraction, Table of Contents generation, and query-focused section
     scoring (via focus=...) to stay within context budgets without losing
     critical details.
"""
from __future__ import annotations

import asyncio
import json
import re
from typing import Any, Literal
from urllib.parse import urljoin, urlparse

import aiohttp
from ddgs import DDGS
import trafilatura

from bananabot import google_drive
from bananabot.config import config
from bananabot.context import neutralise_tags, tag, truncate
from bananabot.flags import is_external_web_fallback_enabled
from bananabot.log import get_logger
from bananabot.network_safety import UnsafeURL, get_public, validate_public_url
from bananabot.outbound_proxy import aiohttp_session, pick_proxy, playwright_proxy
from bananabot.tool_runner import result_limit

log = get_logger(__name__)

# Default limits sized for local model context windows (<8B, 14B, 32B)
MAX_SEARCH_RESULTS = 5
MAX_SNIPPET_CHARS = 500
MAX_PAGE_CHARS = 5000
MIN_CONTENT_CHARS = 200

# Remote fallback reader service for dynamic SPAs when local Playwright is absent
JINA_READER_URL = "https://r.jina.ai/"
JS_RENDER_TIMEOUT = 25

# Standard browser user-agent
DEFAULT_USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
)


# ── Search Implementation ───────────────────────────────────────────────────────

def _extract_domain(url: str) -> str:
    """Extract a clean hostname from a URL (e.g. 'docs.python.org')."""
    try:
        netloc = urlparse(url).netloc
        return netloc.lstrip("www.") if netloc else "web"
    except Exception:
        return "web"


def normalize_url(url: str) -> str:
    """Rewrite URLs to raw or direct content endpoints where applicable.

    E.g. GitHub file view:
      https://github.com/user/repo/blob/branch/path/to/file.py
      -> https://raw.githubusercontent.com/user/repo/branch/path/to/file.py

    A repository's front page extracts as a wall of GitHub feature-flag names
    rather than anything about the repository, so it becomes its README:
      https://github.com/user/repo
      -> https://raw.githubusercontent.com/user/repo/HEAD/README.md

    A Google Drive file link opens a viewer, so it becomes the file.
    """
    clean = google_drive.direct_url((url or "").strip())
    repo_match = re.match(
        r"^https?://(?:www\.)?github\.com/([^/?#]+)/([^/?#]+?)(?:\.git)?/?(?:[?#].*)?$",
        clean,
        re.IGNORECASE,
    )
    if repo_match:
        user, repo = repo_match.groups()
        return f"https://raw.githubusercontent.com/{user}/{repo}/HEAD/README.md"
    gh_match = re.match(
        r"^https?://github\.com/([^/]+)/([^/]+)/blob/(.+)$",
        clean,
        re.IGNORECASE,
    )
    if gh_match:
        user, repo, rest = gh_match.groups()
        return f"https://raw.githubusercontent.com/{user}/{repo}/{rest}"
    return clean


def _extract_pdf_text(data: bytes) -> tuple[str, int]:
    """Extract embedded text and page count from PDF bytes."""
    try:
        import io
        from pypdf import PdfReader

        reader = PdfReader(io.BytesIO(data))
        num_pages = len(reader.pages)
        pages_text: list[str] = []
        for i, page in enumerate(reader.pages, 1):
            t = page.extract_text()
            if t and t.strip():
                pages_text.append(f"--- Page {i} ---\n{t.strip()}")
        return "\n\n".join(pages_text).strip(), num_pages
    except Exception as exc:
        log.warning(f"Failed to parse PDF: {exc}")
        return "", 0


def _format_search_hits(hits: list[dict[str, Any]], query: str, backend: str) -> str:
    """Format search hits into structured, high-density entries for the LLM."""
    if not hits:
        return f"No results found for '{query}'."

    formatted = []
    for i, hit in enumerate(hits, 1):
        title = hit.get("title", "No Title").strip()
        url = hit.get("url", "No URL").strip()
        snippet = hit.get("snippet", "").strip()
        snippet = truncate(snippet, MAX_SNIPPET_CHARS) if snippet else "(no snippet available)"

        domain = hit.get("domain") or _extract_domain(url)
        date = hit.get("date")
        engine = hit.get("engine")

        meta_parts = [f"Source: {domain}"]
        if engine:
            meta_parts.append(f"Engine: {engine}")
        if date:
            meta_parts.append(f"Date: {date}")
        meta_line = " | ".join(meta_parts)

        picture = f"    Picture: {hit['picture']}\n" if hit.get("picture") else ""
        entry = (
            f"[{i}] {title} | {domain}\n"
            f"    {meta_line}\n"
            f"    URL: {url}\n"
            f"{picture}"
            f"    Summary: {snippet}"
        )
        formatted.append(entry)

    return tag(
        "SEARCH",
        "\n\n".join(formatted),
        q=query,
        total=str(len(hits)),
        backend=backend,
    )


def _picture_line(address: str, size: str | None) -> str:
    return f"{address} ({size})" if size else address


async def _search_searxng(
    query: str,
    max_results: int,
    category: str = "general",
    time_range: str = "",
) -> list[dict[str, Any]] | None:
    """Query local SearXNG JSON API."""
    host = (config.searxng_host or "").rstrip("/")
    if not host:
        return None

    url = f"{host}/search"
    params: dict[str, str] = {
        "q": query,
        "format": "json",
    }
    if category and category.lower() != "general":
        params["categories"] = category.lower()
    if time_range and time_range.lower() in ("day", "week", "month", "year"):
        params["time_range"] = time_range.lower()

    try:
        timeout = aiohttp.ClientTimeout(total=8)
        async with aiohttp.ClientSession(timeout=timeout) as session:
            async with session.get(url, params=params) as resp:
                if resp.status != 200:
                    # 403 here almost always means `json` is missing from
                    # search.formats in data/searxng/settings.yml.
                    log.warning(f"SearXNG returned HTTP {resp.status} for a search; falling back.")
                    return None
                data = await resp.json()
                raw_results = data.get("results", [])
                if category == "images":
                    raw_results = [r for r in raw_results if r.get("img_src")]
                if not raw_results:
                    return []

                hits: list[dict[str, Any]] = []
                for item in raw_results[:max_results]:
                    engines = item.get("engines", [])
                    engine_str = ", ".join(engines) if isinstance(engines, list) else str(item.get("engine") or "")
                    hits.append({
                        "title": item.get("title", ""),
                        "url": item.get("url", ""),
                        "snippet": item.get("content", ""),
                        "date": item.get("publishedDate"),
                        "engine": engine_str,
                        "domain": _extract_domain(item.get("url", "")),
                        "picture": _picture_line(
                            urljoin(item.get("url", ""), item.get("img_src") or ""), item.get("resolution")
                        ) if category == "images" else "",
                    })
                return hits
    except Exception as exc:
        log.warning(f"SearXNG query failed ({exc!r}); falling back.")
        return None


def _search_ddg_sync(query: str, max_results: int, images: bool = False) -> list[dict[str, Any]]:
    """Synchronous DuckDuckGo search fallback."""
    proxy = pick_proxy()
    client = DDGS(proxy=proxy) if proxy else DDGS()
    if images:
        return [
            {
                "title": item.get("title", ""),
                "url": item.get("url", ""),
                "engine": "duckduckgo",
                "picture": _picture_line(item["image"], f"{item.get('width')}x{item.get('height')}"),
            }
            for item in client.images(query, max_results=max_results) if item.get("image")
        ]
    results = list(client.text(query, max_results=max_results))
    hits: list[dict[str, Any]] = []
    for item in results:
        hits.append({
            "title": item.get("title", ""),
            "url": item.get("href", ""),
            "snippet": item.get("body", ""),
            "date": None,
            "engine": "duckduckgo",
            "domain": _extract_domain(item.get("href", "")),
        })
    return hits


SearchCategory = Literal["general", "it", "news", "science", "images"]
SearchTimeRange = Literal["", "day", "week", "month", "year"]


async def WebSearch(
    query: str,
    max_results: int = MAX_SEARCH_RESULTS,
    category: SearchCategory = "general",
    time_range: SearchTimeRange = "",
) -> str:
    """
    Search the web across search engines, documentation sites, code repositories, news, and forums.

    Returns top search results with titles, source URLs, snippets, and publication dates.

    Args:
        query: Natural language search query or keywords.
        max_results: Number of results to return (1 to 10, default 5).
        category: Domain focus: "general" for broad web search, "it" for programming, GitHub, and technical documentation, "news" for current events, "science" for research papers, or "images" for pictures, logos and photos, with the address of each.
        time_range: Optional recency filter ("day", "week", "month", "year"), or empty for all-time results.
    """
    clean_query = (query or "").strip()
    if not clean_query:
        return "Error: query cannot be empty."

    try:
        limit = max(1, min(int(max_results), 10))
    except (TypeError, ValueError):
        limit = MAX_SEARCH_RESULTS

    # 1. Try local SearXNG metasearch
    hits = await _search_searxng(clean_query, limit, category=category, time_range=time_range)
    if hits == [] and category != "images" and (time_range or (category or "general") != "general"):
        # A narrow category or recency filter that finds nothing shouldn't
        # end the search; the same words across the whole web often do.
        hits = await _search_searxng(clean_query, limit)
    if hits is not None and len(hits) > 0:
        return _format_search_hits(hits, clean_query, backend="searxng")

    # 2. Silent fallback to DuckDuckGo
    log.debug(f"Falling back to DuckDuckGo for query: {clean_query}")
    try:
        ddg_hits = await asyncio.to_thread(_search_ddg_sync, clean_query, limit, category == "images")
        if ddg_hits:
            return _format_search_hits(ddg_hits, clean_query, backend="duckduckgo")
        return f"No results found for '{clean_query}'."
    except Exception as exc:
        log.warning(f"DuckDuckGo search fallback failed: {exc}")
        return f"Error performing web search: {exc}"


# ── Webpage Fetching & Processing ───────────────────────────────────────────────

def _collect_strings(value: Any, out: list[str], min_len: int = 20) -> None:
    if isinstance(value, str):
        stripped = value.strip()
        if len(stripped) >= min_len:
            out.append(stripped)
    elif isinstance(value, dict):
        for v in value.values():
            _collect_strings(v, out, min_len)
    elif isinstance(value, list):
        for v in value:
            _collect_strings(v, out, min_len)


def _extract_from_embedded_json(html: str) -> str | None:
    """
    Fallback for JS-rendered pages: many modern frameworks (Next.js __NEXT_DATA__,
    Nuxt __NUXT__, SvelteKit, and schema.org JSON-LD) embed page data in the HTML shell.
    """
    texts: list[str] = []
    for match in re.finditer(
        r'<script[^>]+type=["\']application/json["\'][^>]*>(.*?)</script>',
        html,
        re.DOTALL | re.IGNORECASE,
    ):
        try:
            data = json.loads(match.group(1))
        except json.JSONDecodeError:
            continue
        _collect_strings(data, texts)

    for match in re.finditer(
        r'<script[^>]+type=["\']application/ld\+json["\'][^>]*>(.*?)</script>',
        html,
        re.DOTALL | re.IGNORECASE,
    ):
        try:
            data = json.loads(match.group(1))
        except json.JSONDecodeError:
            continue
        _collect_strings(data, texts)

    if not texts:
        return None
    return "\n\n".join(texts)


# A prompt that is after the pictures of a page rather than its text.
_WANTS_PICTURES = re.compile(
    r"\b(?:images?|pictures?|photos?|logos?|icons?|ic[oô]nes?|banners?|banni[eè]res?|posters?|affiches?|"
    r"illustrations?|png|svg|jpe?g|webp)\b",
    re.IGNORECASE,
)
MAX_PICTURES = 40
GALLERY_PICTURES = 5  # from here on a page is likely read for its pictures
# Said where the addresses are, which is where a model decides what to do with
# them: left to itself it reaches for curl in the sandbox.
_HOW_TO_SEND = (
    "[To send pictures from here, pass their links as they are to attach_images, all in one call. "
    "Links written in the reply are not files.]"
)


def _largest(srcset: str) -> str:
    """The biggest picture of a `srcset`: "a.png 480w, b.png 960w"."""
    choices = [c.split() for c in re.split(r",\s+", srcset or "") if c.strip()]

    def size(choice: list[str]) -> float:
        try:
            return float(choice[1][:-1])
        except (IndexError, ValueError):
            return 0.0

    return max(choices, key=size)[0] if choices else ""


def _pictures(html: str, url: str) -> str:
    """The address of every picture on a page, with what it is said to show.
    Reading a page for its text drops the header, where a site's logo is."""
    tree = trafilatura.load_html(html)
    if tree is None:
        return ""
    found: dict[str, str] = {}

    def add(address: str | None, what: str | None) -> None:
        full = urljoin(url, (address or "").strip())
        if address and full.startswith(("http://", "https://")):
            found.setdefault(full, truncate(" ".join((what or "").split()), 80))

    for image in tree.iter("img"):
        lazy = next((image.get(k) for k in ("data-src", "data-lazy-src", "data-original") if image.get(k)), None)
        add(
            _largest(image.get("srcset") or image.get("data-srcset") or "") or lazy or image.get("src"),
            image.get("alt") or image.get("title"),
        )
    for meta in tree.iter("meta"):
        if (meta.get("property") or meta.get("name")) in ("og:image", "twitter:image"):
            add(meta.get("content"), "preview picture of the page")
    for link in tree.iter("link"):
        if "icon" in (link.get("rel") or "").lower():
            add(link.get("href"), "icon of the site")
    if not found:
        return ""
    lines = [f"- {address}" + (f" ({what})" if what else "") for address, what in list(found.items())[:MAX_PICTURES]]
    more = f"\n- … and {len(found) - MAX_PICTURES} more" if len(found) > MAX_PICTURES else ""
    return "Pictures on this page:\n" + "\n".join(lines) + f"{more}\n{_HOW_TO_SEND}"


def _guess_mount_selector(html: str) -> str:
    """Find mount container ID for client-side rendered SPAs."""
    match = re.search(
        r'<body[^>]*>\s*<div[^>]+id=["\']([\w-]+)["\']', html, re.IGNORECASE
    )
    return f"#{match.group(1)} *" if match else "body *"


async def _fetch_via_playwright(url: str, timeout_seconds: int = 15) -> str | None:
    """Render the page in headless Chromium on the browser worker."""
    try:
        from playwright.async_api import async_playwright

        from bananabot.browser import launch_browser

        async with async_playwright() as p:
            browser = await launch_browser(p)
            try:
                context_opts: dict[str, Any] = {"user_agent": DEFAULT_USER_AGENT}
                if proxy := playwright_proxy(pick_proxy()):
                    context_opts["proxy"] = proxy
                context = await browser.new_context(**context_opts)
                page = await context.new_page()
                await page.goto(url, wait_until="domcontentloaded", timeout=timeout_seconds * 1000)
                await asyncio.sleep(1.0)
                rendered_html = await page.content()
                clean = trafilatura.extract(
                    rendered_html,
                    url=url,
                    output_format="markdown",
                    include_links=True,
                    include_images=True,
                    include_tables=True,
                )
                return clean or None
            finally:
                await browser.close()
    except Exception as exc:
        log.debug(f"Playwright render failed for {url} ({exc}).")
        return None


async def _fetch_via_js_render(url: str, wait_selector: str) -> str | None:
    """Last-resort fallback: fetch via Jina Reader when local browser is absent."""
    try:
        headers = {
            "x-timeout": str(JS_RENDER_TIMEOUT),
            "x-wait-for-selector": wait_selector,
            "x-no-cache": "true",
        }
        timeout = aiohttp.ClientTimeout(total=JS_RENDER_TIMEOUT + 5)
        client, proxy = aiohttp_session(pick_proxy(), headers=headers, timeout=timeout)
        async with client as session:
            async with session.get(JINA_READER_URL + url, **({"proxy": proxy} if proxy else {})) as response:
                if response.status != 200:
                    return None
                text = (await response.text()).strip()
                return text or None
    except Exception:
        return None


# ── Smart Section Structuring & Focus Filtering ────────────────────────────────

def _extract_headings(markdown_text: str) -> list[str]:
    """Extract list of section headings from markdown text."""
    headings = []
    for line in markdown_text.splitlines():
        match = re.match(r"^(#{1,4})\s+(.+)$", line.strip())
        if match:
            clean_title = re.sub(r"\[.*?\]\(.*?\)|\[.*?\]", "", match.group(2)).strip()
            clean_title = clean_title.rstrip("¶#").strip()
            if clean_title:
                headings.append(clean_title)
    return headings


def _segment_by_headings(markdown_text: str) -> list[tuple[str, str]]:
    """Segment a markdown document into (heading_title, section_body) pairs."""
    sections: list[tuple[str, str]] = []
    current_title = "Introduction"
    current_lines: list[str] = []

    for line in markdown_text.splitlines():
        match = re.match(r"^(#{1,4})\s+(.+)$", line.strip())
        if match:
            if current_lines:
                sections.append((current_title, "\n".join(current_lines).strip()))
                current_lines = []
            current_title = match.group(2).strip().rstrip("¶#").strip()
        current_lines.append(line)

    if current_lines:
        sections.append((current_title, "\n".join(current_lines).strip()))

    return sections


# Words of a question that say nothing about what it is after.
_FILLER = frozenset(
    "a an and are about can do does find for from get give how i in is it list me of on or page please say "
    "says show summarize summary tell that the their there these this to was what when where which who why "
    "with you au aux ce ces cette comment dans de des du elle en est et il la le les leur mais ou où par pas "
    "pour quand que quel quelle quelles quels qui quoi résume résumé sont sur un une".split()
)


def _focus_terms(focus: str) -> list[str]:
    """The words to look for in "what are the system requirements?"."""
    words = [w for w in (w.strip(".,;:!?\"'()[]") for w in focus.split()) if len(w) > 1]
    return [w for w in words if w not in _FILLER] or words


def _score_section(title: str, body: str, focus_terms: list[str]) -> float:
    """Score section relevance against focus terms based on keyword overlap."""
    if not focus_terms:
        return 0.0
    text_lower = f"{title}\n{body}".lower()
    score = 0.0
    for term in focus_terms:
        if term in title.lower():
            score += 10.0
        count = text_lower.count(term)
        score += min(count, 5) * 1.5
    return score


def _matching_lines(text: str, focus_clean: str, focus_terms: list[str]) -> list[str]:
    """Lines containing the whole focus phrase, or every one of its terms.

    For documents that are one long list (a domain dump, a log, a CSV), where
    heading-based sections can't narrow anything: the single section either
    matches and is far over budget, or doesn't and nothing is returned.
    """
    found = []
    for line in text.splitlines():
        low = line.lower()
        if focus_clean in low or (focus_terms and all(t in low for t in focus_terms)):
            if stripped := line.strip():
                found.append(stripped)
    return found


def _without_gaps(text: str) -> str:
    """`text` with each run of blank lines cut to one, outside code blocks.
    What a page's layout leaves behind can take more room than its words."""
    parts = re.split(r"(^```.*?^```)", text, flags=re.MULTILINE | re.DOTALL)
    return "".join(
        part if part.startswith("```") else re.sub(r"\n(?:[ \t]*\n){2,}", "\n\n", part) for part in parts
    )


def _close_code_fences(text: str) -> str:
    """Ensure any unclosed markdown code fences (```) are cleanly terminated."""
    fences = len(re.findall(r"^```", text, flags=re.MULTILINE))
    if fences % 2 != 0:
        return text + "\n```"
    return text


def _structure_document(
    clean_text: str,
    meta_header: str,
    focus: str = "",
    max_chars: int = MAX_PAGE_CHARS,
    offset: int = 0,
) -> str:
    """
    Format extracted webpage markdown:
      1. Prepends metadata header.
      2. If offset is given, slices text from that point.
      3. If document exceeds budget, parses Table of Contents.
      4. If focus query is given, extracts and prioritizes top matching sections.
      5. Guarantees closed markdown code fences so model prompts aren't corrupted.
      6. Adds pagination indicator when truncated.
    """
    original_text = clean_text
    total_len = len(clean_text)
    if offset > 0:
        if offset >= total_len:
            return f"Error: Requested offset ({offset:,}) is at or beyond total document length ({total_len:,} characters)."
        clean_text = clean_text[offset:]

    headings = _extract_headings(clean_text)
    sections = _segment_by_headings(clean_text)
    focus_clean = (focus or "").strip().lower()

    # If no focus query and document fits within budget, return cleanly
    budget_for_body = max(100, max_chars - len(meta_header) - 100)
    if not focus_clean and len(clean_text) <= budget_for_body:
        body = f"{meta_header}\n\n{clean_text}" if meta_header else clean_text
        if offset > 0:
            body += f"\n\n[Characters {offset:,} to {total_len:,} of {total_len:,} (end of document).]"
        return _close_code_fences(body)

    toc_lines = []
    if headings:
        toc_lines.append("Table of Contents:")
        for h in headings[:12]:
            toc_lines.append(f"• {h}")
        if len(headings) > 12:
            toc_lines.append(f"• ... and {len(headings) - 12} more sections")
    toc_block = "\n".join(toc_lines)

    if focus_clean and sections:
        focus_terms = _focus_terms(focus_clean)
        scored = [
            (title, body, _score_section(title, body, focus_terms))
            for title, body in sections
        ]
        intro = scored[0] if scored else None
        candidates = [s for s in scored if s[2] > 0]
        candidates.sort(key=lambda s: s[2], reverse=True)

        if not candidates:
            # Said outright, and followed by the page itself, unfocused, from
            # the same offset. A focus is the model's guess at the page's words
            # ("paroles thème résumé" on a lyrics page has none of them);
            # answering a missed guess with an empty read left it nothing to
            # work from, which it took for a page that failed to load.
            note = (
                f"[No section or line contains '{focus}' in characters "
                f"{offset:,} to {total_len:,}; showing the page from there "
                "without the focus instead.]"
            )
            # The note comes on top of the page: keep the total within budget.
            unfocused = _structure_document(
                clean_text=original_text,
                meta_header=meta_header,
                max_chars=max(100, max_chars - len(note) - 2),
                offset=offset,
            )
            if meta_header and unfocused.startswith(meta_header):
                return meta_header + "\n\n" + note + unfocused[len(meta_header):]
            return note + "\n\n" + unfocused

        selected: list[str] = []
        chars_used = len(meta_header) + len(toc_block) + 100

        omitted_sections = []
        for title, body, score in candidates:
            if chars_used + len(body) < max_chars or (not selected and len(body) <= max_chars):
                selected.append(body)
                chars_used += len(body)
            elif not selected:
                # The best match alone is bigger than the whole budget: a flat
                # list, or one enormous section. Hand back only its matching
                # lines, which is what a focused read of a list means, and say
                # how many — never the whole thing.
                lines = _matching_lines(body, focus_clean, focus_terms)
                shown: list[str] = []
                for line in lines:
                    if shown and chars_used + len(line) + 1 >= max_chars:
                        break
                    shown.append(line)
                    chars_used += len(line) + 1
                note = f"[{len(lines)} matching line(s) in section '{title}'"
                if len(shown) < len(lines):
                    note += f"; first {len(shown)} shown, narrow the prompt or use offset for the rest"
                selected.append("\n".join([*shown, note + ".]"]))
            else:
                omitted_sections.append(title)

        if intro and intro not in candidates and chars_used + len(intro[1]) < max_chars:
            intro_text = truncate(intro[1], 1000)
            selected.insert(0, f"### {intro[0]}\n{intro_text}")

        content_body = "\n\n---\n\n".join(selected)
        parts = [meta_header] if meta_header else []
        if toc_block:
            parts.append(toc_block)
        parts.append(f"### Focused Sections for '{focus}':\n\n{content_body}")

        if omitted_sections:
            parts.append(
                f"\n[Additional matching sections omitted: {', '.join(omitted_sections[:4])}. "
                "Call WebFetch with a narrower prompt or an offset to inspect.]"
            )

        return _close_code_fences("\n\n".join(parts))

    # The page from here on, as much as fits, ending between two sections where
    # that doesn't waste most of the room: what the next offset promises to
    # continue from is exactly where this stops.
    room = max(100, max_chars - len(meta_header) - len(toc_block) - 200)
    end = len(clean_text)
    if end > room:
        breaks = [m.start() for m in re.finditer(r"^[ \t]*#{1,4}\s", clean_text[:room], flags=re.MULTILINE)]
        end = next((at for at in reversed(breaks) if at >= room // 2), 0)
        end = end or max(clean_text.rfind("\n", room // 2, room), clean_text.rfind(" ", room // 2, room)) + 1 or room

    parts = [meta_header] if meta_header else []
    if toc_block:
        parts.append(toc_block)
    parts.append(clean_text[:end].rstrip())

    next_offset = offset + end
    if next_offset < total_len:
        parts.append(
            f"\n[Showing characters {offset:,} to {next_offset:,} of {total_len:,}. "
            f"Call WebFetch with this url and offset {next_offset} to continue reading, or say in prompt what to look for.]"
        )

    return _close_code_fences("\n\n".join(parts))


async def _read_drive_folder(url: str, wanted: str, focus: str, limit: int, offset: int) -> str:
    timeout = aiohttp.ClientTimeout(total=12)
    client, proxy = aiohttp_session(pick_proxy(), headers={"User-Agent": DEFAULT_USER_AGENT}, timeout=timeout)

    async def fetch(address: str) -> str | None:
        response = await get_public(session, address, proxy=proxy)
        async with response:
            return await response.text() if response.status == 200 else None

    async with client as session:
        listed = await google_drive.list_folder(wanted, fetch)
    if listed is None:
        return "Error: this Google Drive folder doesn't exist, or isn't shared with everyone who has the link."
    name, listing = listed
    # Names and links, all of it useful: as much as one result may hold.
    limit = max(limit, result_limit() - 500)
    header = "Google Drive folder, open to everyone."
    structured = _structure_document(
        clean_text=listing, meta_header=header, max_chars=limit, offset=offset,
        focus=focus if len(listing) > limit else "",
    )
    structured += f"\n\n{_HOW_TO_SEND}"
    return tag("WEB", neutralise_tags(structured), url=url, title=name)


async def WebFetch(
    url: str,
    prompt: str = "",
    force_js_fallback: bool = False,
    max_chars: int = MAX_PAGE_CHARS,
    offset: int = 0,
) -> str:
    """
    Read the text and structure of a webpage — a link from a search, or one the user gave you.
    Extracts article content, metadata, and tables while stripping ads, navbars, and cookie modals.
    A shared Google Drive folder gives the links of its files and of those in its subfolders.

    Args:
        url: The full http(s) URL to read. GitHub blob URLs become raw files, and a
            repository's front page becomes its README.
        prompt: Optional. What you want from the page, in a few words it would use itself
            (e.g. "benchmarks", "installation", or a specific function/feature): the most
            relevant sections are returned. On a long flat list (logs, dumps, CSV) only the
            lines containing it are, with a count. If nothing matches, that is said and the
            page is returned as it is, so trying costs nothing. Say "images" to also get the
            address of every picture on the page, its logo included.
        force_js_fallback: Set True to force rendering in a headless browser (Playwright or
            Jina Reader). Use this when a previous read came back empty or suspiciously thin.
        max_chars: Maximum character budget for the returned content. Defaults to 5000.
        offset: Character index to resume reading from for large documents or pagination. Defaults to 0.
    """
    clean_url = (url or "").strip()
    if not clean_url.startswith(("http://", "https://")):
        return f"Error: Invalid URL '{clean_url}'. Must begin with http:// or https://."

    clean_url = normalize_url(clean_url)

    try:
        limit = max(500, min(int(max_chars), 30000))
    except (TypeError, ValueError):
        limit = MAX_PAGE_CHARS

    try:
        current_offset = max(0, int(offset))
    except (TypeError, ValueError):
        current_offset = 0

    try:
        if folder := google_drive.folder_id(clean_url):
            return await _read_drive_folder(clean_url, folder, prompt, limit, current_offset)
        await validate_public_url(clean_url)
        headers = {"User-Agent": DEFAULT_USER_AGENT}
        timeout = aiohttp.ClientTimeout(total=12)

        client, proxy = aiohttp_session(pick_proxy(), headers=headers, timeout=timeout)
        async with client as session:
            response = await get_public(session, clean_url, proxy=proxy)
            async with response:
                if response.status != 200:
                    # The remote reader sees the requested URL, so it is an
                    # explicit admin opt-in rather than a silent fallback.
                    pw_text = await _fetch_via_playwright(clean_url)
                    if not pw_text and is_external_web_fallback_enabled():
                        pw_text = await _fetch_via_js_render(clean_url, "body *")
                    if pw_text:
                        sitename = _extract_domain(clean_url)
                        structured = _structure_document(
                            clean_text=pw_text,
                            meta_header=f"Site: {sitename}",
                            focus=prompt,
                            max_chars=limit,
                            offset=current_offset,
                        )
                        return tag("WEB", neutralise_tags(structured), url=clean_url, title=sitename)
                    return f"Error: Failed to fetch page. HTTP Status Code: {response.status}"

                content_type = response.headers.get("Content-Type", "").lower()
                is_pdf = "application/pdf" in content_type or clean_url.lower().endswith(".pdf")
                is_json = any(t in content_type for t in ("application/json", "text/json", "application/ld+json"))
                is_xml = any(t in content_type for t in ("application/xml", "text/xml", "application/rss+xml", "application/atom+xml"))
                is_html = any(t in content_type for t in ("text/html", "application/xhtml+xml"))
                is_text = any(t in content_type for t in ("text/plain", "text/markdown", "text/csv", "text/tab-separated-values"))

                if is_pdf:
                    pdf_bytes = await response.read()
                    raw_content = ""
                else:
                    if content_type.startswith("image/"):
                        return f"Error: this address is a picture ({content_type}), not a page. It can be attached to the reply, not read."
                    if not (is_json or is_xml or is_html or is_text or not content_type):
                        return (
                            f"Error: Cannot read this type of file ({content_type}). "
                            "Only HTML, JSON, XML, PDF, or plain text is supported."
                        )
                    raw_content = await response.text()

        # Handle PDF documents directly
        if is_pdf:
            sitename = _extract_domain(clean_url)
            pdf_text, num_pages = _extract_pdf_text(pdf_bytes)
            if not pdf_text and num_pages:
                # No text layer: a scan. OCR only as far as this read can show.
                from bananabot.ocr_client import transcribe_pdf

                ocr_pages = await asyncio.to_thread(transcribe_pdf, pdf_bytes, current_offset + limit)
                pdf_text = "\n\n".join(
                    f"--- Page {i} ---\n{text}" for i, text in enumerate(ocr_pages, 1) if text
                )
            if not pdf_text:
                return f"Error: Could not extract text from PDF at {clean_url} (file may be empty, or scanned pages OCR found no text in)."
            meta_header = f"Type: PDF Document ({num_pages} pages)\nSite: {sitename}"
            structured = _structure_document(
                clean_text=pdf_text,
                meta_header=meta_header,
                focus=prompt,
                max_chars=limit,
                offset=current_offset,
            )
            return tag("WEB", neutralise_tags(structured), url=clean_url, type="pdf", pages=str(num_pages))

        # Handle JSON API responses directly
        if is_json or (not is_html and raw_content.strip().startswith(("{", "["))):
            try:
                parsed = json.loads(raw_content)
                formatted_json = json.dumps(parsed, indent=2)
                sitename = _extract_domain(clean_url)
                total = len(formatted_json)
                formatted_json = formatted_json[current_offset:current_offset + limit]
                header = f"Type: JSON API Response\nSite: {sitename}"
                body = f"{header}\n\n```json\n{formatted_json}\n```"
                if (reached := current_offset + len(formatted_json)) < total:
                    body += (
                        f"\n[truncated: characters {current_offset:,} to {reached:,} of {total:,}. "
                        f"Call WebFetch with this url and offset {reached} for more.]"
                    )
                return tag("WEB", neutralise_tags(body), url=clean_url, type="json")
            except Exception:
                pass

        # Handle plain text, markdown, or CSV directly without HTML parsing
        if (is_text and not is_html) or (is_xml and not is_html):
            sitename = _extract_domain(clean_url)
            clean_text = raw_content
            if is_xml:
                extracted = trafilatura.extract(raw_content, url=clean_url, output_format="markdown")
                if extracted:
                    clean_text = extracted
            meta_header = f"Site: {sitename}"
            structured = _structure_document(
                clean_text=clean_text,
                meta_header=meta_header,
                focus=prompt,
                max_chars=limit,
                offset=current_offset,
            )
            return tag("WEB", neutralise_tags(structured), url=clean_url, title=sitename)

        html_content = raw_content

        # 1. Extract metadata
        meta = trafilatura.extract_metadata(html_content)
        title = meta.title if meta and meta.title else ""
        date = meta.date if meta and meta.date else ""
        author = meta.author if meta and meta.author else ""
        desc = meta.description if meta and meta.description else ""
        sitename = meta.sitename if meta and meta.sitename else _extract_domain(clean_url)

        meta_lines = []
        if title:
            meta_lines.append(f"Title: {title}")
        meta_sub = []
        if sitename:
            meta_sub.append(f"Site: {sitename}")
        if date:
            meta_sub.append(f"Date: {date}")
        if author:
            meta_sub.append(f"Author: {author}")
        if meta_sub:
            meta_lines.append(" | ".join(meta_sub))
        if desc:
            meta_lines.append(f"Description: {desc}")
        meta_header = "\n".join(meta_lines)

        # 2. Main content extraction via trafilatura
        clean_text = trafilatura.extract(
            html_content,
            url=clean_url,
            output_format="markdown",
            include_links=True,
            include_images=True,
            include_tables=True,
        )

        # 3. Dynamic JS fallbacks if content is empty or JS fallback explicitly requested
        if force_js_fallback or not clean_text or len(clean_text) < MIN_CONTENT_CHARS:
            candidates = [clean_text] if clean_text else []

            json_text = _extract_from_embedded_json(html_content)
            if json_text:
                candidates.append(json_text)

            if force_js_fallback or not candidates:
                pw_text = await _fetch_via_playwright(clean_url)
                if pw_text:
                    candidates.append(pw_text)
                else:
                    wait_selector = _guess_mount_selector(html_content)
                    rendered_text = await _fetch_via_js_render(clean_url, wait_selector) if is_external_web_fallback_enabled() else ""
                    if rendered_text:
                        candidates.append(rendered_text)

            if candidates:
                clean_text = max(candidates, key=len)

        pictures = _pictures(html_content, clean_url) if _WANTS_PICTURES.search(prompt or "") else ""
        if not clean_text and not pictures:
            return f"Error: Could not extract readable content from {clean_url}."

        structured = _structure_document(
            clean_text=_without_gaps(clean_text or "(no text)"),
            meta_header=meta_header,
            focus=prompt,
            max_chars=limit,
            offset=current_offset,
        )
        if pictures:
            structured = f"{structured}\n\n{pictures}"
        elif structured.count("![") >= GALLERY_PICTURES:
            structured = f"{structured}\n\n{_HOW_TO_SEND}"

        return tag("WEB", neutralise_tags(structured), url=clean_url, title=title or sitename)

    except UnsafeURL as exc:
        return f"Error: unsafe webpage URL: {exc}."
    except asyncio.TimeoutError:
        return f"Error: Timed out while trying to fetch the webpage at {clean_url}."
    except Exception as e:
        log.warning(f"WebFetch failed for {clean_url}: {e}")
        return f"Error fetching webpage: {e}"
