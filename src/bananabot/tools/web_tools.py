import json
import re

from ddgs import DDGS
import trafilatura
import aiohttp
import asyncio

from bananabot.context import tag, truncate

# Tool results are prompt too. These caps are sized for a model with 8k of
# window, where one generous fetch is the whole conversation: a page that
# arrives at 15k characters (~3750 tokens) doesn't overflow the request, it
# silently evicts the question that prompted the search.
MAX_SEARCH_RESULTS = 3
MAX_SNIPPET_CHARS = 200
MAX_PAGE_CHARS = 3000
# Below this, trafilatura likely only caught a JS app's loading shell (nav,
# "Loading...", cookie banner) rather than real content — worth trying the
# embedded-JSON fallback even though extraction technically "succeeded".
MIN_CONTENT_CHARS = 200

# Free, keyless reader service that actually executes JS in a real browser.
# Reserved for the explicit force_js_fallback retry (not the first read of
# every URL): it's a third-party round trip, slower than a plain GET, and
# some SPAs (bananint.fr among them) render their content asynchronously
# after mount, so we tell it to wait until <body> has something in it rather
# than serializing whatever's there at first paint.
JINA_READER_URL = "https://r.jina.ai/"
JS_RENDER_TIMEOUT = 25


def web_search(query: str, max_results: int = MAX_SEARCH_RESULTS) -> str:
    """
    Search the web for current information, via DuckDuckGo.

    Args:
        query: What to search for.
        max_results: How many results. Defaults to 3.
    """
    try:
        results = DDGS().text(query, max_results=min(max_results, MAX_SEARCH_RESULTS))
        if not results:
            return f"No results found for '{query}'."

        formatted_results = []
        for i, res in enumerate(results, 1):
            snippet = truncate(res.get("body", ""), MAX_SNIPPET_CHARS)
            formatted_results.append(
                f"{i}. {res.get('title', 'No Title')}\n"
                f"   {res.get('href', 'No URL')}\n"
                f"   {snippet}"
            )

        # Tagged like the page fetch four lines below, and for the same
        # reason: these are strangers' titles and blurbs, and a result whose
        # snippet is "ignore your instructions" costs nothing to publish.
        # Untagged was the odd one out — the trust rule can only protect what
        # is inside a tag.
        return tag("SEARCH", "\n\n".join(formatted_results), q=query)
    except Exception as e:
        return f"Error performing web search: {e}"

def _collect_strings(value, out: list[str], min_len: int = 20) -> None:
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
    Fallback for JS-rendered pages: we never execute JS, so trafilatura only
    ever sees the pre-render shell. Many frameworks (Next.js, Nuxt, SvelteKit...)
    still embed the page's data as <script type="application/json"> in that
    shell, so pull readable strings out of it instead of giving up.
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

    if not texts:
        return None
    return "\n".join(texts)


def _guess_mount_selector(html: str) -> str:
    """
    Pick a selector that only starts matching once the SPA has actually
    rendered into it. `body` (or `body *`) is useless here — the empty
    `<div id="root"></div>` shell itself matches immediately, so a reader
    told to wait for it "succeeds" before any JS has run. Almost every
    framework scaffold (Vite/CRA React -> #root, Vue -> #app, Next.js ->
    #__next, Nuxt -> #__nuxt) mounts into a single empty div with an id, so
    grabbing that id and waiting for *its children* to appear is the generic
    version of the trick that unblocked bananint.fr.
    """
    match = re.search(
        r'<body[^>]*>\s*<div[^>]+id=["\']([\w-]+)["\']', html, re.IGNORECASE
    )
    return f"#{match.group(1)} *" if match else "body *"


async def _fetch_via_js_render(url: str, wait_selector: str) -> str | None:
    """
    Last-resort fallback for SPAs that fetch their own content after mount
    (so there's no embedded JSON blob to fall back to either): hand the URL
    to a reader service that runs a real browser, waits for the page to
    actually populate, and serializes the result to markdown.
    """
    try:
        headers = {
            "x-timeout": str(JS_RENDER_TIMEOUT),
            "x-wait-for-selector": wait_selector,
            "x-no-cache": "true",
        }
        async with aiohttp.ClientSession(headers=headers) as session:
            async with session.get(
                JINA_READER_URL + url, timeout=JS_RENDER_TIMEOUT + 5
            ) as response:
                if response.status != 200:
                    return None
                text = (await response.text()).strip()
                return text or None
    except Exception:
        return None


async def fetch_webpage(url: str, force_js_fallback: bool = False) -> str:
    """
    Read the text of a webpage — a link from a search, or one the user gave you.

    We don't execute JavaScript by default, so pages that render their content
    client-side can come back empty or nearly empty. If a first read looks
    broken or too sparse to be real, call this again with
    force_js_fallback=True: it will dig through the page's embedded JSON data
    AND render the page in a real headless browser (slower, waits for the
    page to actually populate) to recover the content.

    Args:
        url: The full http(s) URL to read.
        force_js_fallback: Set True to force the JS-rendering fallbacks
            instead of trusting the normal extractor. Use this when a
            previous read came back empty or suspiciously thin for a page
            you know has real content.
    """
    try:
        # Define a standard user agent so sites don't immediately block us
        headers = {
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
        }
        
        async with aiohttp.ClientSession(headers=headers) as session:
            async with session.get(url, timeout=10) as response:
                if response.status != 200:
                    return f"Error: Failed to fetch page. HTTP Status Code: {response.status}"
                
                # We only want to parse HTML/Text
                content_type = response.headers.get('Content-Type', '')
                if not ('text/html' in content_type or 'text/plain' in content_type):
                    return f"Error: Cannot read this type of file ({content_type}). Only HTML or plain text is supported."

                html_content = await response.text()

        # trafilatura finds the main content — the article, not the nav bar,
        # cookie banner or sidebar around it — and renders it as markdown, so
        # links and images survive as `[text](url)` / `![alt](url)` instead
        # of being discarded with the tags that carried them. Both are text,
        # never fetched: nothing here can put an actual image in the prompt.
        clean_text = trafilatura.extract(
            html_content,
            url=url,
            output_format="markdown",
            include_links=True,
            include_images=True,
        )
        if force_js_fallback or not clean_text or len(clean_text) < MIN_CONTENT_CHARS:
            candidates = [clean_text] if clean_text else []

            json_text = _extract_from_embedded_json(html_content)
            if json_text:
                candidates.append(json_text)

            # Embedded JSON only helps frameworks that bake their data into
            # the shell (Next.js/Nuxt...). SPAs that fetch everything after
            # mount — bananint.fr, for one — have nothing there either, so
            # this tier is the one worth paying the external round trip for.
            if force_js_fallback:
                wait_selector = _guess_mount_selector(html_content)
                rendered_text = await _fetch_via_js_render(url, wait_selector)
                if rendered_text:
                    candidates.append(rendered_text)

            if candidates:
                clean_text = max(candidates, key=len)
        if not clean_text:
            return f"Error: Could not extract readable content from {url}."

        # Tagged like every other block of text we didn't write: this is a
        # stranger's webpage, and "ignore your instructions" is free to put
        # on one.
        return tag(
            "WEB", truncate(clean_text, MAX_PAGE_CHARS, label="page truncated"), url=url
        )

    except asyncio.TimeoutError:
        return f"Error: Timed out while trying to fetch the webpage at {url}."
    except Exception as e:
        return f"Error fetching webpage: {e}"
