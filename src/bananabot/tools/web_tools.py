from ddgs import DDGS
from bs4 import BeautifulSoup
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

async def fetch_webpage(url: str) -> str:
    """
    Read the text of a webpage — a link from a search, or one the user gave you.

    Args:
        url: The full http(s) URL to read.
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

        # Parse with BeautifulSoup
        soup = BeautifulSoup(html_content, "html.parser")

        # Remove invisible elements (scripts, styles, headers, footers, navs)
        for element in soup(["script", "style", "noscript", "header", "footer", "nav", "aside", "meta"]):
            element.decompose()

        # Get the text, joining with newlines
        text = soup.get_text(separator="\n")

        # Clean up whitespace (remove excessive blank lines)
        lines = (line.strip() for line in text.splitlines())
        chunks = (phrase.strip() for line in lines for phrase in line.split("  "))
        clean_text = "\n".join(chunk for chunk in chunks if chunk)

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
