from duckduckgo_search import DDGS
from bs4 import BeautifulSoup
import aiohttp
import asyncio

def web_search(query: str, max_results: int = 5) -> str:
    """
    Search the web for real-time information using DuckDuckGo.
    Use this to look up current events, news, or factual information you don't know.
    
    Args:
        query: The search query to look up.
        max_results: The maximum number of results to return. Keep between 1 and 10. Defaults to 5.
        
    Returns:
        A formatted string of search results (title, URL, and a brief snippet).
    """
    try:
        results = DDGS().text(query, max_results=max_results)
        if not results:
            return f"No results found for '{query}'."
        
        formatted_results = []
        for i, res in enumerate(results, 1):
            formatted_results.append(
                f"{i}. {res.get('title', 'No Title')}\n"
                f"   URL: {res.get('href', 'No URL')}\n"
                f"   Snippet: {res.get('body', 'No snippet available.')}"
            )
        
        return "\n\n".join(formatted_results)
    except Exception as e:
        return f"Error performing web search: {e}"

async def fetch_webpage(url: str) -> str:
    """
    Fetch and extract the readable text content from a specific webpage URL.
    Use this to read the full content of a link found in a web search or provided by a user.
    
    Args:
        url: The full HTTP/HTTPS URL of the webpage to read.
        
    Returns:
        The extracted text content of the webpage, or an error message if it fails.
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

        # Truncate if it's absurdly long to prevent context overflow (e.g., > 15,000 chars)
        max_chars = 15000
        if len(clean_text) > max_chars:
            return clean_text[:max_chars] + f"\n\n[...Content truncated because it exceeded {max_chars} characters...]"
        
        return clean_text

    except asyncio.TimeoutError:
        return f"Error: Timed out while trying to fetch the webpage at {url}."
    except Exception as e:
        return f"Error fetching webpage: {e}"
