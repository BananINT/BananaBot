from duckduckgo_search import DDGS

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
