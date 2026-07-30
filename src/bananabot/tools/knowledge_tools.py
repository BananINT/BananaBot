from bananabot.rag import add_knowledge, search_knowledge


async def remember_fact(content: str, source: str = "") -> str:
    """
    Store a fact or note in BananaBot's long-term knowledge base for later recall.
    Use this when the user asks you to remember, save, or note something for the future.

    Args:
        content: The fact or note to remember, written as a clear standalone statement.
        source: Optional short label for where this came from (e.g. a username or topic).

    Returns:
        Confirmation message with the stored entry's id.
    """
    try:
        chunk_id = await add_knowledge(content, source=source or None, actor="ai")
        return f"Remembered as entry #{chunk_id}."
    except Exception as e:
        return f"Error storing fact: {e}"


async def recall_facts(query: str, max_results: int = 5) -> str:
    """
    Search BananaBot's long-term knowledge base for facts relevant to a query.
    Use this before answering questions about the topic this bot's knowledge base was built for.

    Args:
        query: What to search for.
        max_results: Maximum number of matching entries to return. Defaults to 5.

    Returns:
        A formatted list of matching entries, or a message if nothing was found.
    """
    try:
        results = await search_knowledge(query, k=max_results)
        if not results:
            return "No matching entries found in the knowledge base."
        return "\n\n".join(f"#{r.id}: {r.content}" for r in results)
    except Exception as e:
        return f"Error searching knowledge base: {e}"
