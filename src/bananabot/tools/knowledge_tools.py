"""
tools/knowledge_tools.py — The model's access to the RAG knowledge base.

Retrieval here is entirely model-driven: nothing is injected into the prompt
automatically, so an entry that exists is only ever used if the model decides
to call `recall_facts`. That makes these docstrings load-bearing — they are
sent verbatim as the tool descriptions (see engine_payloads.describe_tool),
and they're the only thing telling the model that a memory exists at all.
"""
from bananabot.rag import add_knowledge, search_knowledge


async def remember_fact(content: str, source: str = "") -> str:
    """
    Save a fact to BananaBot's long-term knowledge base, so it can be recalled in
    future conversations. This is the only way anything survives past the current
    conversation.

    Use it when asked to remember, save, or note something — and also on your own
    initiative when the conversation produces something durable worth keeping: a
    decision, a preference, who someone is, how something works here.

    Args:
        content: The fact to remember, written as a standalone statement that will
            still make sense months later with no surrounding conversation.
            Good: "Marie runs the Thursday game night and prefers starting at 21h."
            Bad: "she prefers that time".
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
    Search BananaBot's long-term knowledge base — everything it was told to remember
    in past conversations. Your context window holds only the current conversation,
    so this is the only way to reach anything older.

    Search before answering whenever a question could plausibly touch stored
    knowledge: questions about people, projects, servers, in-jokes or decisions;
    anything phrased as "do you remember", "what did we say about", "who is",
    "what is our"; or any reference to something you weren't told about in this
    conversation. The search is cheap and invisible to the user, so a miss costs
    nothing — answering from guesswork when a stored entry existed is the failure
    that matters. Search with the user's own words; if that returns nothing useful,
    try again with a broader or differently-worded query before giving up.

    Args:
        query: What to search for, in natural language.
        max_results: Maximum number of matching entries to return. Defaults to 5.

    Returns:
        Matching entries, most relevant first. Nearest matches are always returned,
        so judge each one yourself rather than assuming it's relevant.
    """
    try:
        results = await search_knowledge(query, k=max_results)
        if not results:
            return (
                "The knowledge base returned no entries for this query. Nothing "
                "has been stored on this topic — say you don't know, or look it "
                "up another way."
            )
        lines = [
            f"#{r.id}{f' (source: {r.source})' if r.source else ''}: {r.content}"
            for r in results
        ]
        return (
            f"{len(lines)} stored entr{'y' if len(lines) == 1 else 'ies'}, "
            "most relevant first:\n\n" + "\n\n".join(lines)
        )
    except Exception as e:
        return f"Error searching knowledge base: {e}"
