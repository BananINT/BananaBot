"""
tools/knowledge_tools.py — The model's access to the RAG knowledge base.

Retrieval here is entirely model-driven: nothing is injected into the prompt
automatically, so an entry that exists is only ever used if the model decides
to call `recall_facts`. That makes these docstrings load-bearing — they are
sent verbatim as the tool descriptions (see engine_payloads.describe_tool).

Which is also why they are short. They ride on every request that offers
tools, and these two were 706 tokens of the 1233 the toolset cost — most of
it policy ("search before answering", "a miss costs nothing") that GUIDE.md
states once for every tool. A description says what the tool does and when
to reach for it; the guide says how to work.
"""
from bananabot.context import truncate
from bananabot.rag import add_knowledge, search_knowledge

# Recalled entries, per call. Retrieval is a nudge, not a document dump:
# five entries of unbounded length can fill a small model's window with
# near-misses and push out the conversation that prompted the search.
MAX_RECALL_RESULTS = 3
MAX_ENTRY_CHARS = 400


async def add_fact(content: str, source: str = "") -> str:
    """
    Remember something past this conversation. Nothing else survives it.

    Args:
        content: The fact, written to stand alone months later — "Marie runs
            Thursday game night, starts at 21h", not "she prefers that time".
        source: Optional label for where it came from (a username, a topic).
    """
    try:
        chunk_id = await add_knowledge(content, source=source or None, actor="ai")
        return f"Remembered as entry #{chunk_id}."
    except Exception as e:
        return f"Error storing fact: {e}"


async def recall_facts(query: str, max_results: int = MAX_RECALL_RESULTS) -> str:
    """
    Search what you were told to remember in past conversations.

    Covers people, projects, decisions, in-jokes, preferences — anything you
    weren't told in this conversation. Search with the user's own words.

    Args:
        query: What to look for, in natural language.
        max_results: How many entries to return. Defaults to 3.
    """
    try:
        results = await search_knowledge(
            query, k=min(max_results, MAX_RECALL_RESULTS)
        )
        if not results:
            return (
                "Nothing stored on this topic. Say you don't know, or look it "
                "up another way."
            )
        lines = [
            f"#{r.id}{f' ({r.source})' if r.source else ''}: "
            f"{truncate(r.content, MAX_ENTRY_CHARS)}"
            for r in results
        ]
        return (
            "Nearest matches, most relevant first — judge each one, they are "
            "not guaranteed relevant:\n\n" + "\n\n".join(lines)
        )
    except Exception as e:
        return f"Error searching knowledge base: {e}"
