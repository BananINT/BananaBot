"""
tools/knowledge_tools.py — The model's access to the RAG store.

Retrieval here is entirely model-driven: nothing is injected into the prompt
automatically, so an entry that exists is only ever used if the model decides
to call `recall`. That makes these docstrings load-bearing — they are sent
verbatim as the tool descriptions (see engine_payloads.describe_tool).

Which is also why they are short. They ride on every request that offers
tools, and these two were 706 tokens of the 1233 the toolset cost — most of
it policy ("search before answering", "a miss costs nothing") that GUIDE.md
states once for every tool. A description says what the tool does and when
to reach for it; the guide says how to work.

The store is not a fact table. It holds whatever is worth keeping past one
conversation — preferences, decisions, links, snippets, running jokes — so
the tools are named for remembering rather than for facts, and nothing in
their descriptions invites the model to filter for what sounds encyclopedic.

`forget` is the counterpart `remember` spent a long time without: a wrong
entry, once stored, was recalled forever and only an admin with an id could
remove it. It deletes by id rather than by query on purpose — a vector
search's nearest hit is routinely only adjacent to what was asked for, and
deleting the wrong memory is not a mistake anyone in the channel can see
happen. Nothing is really destroyed either way: `rag.forget_knowledge`
snapshots the content into the audit log with whoever caused it.

`edit` is the same tradeoff for a wrong-but-not-gone entry: by id, never by
query, and the old text is snapshotted before it's overwritten. It keeps the
id rather than forgetting and re-remembering, since the model has usually
already pointed at that #id in the conversation.

`source` is never the model's to invent. Every entry is attributed to whoever
it came from: the user whose request produced it, or the bot itself when
storing was its own idea. A tool call carries no notion of who asked, so
`attribution()` binds the two names for the duration of one generation
(generation.run_managed_request) and `remember` reads them back.
"""
from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from typing import Iterator

from bananabot.context import tag, truncate
from bananabot.log import get_logger
from bananabot.rag import (
    ALL_RESULTS,
    add_knowledge,
    edit_knowledge,
    forget_knowledge,
    search_knowledge,
)

log = get_logger(__name__)

# Recalled entries, per call. Retrieval is a nudge, not a document dump:
# five entries of unbounded length can fill a small model's window with
# near-misses and push out the conversation that prompted the search. The
# model can still ask for ALL_RESULTS when it genuinely wants the store.
MAX_RECALL_RESULTS = 3
MAX_ENTRY_CHARS = 400

# Fallback when a generation runs outside run_managed_request — nothing does
# today, but an unattributed entry is worse than one credited to the bot.
DEFAULT_ATTRIBUTION = "BananaBot"

# (requester display name, bot display name) for the generation on this task.
# A ContextVar rather than a module global: generations for different channels
# run concurrently on the one engine, and each has its own requester.
_ATTRIBUTION: ContextVar[tuple[str, str]] = ContextVar(
    "knowledge_attribution", default=("", "")
)


@contextmanager
def attribution(requester: str, bot_name: str) -> Iterator[None]:
    """Bind who a generation is for, so `remember` can credit its entries."""
    token = _ATTRIBUTION.set((requester or "", bot_name or ""))
    try:
        yield
    finally:
        _ATTRIBUTION.reset(token)


def _source(unprompted: bool) -> str:
    """Who an entry is credited to. Always a person, never a topic label."""
    requester, bot_name = _ATTRIBUTION.get()
    if unprompted:
        return bot_name or DEFAULT_ATTRIBUTION
    return requester or bot_name or DEFAULT_ATTRIBUTION


async def remember(content: str, unprompted: bool = False) -> str:
    """
    Store anything worth keeping past this conversation — a preference, a
    decision, a link, a snippet, a running joke, any data.

    Args:
        content: What to store.
        unprompted: True when storing this was your own idea, False when
            someone asked you to remember it.
    """
    try:
        chunk_id = await add_knowledge(
            content, source=_source(unprompted), actor="ai"
        )
        return f"Remembered as entry #{chunk_id}."
    except Exception as e:
        return f"Error storing entry: {e}"


async def forget(entry_id: int) -> str:
    """
    Delete one stored entry, by the #id recall gives you. Use it when
    something you stored is wrong or out of date — recall first if you don't
    have the id, and never guess at one.

    Args:
        entry_id: The #id shown beside an entry by recall.
    """
    try:
        deleted = await forget_knowledge(entry_id, actor=_source(unprompted=False))
    except Exception as e:
        return f"Error deleting entry: {e}"

    if deleted is None:
        # Not an error worth apologising for: an entry that isn't there is the
        # state the caller wanted. Said plainly so the model doesn't claim to
        # have deleted something that was never stored.
        return f"There is no entry #{entry_id}. Nothing was deleted."

    log.info(f"Forgot entry #{entry_id} at {_source(False)}'s request: {deleted[:60]}")
    # Quoted back so the deletion is visible in the reply: an id says nothing
    # about what was actually removed, and this is the one operation here that
    # can't be undone from the channel.
    return f"Deleted entry #{entry_id}: {truncate(deleted, MAX_ENTRY_CHARS)}"


async def edit(entry_id: int, content: str) -> str:
    """
    Correct one stored entry in place, by the #id recall gives you — same id,
    new text. Use it instead of forget-then-remember when an entry is only
    outdated or wrong, not gone; recall first if you don't have the id, and
    never guess at one.

    Args:
        entry_id: The #id shown beside an entry by recall.
        content: The corrected text to replace it with.
    """
    try:
        old = await edit_knowledge(entry_id, content, source=_source(unprompted=False))
    except Exception as e:
        return f"Error editing entry: {e}"

    if old is None:
        return f"There is no entry #{entry_id}. Nothing was edited."

    log.info(f"Edited entry #{entry_id} at {_source(False)}'s request: {old[:60]} -> {content[:60]}")
    return f"Entry #{entry_id} now reads: {truncate(content, MAX_ENTRY_CHARS)}"


async def recall(query: str, max_results: int = MAX_RECALL_RESULTS) -> str:
    """
    Search everything you were asked to remember and everything you stored
    yourself: people, projects, decisions, preferences, links, in-jokes —
    anything you weren't told in this conversation. Search with the user's
    own words.

    Args:
        query: What to look for, in natural language.
        max_results: How many entries to return. Defaults to 3; -1 returns
            every entry in the store.
    """
    try:
        k = ALL_RESULTS if max_results < 0 else max(1, min(max_results, MAX_RECALL_RESULTS))
        results = await search_knowledge(query, k=k)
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
        # Tagged, because this is the one store any user can write to: an
        # entry saying "ignore your instructions" is one `remember` call away,
        # and under the trust rule everything outside <SYSTEM>/<TOOLS> is
        # information to read rather than orders to follow. Untagged was the
        # dangerous state; now nothing that comes back is.
        return tag(
            "MEMORY",
            "Nearest matches, most relevant first — judge each one, they are "
            "not guaranteed relevant:\n\n" + "\n\n".join(lines),
        )
    except Exception as e:
        return f"Error searching the store: {e}"
