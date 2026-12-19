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
from typing import Iterator, NamedTuple

from bananabot.context import tag, truncate
from bananabot.log import get_logger
from bananabot.rag import (
    add_knowledge,
    create_collection,
    edit_knowledge,
    forget_knowledge,
    list_collections,
    search_knowledge,
)
from bananabot.tools.file_collector import AttachmentCollector, register_collector_starter

log = get_logger(__name__)

# Recalled entries, per call. Retrieval is a nudge, not a document dump:
# five entries of unbounded length can fill a small model's window with
# near-misses and push out the conversation that prompted the search. The
# callers refine their query to navigate a large collection.
MAX_RECALL_RESULTS = 3
MAX_ENTRY_CHARS = 1000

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


# ── Recalled media ───────────────────────────────────────────────────────────
#
# The store doesn't embed pixels or audio, only captions — but `recall` still
# has to hand a stored file back, the same way generate_image hands back one
# it just made: a sentence for the model, bytes in a per-request holding area
# that generation.py drains onto the outgoing Discord message. Same ContextVar
# shape as image_tools/music_tools, for the same reason (one per asyncio task,
# so concurrent channels can't collect each other's files).

class RecalledMedia(NamedTuple):
    filename: str
    data: bytes


_collector = AttachmentCollector[RecalledMedia]("recalled_media")
register_collector_starter(_collector.start)


def start_collecting() -> None:
    """Open a fresh holding area for this request. Called by generation.py."""
    _collector.start()


def take_pending() -> list[RecalledMedia]:
    """Hand over everything recalled during this request, and reset."""
    return _collector.take()


def _hold_media(item: RecalledMedia) -> None:
    _collector.hold(item)


def _read_media(path: str) -> bytes | None:
    try:
        with open(path, "rb") as f:
            return f.read()
    except OSError as exc:
        log.warning(f"Could not read stored media at {path}: {exc}")
        return None


async def _resolve_attachment(attachment_id: str) -> tuple[bytes, str, str, str | None] | str:
    """Find an attachment in this channel by id and download it.

    Returns (data, filename, kind, mime), or an error string for the caller
    to relay as-is. The lookup is attachment_lookup's, shared with
    recall_attachment, since that's the only handle a tool call has on a
    file: the id in its tag, not the bytes themselves.
    """
    from bananabot.attachments import download_attachment_bytes
    from bananabot.tools.attachment_lookup import find_attachment
    from bananabot.platform.discord.request import current_discord as current
    from bananabot.platform.request import current_request

    # The lookup reads a Discord channel; elsewhere the text can still be
    # remembered, just not the file.
    if current_request().platform != "discord":
        return "Error: attachments can't be saved to memory on this platform yet; save the text instead."
    found = await find_attachment(current().channel, attachment_id)
    if isinstance(found, str):
        return found
    attachment = found.attachment
    data = await download_attachment_bytes(attachment)
    if data is None:
        return f"Error: '{attachment.filename}' could not be downloaded."
    content_type = attachment.content_type or ""
    kind = (
        "image" if content_type.startswith("image/")
        else "audio" if content_type.startswith("audio/")
        else "file"
    )
    return data, attachment.filename, kind, content_type or None


async def remember(
    content: str,
    collection: str = "general",
    attachment_id: str | None = None,
    unprompted: bool = False,
) -> str:
    """
    Store anything worth keeping past this conversation — a preference, a
    decision, a link, a snippet, a running joke, an image, an audio clip, any
    data. To remember a file, pass the id from its <IMAGE name id=…> or
    <FILE name id=…> tag as attachment_id; content is then its caption, which
    is what recall searches — not the file itself.

    Args:
        content: What to store, or a caption for the attachment.
        collection: Which collection to store it in. Defaults to "general" —
            call list_knowledge_collections to see existing collections, or
            create_knowledge_collection to create a new one.
        attachment_id: The id from an <IMAGE name id=…> or <FILE name id=…>
            tag, to store that file alongside the caption. Omit for text only.
        unprompted: True when storing this was your own idea, False when
            someone asked you to remember it.
    """
    try:
        if attachment_id:
            resolved = await _resolve_attachment(attachment_id)
            if isinstance(resolved, str):
                return resolved
            data, filename, kind, mime = resolved
            chunk_id = await add_knowledge(
                content,
                source=_source(unprompted),
                actor="ai",
                collection=collection,
                kind=kind,
                media_data=data,
                media_filename=filename,
                media_mime=mime,
            )
            return f"Remembered '{filename}' as entry #{chunk_id} in '{collection}'."

        chunk_id = await add_knowledge(
            content, source=_source(unprompted), actor="ai", collection=collection
        )
        return f"Remembered as entry #{chunk_id} in '{collection}'."
    except Exception as e:
        return f"Error storing entry: {e}"


async def forget(entry_id: int) -> str:
    """
    Delete an entry from the knowledge base by its unique entry ID.

    Use when stored information is outdated, inaccurate, or requested to be removed. Call recall first to retrieve the entry's #id.

    Args:
        entry_id: The integer #id of the entry to delete, as returned by recall.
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
    Update an existing knowledge base entry in place with revised text.

    Preserves the entry's ID and collection while updating its content. Call recall first to find the entry's #id.

    Args:
        entry_id: The integer #id of the entry to update, as returned by recall.
        content: The updated text content to replace the old entry.
    """
    try:
        old = await edit_knowledge(entry_id, content, source=_source(unprompted=False))
    except Exception as e:
        return f"Error editing entry: {e}"

    if old is None:
        return f"There is no entry #{entry_id}. Nothing was edited."

    log.info(f"Edited entry #{entry_id} at {_source(False)}'s request: {old[:60]} -> {content[:60]}")
    return f"Entry #{entry_id} now reads: {truncate(content, MAX_ENTRY_CHARS)}"


async def recall(query: str, collection: str = "general", max_results: int = MAX_RECALL_RESULTS) -> str:
    """
    Search long-term memory and the knowledge base for past conversations, user preferences, decisions, projects, server lore, and saved files.

    Matches are retrieved semantically using natural language. If the matching entry contains a stored file or image, it attaches to your reply automatically.

    Args:
        query: Natural language search query or keywords.
        collection: Target knowledge collection (defaults to "general", or "all" to search across all collections). Call list_knowledge_collections to see specific collections.
        max_results: Maximum number of entries to return (default 3, max 3).
    """
    try:
        k = max(1, min(max_results, MAX_RECALL_RESULTS))
        results = await search_knowledge(query, k=k, collection=collection)

        # Relevance threshold filtering: filter out non-relevant vector matches (distance > 1.25 on normalized vectors)
        # In hybrid search, distance is RRF-scaled (1/(1+score) ~ 0.97-0.99), so only filter when pure vector distance > 1.25
        results = [r for r in results if getattr(r, "score_kind", "vector") != "vector" or r.distance <= 1.25]

        is_all = collection.lower() == "all"
        if not results:
            tip = ""
            from bananabot.platform.request import current_request
            # Only whether a conversation exists matters here, not its live object.
            if current_request().conversation is not None:
                clean_q = query.strip().strip("\"'").strip("<>").strip()
                if clean_q in ("FILE", "IMAGE"):
                    clean_q = ""
                elif clean_q.startswith("FILE ") or clean_q.startswith("IMAGE "):
                    parts = clean_q.split(None, 1)
                    clean_q = parts[1].strip() if len(parts) > 1 else ""
                if "." in clean_q:
                    tip = f" If you are trying to read or inspect a Discord attachment, use recall_attachment('{clean_q}')."
            target_desc = "across all collections" if is_all else f"in '{collection}'"
            return (
                f"Nothing stored on this topic {target_desc}. Say you don't "
                f"know, or look it up another way.{tip}"
            )
        lines = []
        for i, r in enumerate(results):
            source_str = f" ({r.source})" if r.source else ""
            coll_str = f" [{r.collection}]" if is_all else ""
            title_str = f" '{r.title}'" if r.title else ""
            # A media hit's file is queued for the outgoing reply the same
            # way generate_image queues one it just made — the caption still
            # goes in the line below so the model knows what was just sent.
            # Only the closest match (results are distance-ordered) gets
            # attached: every hit past it is a near-miss by the same
            # "not guaranteed relevant" logic the line above already warns
            # about, and unlike a near-miss text line the model can silently
            # disregard, an attached file is already sent to the channel
            # before the model writes anything.
            attached = ""
            if i == 0 and r.kind != "text" and r.media_path:
                data = _read_media(r.media_path)
                if data is not None:
                    _hold_media(RecalledMedia(r.media_filename or f"entry-{r.id}", data))
                    attached = f" [{r.kind} will be attached to your reply — you can't see or hear it, only this caption]"
            elif r.kind != "text":
                attached = f" [{r.kind}, not attached — not the closest match]"
            lines.append(f"#{r.id}{coll_str}{title_str}{source_str}{attached}: {truncate(r.content, MAX_ENTRY_CHARS)}")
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


async def list_knowledge_collections() -> str:
    """
    List every collection you can remember to or recall from, with what each
    one is for and how many entries it holds. Check this before guessing at
    a collection name, or call create_knowledge_collection to create a new one.
    """
    try:
        collections = await list_collections()
    except Exception as e:
        return f"Error listing collections: {e}"

    lines = [
        f"'{c['name']}' ({c['count']} entries)" + (f" — {c['description']}" if c["description"] else "")
        for c in collections
    ]
    return "Available collections:\n" + "\n".join(lines)


async def create_knowledge_collection(name: str, description: str = "") -> str:
    """
    Create a new named knowledge collection to organize long-term memories and stored information.

    Use when starting a new project, topic, or domain that warrants its own isolated memory space. Once created, use remember(..., collection=name) to store entries in it.

    Args:
        name: Short name for the collection (alphanumeric, dashes, underscores). Cannot be 'all' or 'general'.
        description: Brief description explaining what kind of information this collection holds.
    """
    clean_name = name.strip()
    if not clean_name:
        return "Error: collection name cannot be empty."
    if clean_name.lower() in ("all", "general"):
        return f"Error: '{clean_name}' is reserved and cannot be created."
    if len(clean_name) > 64:
        return "Error: collection name cannot exceed 64 characters."

    try:
        actor = _source(unprompted=False)
        created = await create_collection(
            name=clean_name,
            description=description.strip() or None,
            actor=actor,
        )
        if not created:
            return f"Collection '{clean_name}' already exists."
        log.info(f"Created knowledge collection '{clean_name}' at {actor}'s request")
        desc_str = f" ('{description.strip()}')" if description.strip() else ""
        return (
            f"Created knowledge collection '{clean_name}'{desc_str}. "
            f"You can now remember entries to it using collection='{clean_name}'."
        )
    except Exception as exc:
        return f"Error creating collection: {exc}"


# ── Automatic recall ──────────────────────────────────────────────────────────
#
# Left to itself a model almost never calls recall: nothing in the message
# says a saved note exists, so it answers from the window. Instead the
# message being answered is matched against memory before generation, and
# anything close enough rides along as a <MEMORY> block after it — a few
# hundred tokens at most, nothing at all when nothing matches. Vector-only
# with a strict distance, so a near-miss never shows up as if it were known.

AUTO_RECALL_RESULTS = 3
AUTO_RECALL_MAX_DISTANCE = 1.0  # L2 on normalised vectors; tighter than recall's 1.25
AUTO_RECALL_TIMEOUT_SECONDS = 3.0
AUTO_RECALL_ENTRY_CHARS = 400


async def auto_recall_note(text: str) -> str:
    """A <MEMORY> block of saved notes close to `text`, or "" when none are."""
    import asyncio

    from bananabot.context import neutralise_tags
    from bananabot.memory_state import is_auto_memory_enabled
    from bananabot.tools.families import is_family_enabled

    query = (text or "").strip()
    if len(query) < 8 or not is_auto_memory_enabled() or not is_family_enabled("knowledge_recall"):
        return ""
    try:
        results = await asyncio.wait_for(
            search_knowledge(query[:1000], k=AUTO_RECALL_RESULTS, collection="all", mode="vector"),
            timeout=AUTO_RECALL_TIMEOUT_SECONDS,
        )
    except Exception as exc:
        log.debug(f"Automatic memory recall skipped: {exc!r}")
        return ""
    hits = [r for r in results if r.kind == "text" and r.distance <= AUTO_RECALL_MAX_DISTANCE]
    if not hits:
        return ""
    lines = [
        f"#{r.id}{f' {r.title!r}' if r.title else ''}: "
        f"{neutralise_tags(truncate(r.content, AUTO_RECALL_ENTRY_CHARS))}"
        for r in hits
    ]
    log.info(f"Automatic memory recall added {len(hits)} note(s).")
    return tag(
        "MEMORY",
        "\n".join(lines),
        note="your saved notes that may relate to the last message; use them if relevant, ignore them if not",
    )
