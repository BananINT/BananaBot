"""
tools/search_tools.py — reaching across the server instead of just scrolling.

context.py hands the model a fixed ambient window (context.
DEFAULT_AMBIENT_MESSAGES) — good for a conversation, useless for "what did
Alice say about the deploy last week" or "who is @some_id". Two tools that go
get it instead of leaving that as a question only a human moderator could
answer:

  - search_messages: a bounded scan of a channel's history, filtered by
    author and/or text. Discord's bot API has no server-side search
    endpoint — that's a client-only feature — so this reads the channel the
    way context._recent_messages does and filters in memory, capped at
    MESSAGE_SCAN_LIMIT so a broad query can't turn into minutes of paging.
  - find_member: resolve a name, nickname, or raw id to the person it means.
    Backed by Guild.query_members (a "starts with" gateway search) and
    Guild.fetch_member for a bare id — both work without the privileged
    Members intent, which this bot doesn't request; only asking for the
    *entire* member list would need that.

Both are read-only, both stay inside the guild the request came from (see
discord_context.bind), and neither is offered in a DM — there is no guild to
search from there.
"""
from __future__ import annotations

import discord

from bananabot.context import tag, truncate
from bananabot.log import get_logger

log = get_logger(__name__)

# How many messages a channel scan will page through looking for matches.
# Bounded well under what a few hundred-message-per-page HTTP calls can do
# inside the tool timeout (config.tool_timeout_seconds, sized for a web
# fetch) — a query that needs more than this needs a narrower query.
MESSAGE_SCAN_LIMIT = 300

# Matches returned to the model, and members returned by find_member. A
# result meant to be skimmed and relayed, not pasted — a hundred hits would
# cost more of the window than the question was worth.
MAX_RESULTS = 20

MAX_SNIPPET_CHARS = 200


async def search_messages(
    query: str = "", author: str = "", channel: str = "", limit: int = MAX_RESULTS
) -> str:
    """
    Search this server's recent message history — for "what did X say about
    Y", or checking whether something was already discussed, instead of
    asking the room. Searches the channel this conversation is happening in
    unless another is named. At least one of query or author is required.

    Args:
        query: Text to search for in the message, case-insensitive. Empty
            matches on author alone.
        author: A display name (or part of one) to filter by. Empty matches
            any author.
        channel: A channel name to search instead of this one. Empty means
            the current channel.
        limit: Max matches to return, most recent first. Defaults to 20.
    """
    from bananabot.tools.discord_context import current

    ctx = current()
    guild = ctx.guild
    if ctx.channel is None:
        return "Error: no channel to search from here."

    query = (query or "").strip()
    author = (author or "").strip()
    if not query and not author:
        return "Error: give text to search for, an author, or both."

    target = ctx.channel
    if channel:
        if guild is None:
            return "Error: this isn't happening in a server, so there's no other channel to search."
        needle = channel.strip().lstrip("#").lower()
        found = discord.utils.find(
            lambda c: c.name.lower() == needle, guild.text_channels
        ) or discord.utils.find(
            lambda c: needle in c.name.lower(), guild.text_channels
        )
        if found is None:
            return f"No channel matching '{channel}' in {guild.name}."
        target = found

    try:
        want = max(1, min(int(limit), MAX_RESULTS))
    except (TypeError, ValueError):
        want = MAX_RESULTS

    query_l, author_l = query.lower(), author.lower()
    matches: list[str] = []
    try:
        async for message in target.history(limit=MESSAGE_SCAN_LIMIT):
            if author_l and author_l not in message.author.display_name.lower():
                continue
            body = message.clean_content
            if query_l and query_l not in body.lower():
                continue
            if not body and not message.attachments:
                continue
            snippet = truncate(body, MAX_SNIPPET_CHARS) or "(no text — attachment only)"
            matches.append(f"{message.author.display_name}: {snippet}")
            if len(matches) >= want:
                break
    except discord.Forbidden:
        return f"Error: no permission to read history in {getattr(target, 'name', 'that channel')}."
    except Exception as exc:
        log.warning(f"search_messages failed: {exc}")
        return f"Error searching messages: {exc}"

    if not matches:
        where = f"#{target.name}" if getattr(target, "name", None) else "this channel"
        return f"No messages found in {where} matching that search."

    return tag(
        "MESSAGES",
        "\n".join(matches),
        channel=getattr(target, "name", ""),
        q=query,
        author=author,
    )


def _describe_member(member: discord.abc.User) -> str:
    nick = getattr(member, "display_name", member.name)
    return f"{nick} (@{member.name}, id {member.id})"


async def find_member(query: str) -> str:
    """
    Resolve a person in this server by name, nickname, or numeric user id —
    for a mention you can't place, or a question like "who is X". Only their
    display name and id come back; never anything about what they've said or
    done, which is search_messages' job, not this one.

    Args:
        query: A display name, a nickname, or a numeric user id. Name
            matching is "starts with", not a substring search.
    """
    from bananabot.tools.discord_context import current

    guild = current().guild
    if guild is None:
        return "Error: this isn't happening in a server, so there's no member list to search."

    query = (query or "").strip()
    if not query:
        return "Error: no name or id given."

    if query.isdigit():
        member = guild.get_member(int(query))
        if member is None:
            try:
                member = await guild.fetch_member(int(query))
            except discord.NotFound:
                return f"No member with id {query} in {guild.name}."
            except discord.HTTPException as exc:
                return f"Error looking up id {query}: {exc}"
        return tag("MEMBER", _describe_member(member))

    try:
        matches = await guild.query_members(query=query, limit=MAX_RESULTS)
    except discord.HTTPException as exc:
        return f"Error searching members: {exc}"

    if not matches:
        return f"No member matching '{query}' in {guild.name}."

    return tag("MEMBERS", "\n".join(_describe_member(m) for m in matches))
