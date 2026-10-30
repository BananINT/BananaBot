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

from typing import Any, Literal

import discord

from bananabot.context import named_blob, tag, truncate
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

MAX_SNIPPET_CHARS = 500

DiscordMediaFilter = Literal["", "image", "file", "link"]


async def search_discord(
    query: str = "",
    channel: str = "",
    author: str = "",
    has: DiscordMediaFilter = "",
    pinned_only: bool = False,
    limit: int = MAX_RESULTS,
) -> str:
    """Search Discord messages using Discord's search tool filters.

    Passive search tool to locate messages across channels, authors, attachments, and pinned messages.

    Args:
        query: Text or keywords to search for in messages.
        channel: Specific channel name or ID to search in (defaults to the current channel).
        author: Filter by author display name or username.
        has: Filter for messages containing specific media: 'file', 'image', or 'link'.
        pinned_only: If True, only search among pinned messages in the channel (Discord pins).
        limit: Max matches to return (default: 20, max: 50).
    """
    from bananabot.tools.discord_context import current, history_body, requester_can_read

    ctx = current()
    guild = ctx.guild
    if ctx.channel is None:
        return "Error: no channel to search from here."

    target = ctx.channel
    if channel:
        if guild is None:
            return "Error: this isn't happening in a server, so there's no other channel to search."
        needle = channel.strip().lstrip("#").lower()
        found = discord.utils.find(
            lambda c: c.name.lower() == needle, guild.text_channels
        ) or discord.utils.find(
            lambda c: needle in c.name.lower(), guild.text_channels
        ) or (
            guild.get_channel(int(needle)) if needle.isdigit() else None
        )
        if found is None:
            return f"No channel matching '{channel}' in {guild.name}."
        target = found

    if not await requester_can_read(target, history=True):
        return "Error: the requester cannot read messages in that channel."

    try:
        want = max(1, min(int(limit), 50))
    except (TypeError, ValueError):
        want = MAX_RESULTS

    query_l = (query or "").strip().lower()
    author_l = (author or "").strip().lower()
    has_l = (has or "").strip().lower()

    matches: list[str] = []

    try:
        if pinned_only:
            raw_messages = await target.pins()
        else:
            raw_messages = [m async for m in target.history(limit=MESSAGE_SCAN_LIMIT)]
    except discord.Forbidden:
        return f"Error: no permission to read messages in {getattr(target, 'name', 'that channel')}."
    except Exception as exc:
        log.warning(f"search_discord failed reading messages: {exc}")
        return f"Error searching Discord messages: {exc}"

    for message in raw_messages:
        if author_l and author_l not in message.author.display_name.lower() and author_l not in message.author.name.lower():
            continue

        body = history_body(message)
        if query_l and query_l not in body.lower():
            continue

        # Check `has` filter
        if has_l:
            if has_l in ("image", "picture", "photo"):
                if not any((a.content_type or "").startswith("image/") or a.filename.lower().endswith((".png", ".jpg", ".jpeg", ".gif", ".webp")) for a in message.attachments):
                    continue
            elif has_l in ("file", "attachment", "doc", "pdf"):
                if not message.attachments:
                    continue
            elif has_l in ("link", "url"):
                if "http://" not in body and "https://" not in body:
                    continue

        if not body and not message.attachments:
            continue

        snippet = truncate(body, MAX_SNIPPET_CHARS) or "(no text — attachment only)"
        # The same empty pairs the window uses, so the ids work with recall_attachment.
        extra = "".join(" " + named_blob(a).render() for a in message.attachments)
        pin_tag = " 📌" if message.pinned else ""
        matches.append(f"<M {message.id} {message.author.display_name}{pin_tag}>{snippet}{extra}</M>")
        if len(matches) >= want:
            break

    if not matches:
        where = f"#{target.name}" if getattr(target, "name", None) else "this channel"
        filter_desc = []
        if query:
            filter_desc.append(f"query '{query}'")
        if author:
            filter_desc.append(f"author '{author}'")
        if has:
            filter_desc.append(f"has '{has}'")
        if pinned_only:
            filter_desc.append("pinned only")
        desc_str = f" matching {', '.join(filter_desc)}" if filter_desc else ""
        return f"No messages found in {where}{desc_str}."

    return tag(
        "MESSAGES",
        "\n".join(matches),
        channel=getattr(target, "name", ""),
        count=str(len(matches)),
    )


# Alias for backwards compatibility
search_messages = search_discord


def _describe_member(member: discord.abc.User) -> str:
    nick = getattr(member, "display_name", member.name)
    return f"{nick} (@{member.name}, id {member.id}, ping tag: <@{member.id}>)"


async def find_member(query: str) -> str:
    """
    Look up a server member by display name, nickname, or user ID to get their profile and mention tag (<@USER_ID>).

    Returns their display name, username, and ID. To find messages or statements by this user, call search_messages with author.

    Args:
        query: Display name prefix, nickname prefix, or numeric Discord user ID.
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


async def find_channel(query: str) -> str:
    """
    Resolve a channel in this server by name or numeric id — to get its clickable
    Discord link tag (<#CHANNEL_ID>).

    Args:
        query: Channel name (with or without leading #) or numeric channel id.
    """
    from bananabot.tools.discord_context import current

    guild = current().guild
    if guild is None:
        return "Error: this isn't happening in a server, so there are no channels to search."

    query = (query or "").strip().lstrip("#")
    if not query:
        return "Error: no channel name or id given."

    def _format_channel(c: Any) -> str:
        ctype = str(getattr(c, "type", "")).lower()
        type_label = ""
        if "voice" in ctype:
            type_label = " [Voice]"
        elif "stage" in ctype:
            type_label = " [Stage]"
        elif "forum" in ctype:
            type_label = " [Forum]"
        elif "news" in ctype or "announcement" in ctype:
            type_label = " [Announcements]"
        elif "thread" in ctype:
            type_label = " [Thread]"
        return f"#{getattr(c, 'name', '')}{type_label} (<#{getattr(c, 'id', '')}>)"

    if query.isdigit():
        channel = guild.get_channel(int(query)) or getattr(guild, "get_thread", lambda _: None)(int(query))
        if channel is not None:
            return tag("CHANNEL", _format_channel(channel))

    query_lower = query.lower()
    pool = list(guild.channels) + list(getattr(guild, "threads", []))
    matches = [
        c
        for c in pool
        if query_lower in getattr(c, "name", "").lower()
        and not isinstance(c, getattr(discord, "CategoryChannel", ()))
    ]
    if not matches:
        return f"No channel matching '{query}' in {guild.name}."

    results = [_format_channel(c) for c in matches[:MAX_RESULTS]]
    return tag("CHANNELS", "\n".join(results))


async def find_role(query: str) -> str:
    """
    Resolve a role in this server by name or numeric id — to get its Discord mention tag (<@&ROLE_ID>).

    Args:
        query: Role name (with or without leading @) or numeric role id.
    """
    from bananabot.tools.discord_context import current

    guild = current().guild
    if guild is None:
        return "Error: this isn't happening in a server, so there are no roles to search."

    query = (query or "").strip().lstrip("@")
    if not query:
        return "Error: no role name or id given."

    if query.isdigit():
        role = guild.get_role(int(query))
        if role is not None:
            return tag("ROLE", f"@{role.name} (<@&{role.id}>)")

    query_lower = query.lower()
    matches = [
        r
        for r in guild.roles
        if query_lower in r.name.lower() and not r.is_default()
    ]
    if not matches:
        return f"No role matching '{query}' in {guild.name}."

    results = [f"@{r.name} (<@&{r.id}>)" for r in matches[:MAX_RESULTS]]
    return tag("ROLES", "\n".join(results))
