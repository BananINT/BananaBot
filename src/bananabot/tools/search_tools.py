"""
tools/search_tools.py — reaching across the server instead of just scrolling.

context.py hands the model a fixed ambient window (config.
default_context_messages) — good for a conversation, useless for "what did
Alice say about the deploy last week", "who is @some_id" or "list the
channels and summarise #announcements". These tools go and get it:

  - search_discord: a bounded scan of one channel's history (or of every
    channel the requester can read), filtered by words, author, attachment
    kind, pins and a before/after bound. Discord's bot API has no
    server-side search endpoint — that's a client-only feature — so this
    pages the history and filters in memory, capped so a broad query can't
    turn into minutes of paging. With no filters at all it simply reads the
    channel further back, which is what recall_history used to do.
  - read_message: one message by link or id, with what it replied to.
  - find_in_server: resolve a member's, channel's or role's name, id or mention
    to the thing it means — or, with an empty query, list what there is.

The outputs of one are valid inputs to the next: find_in_server's `<#id>` is
a channel= for search_discord, its `<@id>` an author=, and every
search hit carries the link read_message takes. A chain like "find the
channel, then read what was said in it" depends on that.

All are read-only, stay inside the guild the request came from (see
discord_context.bind), and check the requester could read a channel
themselves before reading it on their behalf.
"""
from __future__ import annotations

import asyncio
import re
import unicodedata
from datetime import datetime, timedelta, timezone
from typing import Any, Callable, Literal

import discord

from bananabot.platform.capabilities import only_on, requires
from bananabot.context import named_blob, tag, truncate
from bananabot.log import get_logger

log = get_logger(__name__)

# How many messages a single-channel scan pages through looking for matches:
# ten of Discord's 100-message pages, a few seconds — well inside the tool
# timeout. The result says how far back it got, so a model that needs more
# can page on with `before`.
MESSAGE_SCAN_LIMIT = 1000

# A server-wide scan (channel="all") reads this many of the most recently
# active channels, this deep each, concurrently.
ALL_CHANNELS_LIMIT = 15
ALL_CHANNELS_DEPTH = 200

# Matches returned to the model, and members returned by a lookup. A
# result meant to be skimmed and relayed, not pasted.
MAX_RESULTS = 20
MAX_LISTED = 50

MAX_SNIPPET_CHARS = 500

DiscordMediaFilter = Literal["", "image", "file", "link"]

_MENTION_ID = re.compile(r"^<[@#][!&]?(\d+)>$")
_MESSAGE_LINK = re.compile(
    r"discord(?:app)?\.com/channels/(\d+|@me)/(\d+)(?:/(\d+))?"
)
_RELATIVE = re.compile(r"^(\d+)\s*([mhdw])$")


# ── Parsing what the model passes ────────────────────────────────────────────

def _fold(text: str) -> str:
    """Lower-case, accents off: "Déploiement" finds "deploiement"."""
    decomposed = unicodedata.normalize("NFKD", text or "")
    return "".join(c for c in decomposed if not unicodedata.combining(c)).casefold()


def _terms(query: str) -> list[str]:
    """Quoted phrases stay whole; every other word is its own term."""
    phrases = re.findall(r'"([^"]+)"', query or "")
    rest = re.sub(r'"[^"]+"', " ", query or "")
    return [_fold(t) for t in phrases + rest.split() if t.strip()]


def _snowflake(spec: str) -> int | None:
    """An id out of `123`, `<#123>`, `<@!123>`, `<@&123>` or a message link."""
    spec = (spec or "").strip()
    if spec.isdigit():
        return int(spec)
    if m := _MENTION_ID.match(spec):
        return int(m.group(1))
    return None


def _id_of(spec: str) -> int | None:
    """A user/role/channel id from a mention or a bare snowflake — never a short number."""
    found = _snowflake(spec.strip())
    return found if found is not None and len(str(found)) >= 15 else None


def _parse_bound(spec: str) -> discord.Object | datetime | None:
    """A before/after bound: a message id or link, a date, or "3d"/"12h" ago."""
    spec = (spec or "").strip()
    if not spec:
        return None
    if m := _MESSAGE_LINK.search(spec):
        if m.group(3):
            return discord.Object(id=int(m.group(3)))
    if spec.isdigit() and len(spec) >= 15:
        return discord.Object(id=int(spec))
    if m := _RELATIVE.match(spec.lower()):
        amount, unit = int(m.group(1)), m.group(2)
        delta = {"m": timedelta(minutes=amount), "h": timedelta(hours=amount),
                 "d": timedelta(days=amount), "w": timedelta(weeks=amount)}[unit]
        return datetime.now(timezone.utc) - delta
    try:
        when = datetime.fromisoformat(spec.replace("Z", "+00:00"))
    except ValueError:
        return None
    return when if when.tzinfo else when.replace(tzinfo=timezone.utc)


def _author_matcher(spec: str) -> Callable[[Any], bool] | None:
    """A predicate for `author=`: an id or <@id> exactly, otherwise a name."""
    spec = (spec or "").strip()
    if not spec:
        return None
    wanted_id = _id_of(spec)
    if wanted_id is not None:
        return lambda a: getattr(a, "id", None) == wanted_id
    spec = spec.lstrip("@")
    needle = _fold(spec)

    def matches(author: Any) -> bool:
        names = (
            getattr(author, "display_name", ""), getattr(author, "name", ""),
            getattr(author, "global_name", "") or "", getattr(author, "nick", "") or "",
        )
        return any(needle in _fold(n) for n in names if n)

    return matches


def _searchable_channels(guild: discord.Guild) -> list[Any]:
    """Every place in a guild that holds messages: text, voice text, threads."""
    pool: list[Any] = list(getattr(guild, "text_channels", []))
    pool += list(getattr(guild, "voice_channels", []))
    pool += list(getattr(guild, "threads", []))
    return pool


def _resolve_channel(guild: discord.Guild, spec: str) -> Any | None:
    """A channel or thread from a name, `#name`, `<#id>`, id or message link."""
    spec = (spec or "").strip()
    if m := _MESSAGE_LINK.search(spec):
        spec = m.group(2)
    cid = _snowflake(spec)
    if cid is not None:
        found = guild.get_channel(cid) if hasattr(guild, "get_channel") else None
        if found is None and hasattr(guild, "get_thread"):
            found = guild.get_thread(cid)
        if found is not None:
            return found
    needle = _fold(spec.lstrip("#"))
    pool = _searchable_channels(guild)
    return (
        discord.utils.find(lambda c: _fold(c.name) == needle, pool)
        or discord.utils.find(lambda c: needle in _fold(c.name), pool)
    )


# ── Rendering a hit ──────────────────────────────────────────────────────────

def _when(message: Any) -> str:
    created = getattr(message, "created_at", None)
    return created.strftime("%Y-%m-%d %H:%M UTC") if isinstance(created, datetime) else ""


def _hit_head(message: Any, *, where: str = "") -> str:
    attrs = []
    if getattr(message, "pinned", False):
        attrs.append("📌")
    if where:
        attrs.append(f"in={where}")
    if when := _when(message):
        attrs.append(f"at={when.replace(' ', '_')}")
    if url := getattr(message, "jump_url", None):
        attrs.append(f"link={url}")
    return "<M " + " ".join([str(message.id), message.author.display_name, *attrs]) + ">"


def _render_hit(message: Any, *, where: str = "") -> str:
    from bananabot.platform.discord.request import history_body

    body = history_body(message)
    snippet = truncate(body, MAX_SNIPPET_CHARS) or "(no text — attachment only)"
    # The same empty pairs the window uses, so the ids work with recall_attachment.
    extra = "".join(" " + named_blob(a).render() for a in message.attachments)
    return f"{_hit_head(message, where=where)}{snippet}{extra}</M>"


def _has_media(message: Any, body: str, has: str) -> bool:
    if has in ("image", "picture", "photo"):
        return any(
            (a.content_type or "").startswith("image/")
            or a.filename.lower().endswith((".png", ".jpg", ".jpeg", ".gif", ".webp"))
            for a in message.attachments
        )
    if has in ("file", "attachment", "doc", "pdf"):
        return bool(message.attachments)
    if has in ("link", "url"):
        return "http://" in body or "https://" in body
    return True


async def _read(channel: Any, *, limit: int, before: Any, after: Any) -> list[Any]:
    kwargs: dict[str, Any] = {"limit": limit}
    if before is not None:
        kwargs["before"] = before
    if after is not None:
        kwargs["after"] = after
        # discord.py returns oldest-first when `after` is set; newest-first reads better.
        kwargs["oldest_first"] = False
    return [m async for m in channel.history(**kwargs)]


# ── search_discord ───────────────────────────────────────────────────────────

@only_on("discord")
@requires("History")
async def search_discord(
    query: str = "",
    channel: str = "",
    author: str = "",
    has: DiscordMediaFilter = "",
    pinned_only: bool = False,
    before: str = "",
    after: str = "",
    limit: int = MAX_RESULTS,
) -> str:
    """Search or read Discord messages in this server, newest first.

    Every word of `query` must appear (any order, case and accents ignored;
    "quote a phrase" to keep it together); "a OR b" matches either. With no query and no filters it
    simply reads the channel further back than your window — pass the oldest
    id you have as `before` to keep paging. Each hit has an id, time and link.

    Args:
        query: Words to look for. Empty to list messages matching the other filters.
        channel: Channel name, <#id>, id or message link (default: this channel). "all" scans the most active channels you can read.
        author: Display name, username, <@id> or user id of who wrote it.
        has: Only messages containing 'image', 'file' or 'link'.
        pinned_only: Only pinned messages of the channel.
        before: Only older than this: message id/link, date (2026-01-31) or age ("3d", "12h").
        after: Only newer than this: message id/link, date or age ("2w").
        limit: Max matches to return (default 20, max 50).
    """
    from bananabot.platform.discord.request import current_discord as current, history_body, note_messages, requester_can_read

    ctx = current()
    guild = ctx.guild
    if ctx.channel is None:
        return "Error: no channel to search from here."

    try:
        want = max(1, min(int(limit), 50))
    except (TypeError, ValueError):
        want = MAX_RESULTS

    before_bound = _parse_bound(before)
    after_bound = _parse_bound(after)
    if before and before_bound is None:
        return f"Error: couldn't read before='{before}' — use a message id/link, a date like 2026-01-31, or an age like 3d."
    if after and after_bound is None:
        return f"Error: couldn't read after='{after}' — use a message id/link, a date like 2026-01-31, or an age like 3d."

    spec = (channel or "").strip()
    server_wide = spec.lower() in ("all", "*", "everywhere", "server")
    targets: list[Any]
    if server_wide:
        if guild is None:
            return "Error: this isn't happening in a server, so there's nothing else to search."
        candidates = sorted(
            _searchable_channels(guild),
            key=lambda c: getattr(c, "last_message_id", 0) or 0,
            reverse=True,
        )
        targets = []
        for c in candidates:
            if len(targets) >= ALL_CHANNELS_LIMIT:
                break
            if await requester_can_read(c, history=True):
                targets.append(c)
        if not targets:
            return "Error: the requester can't read any channel here."
    else:
        target = ctx.channel
        if spec:
            if guild is None:
                return "Error: this isn't happening in a server, so there's no other channel to search."
            target = _resolve_channel(guild, spec)
            if target is None:
                return f"No channel matching '{channel}' in {guild.name}. Call find_in_server with kind 'channel' and no query to list them."
        if not await requester_can_read(target, history=True):
            return "Error: the requester cannot read messages in that channel."
        targets = [target]

    # "a OR b" matches either side; within a side every word must appear.
    alternatives = [t for t in (_terms(part) for part in re.split(r"\s+OR\s+|\s*\|\s*", query or "")) if t]
    terms = [t for alt in alternatives for t in alt]
    author_ok = _author_matcher(author)
    has_l = (has or "").strip().lower()
    depth = ALL_CHANNELS_DEPTH if server_wide else MESSAGE_SCAN_LIMIT

    async def scan(target: Any) -> tuple[Any, list[Any]] | str:
        try:
            if pinned_only:
                return target, list(await target.pins())
            return target, await _read(target, limit=depth, before=before_bound, after=after_bound)
        except discord.Forbidden:
            return f"no permission to read #{getattr(target, 'name', '?')}"
        except Exception as exc:
            log.warning(f"search_discord failed reading {getattr(target, 'name', '?')}: {exc}")
            return f"couldn't read #{getattr(target, 'name', '?')}: {exc}"

    scanned = await asyncio.gather(*(scan(t) for t in targets))
    problems = [r for r in scanned if isinstance(r, str)]
    batches = [r for r in scanned if not isinstance(r, str)]
    if not batches and problems:
        return f"Error searching Discord messages: {problems[0]}"

    matches: list[tuple[Any, Any]] = []
    total_read = 0
    oldest: Any = None
    for target, messages in batches:
        total_read += len(messages)
        for message in messages:
            if oldest is None or message.id < oldest.id:
                oldest = message
            if author_ok and not author_ok(message.author):
                continue
            body = history_body(message)
            if not body and not message.attachments:
                continue
            if alternatives:
                haystack = _fold(body + " " + " ".join(a.filename for a in message.attachments))
                if not any(all(t in haystack for t in alt) for alt in alternatives):
                    continue
            if has_l and not _has_media(message, body, has_l):
                continue
            matches.append((target, message))

    matches.sort(key=lambda pair: pair[1].id, reverse=True)
    shown = matches[:want]

    coverage = f"read {total_read} message(s)"
    if oldest is not None and (when := _when(oldest)):
        coverage += f" back to {when} (oldest id {oldest.id})"
    if problems:
        coverage += "; skipped: " + "; ".join(problems[:3])

    if not shown:
        filters = []
        if query:
            filters.append(f"words '{query}'")
        if author:
            filters.append(f"author '{author}'")
        if has:
            filters.append(f"has '{has}'")
        if pinned_only:
            filters.append("pinned only")
        where = "the server" if server_wide else f"#{getattr(targets[0], 'name', 'this channel')}"
        desc = f" matching {', '.join(filters)}" if filters else ""
        hint = ""
        if query and len(terms) > 1:
            hint = " Try fewer or different words."
        elif not pinned_only and total_read >= depth:
            hint = " Page further back with before=<oldest id>."
        return f"No messages found in {where}{desc} ({coverage}).{hint}"

    note_messages(m for _, m in shown)
    lines = [
        _render_hit(m, where=f"#{getattr(t, 'name', '')}" if server_wide else "")
        for t, m in shown
    ]
    more = f"; {len(matches) - len(shown)} more not shown" if len(matches) > len(shown) else ""
    return tag(
        "MESSAGES",
        "\n".join(lines),
        channel="all" if server_wide else getattr(targets[0], "name", ""),
        count=str(len(shown)),
        note=f"newest first; {coverage}{more}",
    )


# Alias for backwards compatibility
search_messages = search_discord


# ── read_message ─────────────────────────────────────────────────────────────

@only_on("discord")
@requires("History")
async def read_message(link: str) -> str:
    """Read one Discord message in full from its link or id, with what it replied to.

    Use for a message link someone pasted, or a hit from search_discord you
    need in full.

    Args:
        link: A discord.com/channels/… message link, or a message id from this channel.
    """
    from bananabot.platform.discord.request import current_discord as current, history_body, note_messages, requester_can_read

    ctx = current()
    if ctx.channel is None:
        return "Error: no channel to read from here."
    link = (link or "").strip()
    channel: Any = ctx.channel
    message_id: int | None = None
    if m := _MESSAGE_LINK.search(link):
        if not m.group(3):
            return "Error: that's a channel link, not a message link. Use search_discord with channel=<that link>."
        message_id = int(m.group(3))
        if ctx.guild is not None:
            if m.group(1) != str(ctx.guild.id):
                return "Error: that message is in another server, which this request can't read."
            channel = _resolve_channel(ctx.guild, m.group(2))
            if channel is None:
                return "Error: can't see that channel."
    else:
        message_id = _snowflake(link)
    if message_id is None:
        return "Error: pass a message link or a numeric message id."
    if not await requester_can_read(channel, history=True):
        return "Error: the requester cannot read messages in that channel."
    try:
        message = await channel.fetch_message(message_id)
    except discord.NotFound:
        return f"No message {message_id} in #{getattr(channel, 'name', 'this channel')}."
    except discord.HTTPException as exc:
        return f"Error reading message {message_id}: {exc}"

    parts = []
    parent = getattr(getattr(message, "reference", None), "resolved", None)
    note_messages([message, parent] if isinstance(parent, discord.Message) else [message])
    if isinstance(parent, discord.Message):
        parts.append("replying to: " + _render_hit(parent))
    body = history_body(message) or "(no text)"
    extra = "".join(" " + named_blob(a).render() for a in message.attachments)
    parts.append(f"{_hit_head(message)}{truncate(body, 8000)}{extra}</M>")
    return tag("MESSAGE", "\n".join(parts), channel=getattr(channel, "name", ""))


# ── catch_up ─────────────────────────────────────────────────────────────────
#
# /tldr for the model: "what did I miss", "recap #dev today", "summarise the
# debate", "patch notes from this week". The window holds a dozen messages;
# paging back twenty at a time through search to summarise three hundred is
# fifteen calls and usually abandoned halfway. This reads the whole stretch
# in one call as a compact log, sized to the model's context, and leaves the
# summarising to the model that is answering — in its own voice and language,
# shaped by what was actually asked.

CATCH_UP_DEFAULT = 150  # when there's no "since" to go by
CATCH_UP_MIN_MISSED = 5  # a requester's message closer than this isn't "when they left"
CATCH_UP_DEFAULT_CHARS = 60_000  # ~15k tokens, when the context length is unknown
CATCH_UP_CONTEXT_SHARE = 0.4  # of the context, at ~4 chars/token (context.estimate_tokens)
CATCH_UP_LINE_CAPS = (600, 250, 120)  # tightened in turn until the log fits
CATCH_UP_SERVER_DEPTH = 200  # per channel, for channel="all"


def _catch_up_budget() -> int:
    from bananabot.model_profiles import context_length

    length = context_length()
    if length and length > 0:
        return max(8_000, int(length * CATCH_UP_CONTEXT_SHARE) * 4)
    return CATCH_UP_DEFAULT_CHARS


def _log_line(message: Any, cap: int, *, dated: bool) -> str:
    from bananabot.platform.discord.request import history_body

    created = getattr(message, "created_at", None)
    stamp = ""
    if isinstance(created, datetime):
        stamp = created.strftime("%m-%d %H:%M " if dated else "%H:%M ")
    body = " ".join(history_body(message).split())
    if len(body) > cap:
        body = body[:cap].rstrip() + "…"
    extra = "".join(" " + named_blob(a).render() for a in message.attachments)
    return f"{stamp}{message.author.display_name}: {body}{extra}".rstrip()


def _fit_log(messages: list[Any], budget: int) -> tuple[list[str], int]:
    """Lines for `messages` (oldest first) within `budget` characters, and how
    many of the oldest had to be left out when even the tightest cap didn't fit."""
    first, last = getattr(messages[0], "created_at", None), getattr(messages[-1], "created_at", None)
    dated = isinstance(first, datetime) and isinstance(last, datetime) and first.date() != last.date()
    lines: list[str] = []
    for cap in CATCH_UP_LINE_CAPS:
        lines = [_log_line(m, cap, dated=dated) for m in messages]
        if sum(len(line) + 1 for line in lines) <= budget:
            return lines, 0
    kept: list[str] = []
    used = 0
    for line in reversed(lines):
        if used + len(line) + 1 > budget:
            break
        kept.append(line)
        used += len(line) + 1
    kept.reverse()
    return kept, len(lines) - len(kept)


async def _read_until_requester_left(channel: Any, requester_id: int, anchor: int) -> list[Any]:
    """Newest first, stopping at the message `catch_up` will cut at — so "what
    did I miss" after an hour away is one page, not ten, of history."""
    out: list[Any] = []
    others = 0
    async for m in channel.history(limit=MESSAGE_SCAN_LIMIT):
        out.append(m)
        if m.id == anchor:
            continue
        if requester_id and getattr(m.author, "id", None) == requester_id:
            if others >= CATCH_UP_MIN_MISSED:
                break
        else:
            others += 1
            if not requester_id and others >= CATCH_UP_DEFAULT:
                break
    return out


def _worth_logging(message: Any) -> bool:
    from bananabot.platform.discord.request import history_body

    return bool(history_body(message).strip() or message.attachments)


@only_on("discord")
@requires("History")
async def catch_up(channel: str = "", since: str = "", count: int = 0) -> str:
    """Read a long stretch of a channel in one call, to summarise or recap it.

    Use for "what did I miss", "tldr", "recap #dev today", "summarise this debate",
    "who decided what", or writing notes/patch notes from what was said. Returns a
    compact time-stamped log, oldest first; you write the summary from it.

    Args:
        channel: Channel name, <#id>, id or link (default: this channel). "all" for the most active channels you can read.
        since: Where to start: message id/link, date (2026-01-31) or age ("12h", "2d"). Empty = since the requester last spoke there.
        count: The last N messages instead of `since` (max 1000).
    """
    from bananabot.platform.discord.request import current_discord as current, note_messages, requester_can_read

    ctx = current()
    guild = ctx.guild
    if ctx.channel is None:
        return "Error: no channel to read from here."

    bound = _parse_bound(since)
    if since and bound is None:
        return f"Error: couldn't read since='{since}' — use a message id/link, a date like 2026-01-31, or an age like 12h."
    try:
        wanted = max(0, min(int(count or 0), MESSAGE_SCAN_LIMIT))
    except (TypeError, ValueError):
        wanted = 0

    spec = (channel or "").strip()
    if spec.lower() in ("all", "*", "everywhere", "server"):
        if guild is None:
            return "Error: this isn't happening in a server."
        return await _catch_up_server(guild, bound, ctx)

    target = ctx.channel
    if spec:
        if guild is None:
            return "Error: this isn't happening in a server, so there's no other channel to read."
        target = _resolve_channel(guild, spec)
        if target is None:
            return f"No channel matching '{channel}' in {guild.name}. Call find_in_server with kind 'channel' and no query to list them."
    if not await requester_can_read(target, history=True):
        return "Error: the requester cannot read messages in that channel."

    anchor = ctx.anchor_message_id
    try:
        if wanted:
            read = await _read(target, limit=wanted + 1, before=None, after=None)
            how = f"last {wanted} messages"
        elif bound is not None:
            read = await _read(target, limit=MESSAGE_SCAN_LIMIT, before=None, after=bound)
            how = f"since {since}"
        else:
            read = await _read_until_requester_left(target, ctx.requester_id, anchor)
            how = ""
    except discord.Forbidden:
        return f"Error: no permission to read #{getattr(target, 'name', '?')}."
    except Exception as exc:
        log.warning(f"catch_up failed reading {getattr(target, 'name', '?')}: {exc}")
        return f"Error reading #{getattr(target, 'name', '?')}: {exc}"

    newest_first = [m for m in read if m.id != anchor]
    if not wanted and bound is None:
        # Since the requester last spoke — but not their own "hey" a minute
        # ago: only a message with a few others after it marks when they left.
        cut: int | None = None
        others = 0
        for i, m in enumerate(newest_first):
            if ctx.requester_id and getattr(m.author, "id", None) == ctx.requester_id:
                if others >= CATCH_UP_MIN_MISSED:
                    cut = i
                    break
            else:
                others += 1
        if cut is not None:
            newest_first = newest_first[:cut]
            how = "since the requester's last message"
        else:
            newest_first = newest_first[:CATCH_UP_DEFAULT]
            how = f"last {len(newest_first)} messages (the requester hadn't spoken recently)"
    elif wanted:
        newest_first = newest_first[:wanted]

    messages = [m for m in reversed(newest_first) if _worth_logging(m)]
    where = getattr(target, "name", "this channel")
    if not messages:
        return f"Nothing to catch up on in #{where} ({how or 'no messages'})."

    lines, omitted = _fit_log(messages, _catch_up_budget())
    note_messages(messages[omitted:])
    reached_limit = bound is not None and not wanted and len(read) >= MESSAGE_SCAN_LIMIT
    notes = [f"{len(lines)} messages, {how}, oldest first"]
    if omitted:
        notes.append(
            f"the oldest {omitted} didn't fit; read them with search_discord before={messages[omitted].id}"
        )
    if reached_limit:
        notes.append(f"stopped at {MESSAGE_SCAN_LIMIT} messages; older ones since then not read")
    return tag("CHANNEL_LOG", "\n".join(lines), channel=str(where), note="; ".join(notes))


async def _catch_up_server(guild: Any, bound: Any, ctx: Any) -> str:
    from bananabot.platform.discord.request import note_messages, requester_can_read

    if bound is None:
        bound = datetime.now(timezone.utc) - timedelta(days=1)
    candidates = sorted(
        _searchable_channels(guild), key=lambda c: getattr(c, "last_message_id", 0) or 0, reverse=True
    )
    targets = []
    for c in candidates:
        if len(targets) >= ALL_CHANNELS_LIMIT:
            break
        if await requester_can_read(c, history=True):
            targets.append(c)

    async def scan(target: Any) -> tuple[Any, list[Any]]:
        try:
            read = await _read(target, limit=CATCH_UP_SERVER_DEPTH, before=None, after=bound)
        except Exception as exc:
            log.info(f"catch_up skipped #{getattr(target, 'name', '?')}: {exc}")
            return target, []
        return target, [m for m in reversed(read) if m.id != ctx.anchor_message_id and _worth_logging(m)]

    scanned = [(t, ms) for t, ms in await asyncio.gather(*(scan(t) for t in targets)) if ms]
    if not scanned:
        return "Nothing new in the channels you can read since then."
    scanned.sort(key=lambda pair: len(pair[1]), reverse=True)
    share = _catch_up_budget() // len(scanned)
    sections = []
    for target, messages in scanned:
        lines, omitted = _fit_log(messages, share)
        note_messages(messages[omitted:])
        head = f"## #{getattr(target, 'name', '?')} — {len(messages)} message(s)"
        if omitted:
            head += f", oldest {omitted} not shown"
        sections.append(head + "\n" + "\n".join(lines))
    return tag(
        "CHANNEL_LOG", "\n\n".join(sections), channel="all",
        note=f"{len(scanned)} active channel(s), busiest first, oldest message first in each",
    )


# ── find_member / find_channel / find_role ───────────────────────────────────

def _describe_member(member: discord.abc.User) -> str:
    nick = getattr(member, "display_name", member.name)
    return f"{nick} (@{member.name}, id {member.id}, ping tag: <@{member.id}>)"


@only_on("discord")
@requires("Directory")
async def find_in_server(kind: Literal["member", "channel", "role"], query: str = "") -> str:
    """
    Look up a member, channel or role of this server by name, id or mention, to get
    its tag: <@USER_ID>, <#CHANNEL_ID> or <@&ROLE_ID>. A role also says who has it
    ("who are the mods?"). An empty query lists them all.

    Pass a member to search_discord as author, or a channel as channel, to read
    what they said or what is in it.

    Args:
        kind: What to look for.
        query: Its name (with or without @ or #), id or mention tag. Empty to list all.
    """
    look = {"member": find_member, "channel": find_channel, "role": find_role}.get(kind)
    if look is None:
        return "Error: kind must be member, channel or role."
    return await look(query)


async def find_member(query: str = "") -> str:
    """
    Look up server members by display name, nickname, username, id or <@mention>,
    to get their profile and mention tag (<@USER_ID>). Empty query lists members.

    To find what someone said, pass the result to search_discord as author.

    Args:
        query: Name or nickname prefix, numeric user id or <@id>. Empty to list members.
    """
    from bananabot.platform.discord.request import current_discord as current

    guild = current().guild
    if guild is None:
        return "Error: this isn't happening in a server, so there's no member list to search."

    query = (query or "").strip()
    if not query.startswith("<"):
        query = query.lstrip("@")
    if not query:
        known = [m for m in getattr(guild, "members", []) if not getattr(m, "bot", False)]
        if not known:
            return "No member list is cached here; search by a name instead."
        listed = "\n".join(_describe_member(m) for m in known[:MAX_LISTED])
        more = f"\n…and {len(known) - MAX_LISTED} more" if len(known) > MAX_LISTED else ""
        return tag("MEMBERS", listed + more, note="members seen recently; not necessarily everyone")

    member_id = _snowflake(query)
    if member_id is not None:
        member = guild.get_member(member_id)
        if member is None:
            try:
                member = await guild.fetch_member(member_id)
            except discord.NotFound:
                return f"No member with id {member_id} in {guild.name}."
            except discord.HTTPException as exc:
                return f"Error looking up id {member_id}: {exc}"
        return tag("MEMBER", _describe_member(member))

    try:
        matches = await guild.query_members(query=query, limit=MAX_RESULTS)
    except discord.HTTPException as exc:
        return f"Error searching members: {exc}"

    if not matches:
        # query_members is prefix-only; a cached substring match catches "smith" in "John Smith".
        needle = _fold(query)
        matches = [
            m for m in getattr(guild, "members", [])
            if needle in _fold(getattr(m, "display_name", "")) or needle in _fold(m.name)
        ][:MAX_RESULTS]
    if not matches:
        return f"No member matching '{query}' in {guild.name}."

    return tag("MEMBERS", "\n".join(_describe_member(m) for m in matches))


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
    category = getattr(getattr(c, "category", None), "name", "")
    under = f" in {category}" if category else ""
    topic = getattr(c, "topic", None)
    about = f" — {truncate(topic, 100)}" if isinstance(topic, str) and topic else ""
    return f"#{getattr(c, 'name', '')}{type_label} (<#{getattr(c, 'id', '')}>){under}{about}"


async def find_channel(query: str = "") -> str:
    """
    Resolve a channel or thread in this server by name, id or <#id> — to get its
    clickable link tag (<#CHANNEL_ID>). Empty query lists every channel.

    Pass the result to search_discord as channel to read what's in it.

    Args:
        query: Channel name (with or without #), numeric id or <#id>. Empty to list all channels.
    """
    from bananabot.platform.discord.request import current_discord as current

    guild = current().guild
    if guild is None:
        return "Error: this isn't happening in a server, so there are no channels to search."

    query = (query or "").strip()
    pool = [
        c for c in list(guild.channels) + list(getattr(guild, "threads", []))
        if not isinstance(c, getattr(discord, "CategoryChannel", ()))
    ]
    if not query:
        listed = [_format_channel(c) for c in pool[:MAX_LISTED]]
        more = f"\n…and {len(pool) - MAX_LISTED} more" if len(pool) > MAX_LISTED else ""
        return tag("CHANNELS", "\n".join(listed) + more)

    cid = _snowflake(query)
    if cid is not None:
        channel = guild.get_channel(cid) or getattr(guild, "get_thread", lambda _: None)(cid)
        if channel is not None:
            return tag("CHANNEL", _format_channel(channel))

    needle = _fold(query.lstrip("#"))
    matches = [c for c in pool if needle in _fold(getattr(c, "name", ""))]
    if not matches:
        return f"No channel matching '{query}' in {guild.name}. Call find_in_server with kind 'channel' and no query to list them."

    results = [_format_channel(c) for c in matches[:MAX_RESULTS]]
    return tag("CHANNELS", "\n".join(results))


async def find_role(query: str = "") -> str:
    """
    Resolve a role in this server by name, id or <@&id> — its mention tag
    (<@&ROLE_ID>) and, when one role matches, who has it ("who are the mods?").
    Empty query lists every role.

    Args:
        query: Role name (with or without @), numeric id or <@&id>. Empty to list all roles.
    """
    from bananabot.platform.discord.request import current_discord as current

    guild = current().guild
    if guild is None:
        return "Error: this isn't happening in a server, so there are no roles to search."

    def _format_role(r: Any) -> str:
        members = getattr(r, "members", None)
        count = f", {len(members)} member(s) cached" if isinstance(members, list) and members else ""
        return f"@{r.name} (<@&{r.id}>{count})"

    query = (query or "").strip()
    if not query.startswith("<"):
        query = query.lstrip("@")
    roles = [r for r in guild.roles if not r.is_default()]
    if not query:
        return tag("ROLES", "\n".join(_format_role(r) for r in roles[:MAX_LISTED]))

    def _with_members(r: Any) -> str:
        # "Who are the mods?" is the usual reason to look a role up: one
        # match lists who holds it (from the member cache), not just a count.
        members = [m for m in (getattr(r, "members", None) or []) if not getattr(m, "bot", False)]
        body = _format_role(r)
        if members:
            shown = ", ".join(f"{m.display_name} (<@{m.id}>)" for m in members[:MAX_LISTED])
            more = f", and {len(members) - MAX_LISTED} more" if len(members) > MAX_LISTED else ""
            body += f"\nMembers: {shown}{more}"
        return body

    rid = _snowflake(query)
    if rid is not None:
        role = guild.get_role(rid)
        if role is not None:
            return tag("ROLE", _with_members(role))

    needle = _fold(query)
    matches = [r for r in roles if needle in _fold(r.name)]
    if not matches:
        return f"No role matching '{query}' in {guild.name}."
    exact = [r for r in matches if _fold(r.name) == needle]
    if len(exact) == 1 or len(matches) == 1:
        return tag("ROLE", _with_members((exact or matches)[0]))

    return tag("ROLES", "\n".join(_format_role(r) for r in matches[:MAX_RESULTS]))
