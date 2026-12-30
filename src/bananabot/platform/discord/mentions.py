from __future__ import annotations

import re
from typing import Iterable

import discord


_CHEVRON_MENTION_RE = re.compile(r"<@([^>\n]+)>")
_CHEVRON_CHANNEL_RE = re.compile(r"<#([^>\n]+)>")
_BARE_CHANNEL_RE = re.compile(r"(?<![\w<#/&?=:;])#([a-zA-Z0-9_\-]+)\b")
_BARE_MENTION_RE = re.compile(r"(?<![\w<])@(&?[a-zA-Z0-9_\-]+(?:\.[a-zA-Z0-9_\-]+)*)\b")
_PROTECTED_SPLIT_RE = re.compile(r"(```[\s\S]*?(?:```|$)|`[^`\n]+`|https?://[^\s>]+)")


def resolve_discord_mentions(
    text: str,
    guild: discord.Guild | None,
    extra_users: Iterable[discord.abc.User] | None = None,
) -> str:
    """
    Resolve user, channel, and role mentions into Discord snowflake IDs.
    Handles both tag-style (<@name>, <@&role>, <#channel>) and bare mentions (@username, @role, #channel).
    Never modifies code blocks, inline code spans, or URLs.
    """
    if not text:
        return text

    if "<@" not in text and "<#" not in text and "@" not in text and "#" not in text:
        return text

    candidates: list[discord.abc.User] = []
    if guild is not None:
        candidates.extend(getattr(guild, "members", []))
    if extra_users:
        candidates.extend(u for u in extra_users if u is not None)

    guild_roles = list(getattr(guild, "roles", [])) if guild else []

    def _resolve_mention_target(val: str) -> str | None:
        raw = val.strip()
        is_role_hint = raw.startswith("&")
        clean = raw.lstrip("@&!").strip()
        if not clean:
            return None

        if clean.isdigit():
            uid = int(clean)
            if is_role_hint:
                return f"<@&{clean}>"
            if guild and guild.get_role(uid):
                return f"<@&{clean}>"
            is_known = (
                (guild and guild.get_member(uid) is not None)
                or any(getattr(u, "id", None) == uid for u in candidates)
            )
            if is_known or len(clean) < 17:
                return f"<@{clean}>"
            # Unrecognized snowflake (17+ digits): resolve to requester if available, else strip
            if extra_users:
                for u in extra_users:
                    if getattr(u, "id", None):
                        return f"<@{u.id}>"
            return ""

        needle = clean.lower()
        if needle in ("everyone", "here"):
            return None

        if is_role_hint:
            for role in guild_roles:
                if role.name.lower() == needle:
                    return f"<@&{role.id}>"
            for member in candidates:
                names = [member.name.lower(), member.display_name.lower()]
                disp = getattr(member, "display_name", "")
                base = re.sub(r"\s*[\(\[\{].*?[\)\]\}]\s*$", "", disp).strip().lower()
                if base and base != disp.lower():
                    names.append(base)
                global_name = getattr(member, "global_name", None)
                if global_name:
                    names.append(global_name.lower())
                if needle in names:
                    return f"<@{member.id}>"
            return None

        for member in candidates:
            names = [member.name.lower(), member.display_name.lower()]
            disp = getattr(member, "display_name", "")
            base = re.sub(r"\s*[\(\[\{].*?[\)\]\}]\s*$", "", disp).strip().lower()
            if base and base != disp.lower():
                names.append(base)
            global_name = getattr(member, "global_name", None)
            if global_name:
                names.append(global_name.lower())
            if needle in names:
                return f"<@{member.id}>"

        for role in guild_roles:
            if role.name.lower() == needle:
                return f"<@&{role.id}>"

        return None

    def _resolve_channel_val(val: str, *, from_tag: bool = False) -> str | None:
        clean = val.strip().lstrip("#")
        if not clean:
            return None

        if clean.isdigit():
            if from_tag:
                return f"<#{clean}>"
            if guild and guild.get_channel(int(clean)):
                return f"<#{clean}>"
            return None

        if not guild:
            return None

        needle = clean.lower()
        for channel in getattr(guild, "channels", []):
            if getattr(channel, "name", "").lower() == needle:
                return f"<#{channel.id}>"
        return None

    def _resolve_prose(chunk: str) -> str:
        # 1. Structured tags: <@...>, <#...>
        def _resolve_tag_mention(match: re.Match) -> str:
            res = _resolve_mention_target(match.group(1))
            return res if res is not None else match.group(0)

        def _resolve_tag_channel(match: re.Match) -> str:
            res = _resolve_channel_val(match.group(1), from_tag=True)
            return res if res is not None else match.group(0)

        chunk = _CHEVRON_MENTION_RE.sub(_resolve_tag_mention, chunk)
        chunk = _CHEVRON_CHANNEL_RE.sub(_resolve_tag_channel, chunk)

        # 2. Candidate display names, base names, global names, and role names
        names_to_replace: list[tuple[str, str]] = []
        first_word_counts: dict[str, int] = {}
        for m in candidates:
            disp = getattr(m, "display_name", "")
            if disp:
                words = disp.split()
                if len(words) > 1 and len(words[0]) >= 3:
                    w = words[0].lower()
                    first_word_counts[w] = first_word_counts.get(w, 0) + 1

        for m in candidates:
            disp = getattr(m, "display_name", "")
            if disp:
                names_to_replace.append((disp, f"<@{m.id}>"))
                # Base name without parenthesized or bracketed suffixes (e.g. "Flo vice-primate (VP)" -> "Flo vice-primate")
                base = re.sub(r"\s*[\(\[\{].*?[\)\]\}]\s*$", "", disp).strip()
                if base and base.lower() != disp.lower() and len(base) >= 2:
                    names_to_replace.append((base, f"<@{m.id}>"))
                # Unique first word if server display name is multi-word
                words = disp.split()
                if len(words) > 1 and len(words[0]) >= 3:
                    w = words[0]
                    if first_word_counts.get(w.lower()) == 1 and w.lower() != base.lower():
                        names_to_replace.append((w, f"<@{m.id}>"))

            gname = getattr(m, "global_name", None)
            if gname and gname.lower() != disp.lower():
                names_to_replace.append((gname, f"<@{m.id}>"))

            uname = getattr(m, "name", "")
            if uname and uname.lower() != disp.lower():
                names_to_replace.append((uname, f"<@{m.id}>"))

        for r in guild_roles:
            rname = getattr(r, "name", "")
            if rname and rname.lower() not in ("@everyone", "@here"):
                names_to_replace.append((rname, f"<@&{r.id}>"))

        names_to_replace.sort(key=lambda x: len(x[0]), reverse=True)
        for name, replacement in names_to_replace:
            pattern = rf"(?<![\w<])@&?{re.escape(name)}(?!\w)"
            chunk = re.sub(pattern, replacement, chunk, flags=re.IGNORECASE)

        # 3. Bare mentions: @username or @role
        def _resolve_bare_mention(match: re.Match) -> str:
            res = _resolve_mention_target(match.group(1))
            return res if res is not None else match.group(0)

        chunk = _BARE_MENTION_RE.sub(_resolve_bare_mention, chunk)

        # 4. Bare channels: #channel-name
        def _resolve_bare_channel(match: re.Match) -> str:
            res = _resolve_channel_val(match.group(1), from_tag=False)
            return res if res is not None else match.group(0)

        chunk = _BARE_CHANNEL_RE.sub(_resolve_bare_channel, chunk)
        return chunk

    parts = _PROTECTED_SPLIT_RE.split(text)
    for i in range(0, len(parts), 2):
        if parts[i]:
            parts[i] = _resolve_prose(parts[i])

    return "".join(parts)
