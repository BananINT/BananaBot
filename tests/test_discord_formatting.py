from __future__ import annotations

import re
from datetime import datetime, timezone

import pytest

from bananabot.pipeline.context import clean_bot_message
from bananabot.platform.discord.mentions import resolve_discord_mentions
from bananabot.rendering.markdown_text import (
    ensure_closed_markdown,
    strip_horizontal_rules,
    unescape_ansi_blocks,
)
from bananabot.rendering.reply_footer import FOOTER_DELIMITER, get_footer_text, get_message_footer
from bananabot.platform.discord.tools.search_tools import find_channel, find_member, find_role
from bananabot.tools.time_tools import get_current_time, get_timestamp


class FakeMember:
    def __init__(
        self,
        user_id: int,
        name: str,
        display_name: str | None = None,
        global_name: str | None = None,
    ) -> None:
        self.id = user_id
        self.name = name
        self.display_name = display_name or name
        self.global_name = global_name


class FakeRole:
    def __init__(self, role_id: int, name: str) -> None:
        self.id = role_id
        self.name = name

    def is_default(self) -> bool:
        return self.name == "@everyone"


class FakeChannel:
    def __init__(self, channel_id: int, name: str) -> None:
        self.id = channel_id
        self.name = name


class FakeGuild:
    def __init__(self) -> None:
        self.name = "TestServer"
        self.members = [
            FakeMember(1001, "alice", "Alice Wonder"),
            FakeMember(1002, "bob", "Bob the Builder"),
        ]
        self.channels = [
            FakeChannel(2001, "general"),
            FakeChannel(2002, "announcements"),
        ]
        self.roles = [
            FakeRole(3001, "@everyone"),
            FakeRole(3002, "Admin"),
            FakeRole(3003, "Developer"),
        ]

    def get_channel(self, channel_id: int):
        for c in self.channels:
            if c.id == channel_id:
                return c
        return None

    def get_role(self, role_id: int):
        for r in self.roles:
            if r.id == role_id:
                return r
        return None

    def get_member(self, member_id: int):
        for m in self.members:
            if m.id == member_id:
                return m
        return None


# ── 1. resolve_discord_mentions ───────────────────────────────────────────────

def test_resolve_mentions_users():
    guild = FakeGuild()
    guild.members.append(FakeMember(1003, "charlie_handle", "Charlie Nick", global_name="Charlie Global"))
    text = "Hello <@Alice Wonder>, <@bob>, and <@Charlie Global>, please meet <@unknown_person> and <@9999>!"
    resolved = resolve_discord_mentions(text, guild)
    assert "<@1001>" in resolved
    assert "<@1002>" in resolved
    assert "<@1003>" in resolved
    assert "<@unknown_person>" in resolved
    assert "<@9999>" in resolved


def test_resolve_mentions_unrecognized_snowflake():
    guild = FakeGuild()
    requester = FakeMember(296340937758736384, "mixcraftio")

    # 1. Hallucinated snowflake with requester known in extra_users resolves to real requester ping
    text = "Hello <@1439955148280565785> and <@1001>!"
    resolved_with_requester = resolve_discord_mentions(text, guild, extra_users=[requester])
    assert "<@1001>" in resolved_with_requester
    assert "<@296340937758736384>" in resolved_with_requester
    assert "1439955148280565785" not in resolved_with_requester

    # 2. Bare hallucinated snowflake (@1457809263681599498) resolves to real requester ping
    bare_text = "@1457809263681599498 wemap c'est note"
    resolved_bare = resolve_discord_mentions(bare_text, guild, extra_users=[requester])
    assert "<@296340937758736384> wemap c'est note" == resolved_bare.strip()
    assert "1457809263681599498" not in resolved_bare

    # 3. Without requester/extra_users, hallucinated snowflake is stripped completely
    resolved_no_extra = resolve_discord_mentions(text, guild, extra_users=None)
    assert "<@1001>" in resolved_no_extra
    assert "1439955148280565785" not in resolved_no_extra


def test_resolve_mentions_special_characters_and_parentheses():
    guild = FakeGuild()
    guild.members.append(FakeMember(5555, "flo_user", "Flo vice-primate (VP)"))

    # 1. Full display name with parentheses and punctuation
    text = "Amusez-vous bien avec @Flo vice-primate (VP) !"
    resolved = resolve_discord_mentions(text, guild)
    assert "<@5555>" in resolved
    assert "@Flo vice-primate (VP)" not in resolved

    # 2. Base name without parenthesized suffix
    text_base = "Amusez-vous bien avec @Flo vice-primate !"
    assert "<@5555>" in resolve_discord_mentions(text_base, guild)

    # 3. Unique first name
    text_short = "Amusez-vous bien avec @Flo !"
    assert "<@5555>" in resolve_discord_mentions(text_short, guild)


def test_resolve_mentions_channels_and_roles():
    guild = FakeGuild()
    text = "Check <#general> or ask <@&Admin> or <#9999> or <@&8888>."
    resolved = resolve_discord_mentions(text, guild)
    assert "<#2001>" in resolved
    assert "<@&3002>" in resolved
    assert "<#9999>" in resolved
    assert "<@&8888>" in resolved


def test_resolve_mentions_bare_channels():
    guild = FakeGuild()
    text = "Please discuss in #general or check #announcements. Do not touch #unknown or Issue #42."
    resolved = resolve_discord_mentions(text, guild)
    assert "<#2001>" in resolved
    assert "<#2002>" in resolved
    assert "#unknown" in resolved
    assert "#42" in resolved


def test_resolve_mentions_preserves_urls_and_markdown_headings():
    guild = FakeGuild()
    text = (
        "# Main Heading\n\n"
        "## Sub Heading\n\n"
        "See docs at https://example.com/#general and [guide](https://example.org/page#announcements).\n"
        "Also join #general."
    )
    resolved = resolve_discord_mentions(text, guild)
    assert "# Main Heading" in resolved
    assert "## Sub Heading" in resolved
    assert "https://example.com/#general" in resolved
    assert "https://example.org/page#announcements" in resolved
    assert "Also join <#2001>." in resolved


def test_resolve_mentions_unified_roles_and_chevrons():
    guild = FakeGuild()
    guild.roles.append(FakeRole(3004, "Admin Team"))
    text = (
        "Chevron role without amp: <@Developer>\n"
        "Chevron role with amp: <@&Developer>\n"
        "Bare role with amp: @&Developer\n"
        "Bare role without amp: @Developer\n"
        "Multi-word bare role: @Admin Team\n"
        "Multi-word chevron role: <@Admin Team>\n"
    )
    resolved = resolve_discord_mentions(text, guild)
    assert "Chevron role without amp: <@&3003>" in resolved
    assert "Chevron role with amp: <@&3003>" in resolved
    assert "Bare role with amp: <@&3003>" in resolved
    assert "Bare role without amp: <@&3003>" in resolved
    assert "Multi-word bare role: <@&3004>" in resolved
    assert "Multi-word chevron role: <@&3004>" in resolved


def test_resolve_mentions_no_guild_with_extra_users():
    extra = [FakeMember(1001, "alice", "Alice Wonder")]
    text = "Hello <@Alice Wonder> in DM with <@unknown>"
    resolved = resolve_discord_mentions(text, None, extra_users=extra)
    assert "<@1001>" in resolved
    assert "<@unknown>" in resolved


def test_resolve_mentions_bare_users_and_roles():
    guild = FakeGuild()
    guild.members.append(FakeMember(1003, "charlie_handle", "Charlie Nick", global_name="Charlie Global"))
    text = "Yo @bob, @Alice Wonder, and @Charlie Global, please check with @Admin or @Developer!"
    resolved = resolve_discord_mentions(text, guild)
    assert "<@1002>" in resolved
    assert "<@1001>" in resolved
    assert "<@1003>" in resolved
    assert "<@&3002>" in resolved
    assert "<@&3003>" in resolved


def test_resolve_mentions_preserves_code_and_emails():
    guild = FakeGuild()
    text = (
        "Email support@example.com.\n"
        "Check `@bob` decorator.\n"
        "```python\n@Admin\ndef foo(): pass\n```\n"
        "Hello @everyone and @here!\n"
        "Real mention @bob."
    )
    resolved = resolve_discord_mentions(text, guild)
    assert "support@example.com" in resolved
    assert "`@bob`" in resolved
    assert "@Admin\ndef foo(): pass" in resolved
    assert "@everyone" in resolved
    assert "@here" in resolved
    assert "Real mention <@1002>." in resolved


def test_strip_horizontal_rules():
    raw = (
        "Section 1\n\n"
        "---\n\n"
        "Section 2\n"
        "***\n"
        "Section 3\n"
        "___\n"
        "Section 4"
    )
    cleaned = strip_horizontal_rules(raw)
    assert "---" not in cleaned
    assert "***" not in cleaned
    assert "___" not in cleaned
    assert "Section 1" in cleaned
    assert "Section 2" in cleaned
    assert "Section 3" in cleaned
    assert "Section 4" in cleaned


def test_strip_horizontal_rules_preserves_code_blocks():
    raw = (
        "Heading\n"
        "---\n"
        "```yaml\n"
        "---\n"
        "title: test\n"
        "---\n"
        "```\n"
        "---\n"
        "Footer"
    )
    cleaned = strip_horizontal_rules(raw)
    assert "```yaml\n---\ntitle: test\n---\n```" in cleaned
    assert cleaned.startswith("Heading\n")
    assert cleaned.endswith("Footer")


# ── 2. unescape_ansi_blocks ───────────────────────────────────────────────────

def test_unescape_ansi_blocks():
    raw = "```ansi\n\\u001b[31mRed\\u001b[0m and \\033[32mGreen\\e[0m\n```"
    unescaped = unescape_ansi_blocks(raw)
    assert "\x1b[31mRed\x1b[0m" in unescaped
    assert "\x1b[32mGreen\x1b[0m" in unescaped


def test_unescape_ansi_outside_block():
    raw = "Here is text \\u001b[31m outside ```python\nprint('\\u001b')\n```"
    assert unescape_ansi_blocks(raw) == raw


# ── 3. ensure_closed_markdown ─────────────────────────────────────────────────

def test_ensure_closed_markdown_spoilers_and_underlines():
    assert ensure_closed_markdown("||secret") == "||secret||"
    assert ensure_closed_markdown("||secret||") == "||secret||"
    assert ensure_closed_markdown("__under") == "__under__"
    assert ensure_closed_markdown("~~strike") == "~~strike~~"
    assert ensure_closed_markdown("```python\nprint(1)") == "```python\nprint(1)\n```"
    assert ensure_closed_markdown("**bold") == "**bold**"
    assert ensure_closed_markdown("*italic") == "*italic*"


# ── 4. FOOTER_DELIMITER & Subtext Preservation ────────────────────────────────

def test_clean_bot_message_preserves_subtext():
    # Model generates subtext with footnotes
    reply = (
        "Here is the main response.\n"
        "-# Note: This is an important footnote\n"
        "And here is following discussion after footnote."
    )
    cleaned = clean_bot_message(reply)
    assert "-# Note: This is an important footnote" in cleaned
    assert "And here is following discussion after footnote." in cleaned


def test_clean_bot_message_strips_harness_footer():
    footer = get_message_footer("gpt-4o", tokens=120)
    assert FOOTER_DELIMITER in footer
    reply = f"Here is the answer.\n-# Subtext footnote{footer}"
    cleaned = clean_bot_message(reply)
    assert "-# Subtext footnote" in cleaned
    assert "gpt-4o" not in cleaned
    assert "120 tok" not in cleaned


@pytest.mark.parametrize("vision", [False, True])
@pytest.mark.parametrize("reasoning", ["", "thought"])
@pytest.mark.parametrize("tools", [[], [{"type": "call"}]])
@pytest.mark.parametrize("standalone", [False, True])
def test_all_current_footer_badges_are_stripped(vision, reasoning, tools, standalone):
    footer = get_message_footer(
        "org/model-name:Q4", used_vision=vision, reasoning=reasoning,
        tool_events=tools, tokens=838,
    )
    text = footer.lstrip("\n") if standalone else f"Answer.{footer}"
    assert clean_bot_message(text) == ("" if standalone else "Answer.")


@pytest.mark.parametrize("footer", [
    "-# 💭🧰 aztek/unsloth/gemma-4-E4B-it-qat-GGUF • 🍌 BananaBot Default • 838 tok • 44.3 tok/s",
    "-# 👁️💭 model/provider • 12 tok",
    "-# 🧰 model/provider • 12 tok",
    "-# 💬 gpt-4o",
    "-# ⚙️ model • 12 tok",
    "-# 模型/provider • persona • 12 tok",
    "-# 120 tok • 10 tok/s",
    "-# \u200b\u2060💭🧰 model • 120 tok",
])
def test_legacy_footer_lines_are_stripped_at_start_or_after_text(footer):
    assert clean_bot_message(footer) == ""
    assert clean_bot_message(f"Answer.\r\n{footer}\r\nMore answer.") == "Answer.\r\nMore answer."


def test_footer_removal_preserves_following_text_and_normal_subtext():
    footer = get_message_footer("gpt-4o", tokens=120)
    assert clean_bot_message(f"Answer.{footer}\n-# Note: read this.\nMore text.") == (
        "Answer.\n-# Note: read this.\nMore text."
    )
    assert clean_bot_message("-# 💬 Comments welcome") == "-# 💬 Comments welcome"
    assert clean_bot_message("-# word • another word") == "-# word • another word"


@pytest.mark.parametrize("fence", ["```", "~~~", "````"])
def test_footer_examples_in_code_are_preserved(fence):
    footer = get_message_footer("gpt-4o", tokens=120).lstrip("\n")
    example = f"{fence}text\n{footer}\n-# 💭 model • 12 tok\n{fence}"
    assert clean_bot_message(example) == example


@pytest.mark.parametrize("notice", [
    "-# ✂️ *Response reached token limit. React with ▶️ to continue.*",
    "-# ✂️ *Response reached output token limit.*",
])
def test_token_limit_notice_without_attribution_footer_is_stripped(notice):
    assert clean_bot_message(notice) == ""
    assert clean_bot_message(f"Answer.\n{notice}") == "Answer."


def test_get_footer_text_with_persona():
    from bananabot.knowledge.persona_manager import DEFAULT_PERSONA, SERIOUS_PERSONA

    # 1. With Persona dataclass
    footer_default = get_footer_text("gpt-4o", tokens=120, persona=DEFAULT_PERSONA)
    assert "gpt-4o" in footer_default
    assert DEFAULT_PERSONA.display_label in footer_default
    assert "120 tok" in footer_default

    footer_serious = get_footer_text("claude-3-5", tokens=250, persona=SERIOUS_PERSONA)
    assert "⚡ BananaBot Serious" in footer_serious

    # 2. With string persona label
    footer_str = get_footer_text("gpt-4o", persona="🎭 Custom Persona")
    assert "🎭 Custom Persona" in footer_str

    # 3. Without persona (None)
    footer_none = get_footer_text("gpt-4o", tokens=50, persona=None)
    assert "gpt-4o" in footer_none
    assert "BananaBot" not in footer_none
    assert "50 tok" in footer_none


# ── 5. time_tools ─────────────────────────────────────────────────────────────

def test_get_current_time():
    res = get_current_time("UTC")
    assert "unix:" in res
    assert "<t:" in res


def test_get_timestamp_now_and_relative():
    ts_now = get_timestamp("now", style="R")
    assert ts_now.startswith("<t:")
    assert ts_now.endswith(":R>")

    ts_rel = get_timestamp("in 2 hours", style="f")
    assert ts_rel.startswith("<t:")
    assert ts_rel.endswith(":f>")

    # Check unix timestamp inside
    match = re.search(r"<t:(\d+):f>", ts_rel)
    assert match is not None
    future_unix = int(match.group(1))
    now_unix = int(datetime.now(timezone.utc).timestamp())
    assert future_unix >= now_unix + 7100


def test_get_timestamp_raw_unix():
    assert get_timestamp("1700000000", style="d") == "<t:1700000000:d>"


def test_get_timestamp_reads_how_people_say_times(monkeypatch):
    """"Tomorrow 3pm", "next friday" and "2 hours 30 minutes" used to error,
    and "8pm" for someone in Paris was silently read as UTC."""
    from zoneinfo import ZoneInfo
    from bananabot.tools import time_tools

    # Friday 2026-12-11 10:00 UTC.
    fixed = datetime(2026, 12, 11, 10, 0, tzinfo=timezone.utc)
    monkeypatch.setattr(time_tools, "_now", lambda tz: fixed.astimezone(tz))

    def unix(when: str, tz: str = "UTC") -> int:
        match = re.fullmatch(r"<t:(\d+):f>", get_timestamp(when, timezone=tz))
        assert match, get_timestamp(when, timezone=tz)
        return int(match.group(1))

    def at(*args, tz: str = "UTC") -> int:
        return int(datetime(*args, tzinfo=ZoneInfo(tz)).timestamp())

    base = int(fixed.timestamp())
    assert unix("in 2 hours 30 minutes") == base + 9000
    assert unix("2h30m") == base + 9000
    assert unix("1.5 hours") == base + 5400
    assert unix("tomorrow 15:00", "Europe/Paris") == at(2026, 12, 12, 15, 0, tz="Europe/Paris")
    assert unix("8pm", "Europe/Paris") == at(2026, 12, 11, 20, 0, tz="Europe/Paris")
    assert unix("friday 20:00") == at(2026, 12, 11, 20, 0)
    assert unix("next friday 20:00") == at(2026, 12, 18, 20, 0)
    assert unix("8pm EST") == at(2026, 12, 11, 20, 0, tz="America/New_York")
    assert get_timestamp("8pm", timezone="Mars/Olympus").startswith("Error")


# ── 6. search_tools (find_channel, find_role, find_member) ────────────────────

@pytest.mark.asyncio
async def test_find_channel():
    from bananabot.platform.discord.request import bind_discord as bind
    guild = FakeGuild()
    channel = FakeChannel(2001, "general")
    channel.guild = guild
    with bind(None, channel):
        res = await find_channel("general")
        assert "<#2001>" in res
        res_by_id = await find_channel("2002")
        assert "<#2002>" in res_by_id


@pytest.mark.asyncio
async def test_find_role():
    from bananabot.platform.discord.request import bind_discord as bind
    guild = FakeGuild()
    channel = FakeChannel(2001, "general")
    channel.guild = guild
    with bind(None, channel):
        res = await find_role("Admin")
        assert "<@&3002>" in res
        res_by_id = await find_role("3003")
        assert "<@&3003>" in res_by_id


@pytest.mark.asyncio
async def test_find_member():
    from bananabot.platform.discord.request import bind_discord as bind
    guild = FakeGuild()
    async def mock_query(query, limit):
        return [m for m in guild.members if m.name.startswith(query.lower()) or m.display_name.lower().startswith(query.lower())]
    guild.query_members = mock_query
    channel = FakeChannel(2001, "general")
    channel.guild = guild
    with bind(None, channel):
        res = await find_member("Alice")
        assert "<@1001>" in res
        res_by_id = await find_member("1002")
        assert "<@1002>" in res_by_id
