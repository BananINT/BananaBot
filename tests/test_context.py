"""
Tests for context.py — assembly and budget.

These are the two things nothing else can check: a bad budget shows up as a
backend that accepts a request, generates nothing and never answers, and a
bad assembly shows up as a model that quietly answers from the wrong half of
the channel. Both look fine from the outside.

Everything here works on fake Discord objects, so no token, no network and
no model are involved.
"""
from __future__ import annotations

import os
from datetime import datetime, timedelta, timezone

import pytest

# config.py exits the process on a missing variable, and it's imported
# transitively by nearly everything. Satisfy it before the first import.
for _key in (
    "DISCORD_TOKEN",
    "SYSTEM_PROMPT",
    "TLDR_PROMPT",
    "TRANSLATE_PROMPT",
    "BANANA_REACTION_PROMPT",
    "SUMMARY_REACTION_PROMPT",
):
    os.environ.setdefault(_key, "x")
os.environ.setdefault("ADMIN_USER_ID", "1")

from bananabot import context  # noqa: E402
from bananabot.context import (  # noqa: E402
    AMBIENT_LINE_CHARS,
    ChatMessage,
    build_conversation,
    channel_transcript,
    clean_bot_message,
    fit_messages_to_context,
    response_reserve,
    tag,
)

BOT_ID = 999
BOT_NAME = "BananaBot"
_EPOCH = datetime(2026, 1, 1, tzinfo=timezone.utc)


# ── Fakes ─────────────────────────────────────────────────────────────────────

class FakeAuthor:
    def __init__(self, id: int, name: str) -> None:
        self.id = id
        self.display_name = name


class FakeAttachment:
    def __init__(self, filename: str) -> None:
        self.filename = filename


class FakeReference:
    def __init__(self, message_id: int) -> None:
        self.message_id = message_id
        self.resolved = None


class FakeMessage:
    def __init__(
        self,
        id: int,
        author: FakeAuthor,
        content: str,
        *,
        channel=None,
        reply_to: int | None = None,
        attachments: list[FakeAttachment] | None = None,
        order: int = 0,
    ) -> None:
        self.id = id
        self.author = author
        self.content = content
        self.channel = channel
        self.reference = FakeReference(reply_to) if reply_to else None
        self.attachments = attachments or []
        self.created_at = _EPOCH + timedelta(minutes=order)


class FakeChannel:
    """A channel `context` can read. `guild=None` makes it a DM as far as
    _is_two_party is concerned, which is the branch that matters."""

    def __init__(self, messages: list[FakeMessage], *, guild: object | None = "guild") -> None:
        self.messages = messages
        self.guild = guild
        self.name = "general"
        for m in messages:
            m.channel = self

    def history(self, limit: int):
        # Discord yields newest first; so does this.
        async def gen():
            for m in reversed(self.messages[-limit:]):
                yield m

        return gen()

    async def fetch_message(self, message_id: int) -> FakeMessage:
        for m in self.messages:
            if m.id == message_id:
                return m
        raise LookupError(message_id)


def user(name: str, uid: int = 1) -> FakeAuthor:
    return FakeAuthor(uid, name)


def bot() -> FakeAuthor:
    return FakeAuthor(BOT_ID, BOT_NAME)


# ── Ambient transcript ────────────────────────────────────────────────────────

async def test_guild_channel_becomes_one_recent_block():
    channel = FakeChannel(
        [
            FakeMessage(1, user("Alice", 1), "anyone got the deploy script", order=1),
            FakeMessage(2, user("Bob", 2), "it's in ops/", order=2),
            FakeMessage(3, bot(), "ops/deploy.sh, yes", order=3),
        ]
    )

    messages = await build_conversation(
        channel,
        bot_id=BOT_ID,
        bot_name=BOT_NAME,
        current=ChatMessage(role="user", content="Alice: thanks"),
    )

    assert len(messages) == 2
    ambient, current = messages
    assert ambient.ambient is True
    assert ambient.role == "user"
    assert ambient.content.startswith("<recent>")
    assert ambient.content.endswith("</recent>")
    # Speaker names, "Name:" and not "Name said:", ours labelled as ours.
    assert "Alice: anyone got the deploy script" in ambient.content
    assert f"{BOT_NAME}: ops/deploy.sh, yes" in ambient.content
    assert "said:" not in ambient.content
    assert current.content == "Alice: thanks"


async def test_dm_is_role_native_with_no_name_prefixes():
    channel = FakeChannel(
        [
            FakeMessage(1, user("Alice", 1), "hey", order=1),
            FakeMessage(2, bot(), "hello", order=2),
        ],
        guild=None,
    )

    messages = await build_conversation(
        channel,
        bot_id=BOT_ID,
        bot_name=BOT_NAME,
        current=ChatMessage(role="user", content="how are you"),
    )

    assert [(m.role, m.content) for m in messages] == [
        ("user", "hey"),
        ("assistant", "hello"),
        ("user", "how are you"),
    ]
    assert not any(m.ambient for m in messages)


async def test_ambient_lines_are_truncated_and_name_attachments():
    long_line = "x" * (AMBIENT_LINE_CHARS + 500)
    channel = FakeChannel(
        [
            FakeMessage(1, user("Alice", 1), long_line, order=1),
            FakeMessage(
                2, user("Bob", 2), "see attached", attachments=[FakeAttachment("spec.pdf")], order=2
            ),
        ]
    )

    messages = await build_conversation(
        channel,
        bot_id=BOT_ID,
        bot_name=BOT_NAME,
        current=ChatMessage(role="user", content="?"),
    )

    ambient = messages[0].content
    assert "…" in ambient
    assert len(ambient) < len(long_line)
    # Named, not fetched: reading every PDF in the scroll-back is what the
    # line cap exists to avoid.
    assert "[file: spec.pdf]" in ambient


async def test_bot_artifacts_never_re_enter_as_context():
    reply = "Here you go.\n-# 💬 some-model • 120 tok"
    channel = FakeChannel([FakeMessage(1, bot(), reply, order=1)])

    messages = await build_conversation(
        channel,
        bot_id=BOT_ID,
        bot_name=BOT_NAME,
        current=ChatMessage(role="user", content="thanks"),
    )

    assert "-#" not in messages[0].content
    assert "some-model" not in messages[0].content
    assert "Here you go." in messages[0].content


# ── Reply lineage ─────────────────────────────────────────────────────────────

async def test_reply_chain_is_kept_as_real_turns():
    older = FakeMessage(1, user("Alice", 1), "what's the rag db path", order=1)
    answer = FakeMessage(2, bot(), "data/rag/knowledge.db", order=2, reply_to=1)
    noise = [
        FakeMessage(10 + i, user("Bob", 2), f"unrelated {i}", order=10 + i)
        for i in range(5)
    ]
    trigger = FakeMessage(100, user("Alice", 1), "and the schema?", order=100, reply_to=2)
    channel = FakeChannel([older, answer, *noise, trigger])

    messages = await build_conversation(
        channel,
        bot_id=BOT_ID,
        bot_name=BOT_NAME,
        current=ChatMessage(role="user", content="Alice: and the schema?"),
        trigger=trigger,
    )

    roles = [m.role for m in messages]
    # <recent> block, then the chain as real turns, then the question.
    assert roles == ["user", "user", "assistant", "user"]
    assert messages[1].content == "Alice: what's the rag db path"
    assert messages[2].content == "data/rag/knowledge.db"
    # Lineage is pulled out of the ambient block rather than repeated in it.
    assert "what's the rag db path" not in messages[0].content
    # …and the trigger itself never appears twice.
    assert "and the schema?" not in messages[0].content


async def test_lineage_walk_is_bounded():
    chain = [FakeMessage(1, user("Alice", 1), "m1", order=1)]
    for i in range(2, 12):
        chain.append(
            FakeMessage(i, user("Alice", 1), f"m{i}", order=i, reply_to=i - 1)
        )
    FakeChannel(chain)  # binds each message to a channel that can fetch the rest

    lineage = await context._reply_lineage(chain[-1], BOT_ID)
    assert len(lineage) == context.LINEAGE_HOPS


# ── Merging ───────────────────────────────────────────────────────────────────

def test_consecutive_same_role_turns_are_merged():
    merged = context._merge_same_role(
        [
            ChatMessage(role="user", content="one"),
            ChatMessage(role="user", content="two"),
            ChatMessage(role="assistant", content="three"),
        ]
    )
    assert [(m.role, m.content) for m in merged] == [
        ("user", "one\n\ntwo"),
        ("assistant", "three"),
    ]


def test_messages_with_images_are_never_merged():
    merged = context._merge_same_role(
        [
            ChatMessage(role="user", content="look", images=["b64"]),
            ChatMessage(role="user", content="at this"),
        ]
    )
    assert len(merged) == 2


# ── Budget ────────────────────────────────────────────────────────────────────

def test_reserve_scales_down_with_the_window():
    assert response_reserve(32768) == 1024
    assert response_reserve(8192) == 1024
    assert response_reserve(4096) == 512
    assert response_reserve(512) == 256  # floor: never reserve nothing


def test_current_message_survives_a_window_it_cannot_fit():
    huge = ChatMessage(role="user", content="x" * 40_000)
    kept = fit_messages_to_context(
        system_prompt="sys",
        messages=[ChatMessage(role="user", content="old"), huge],
        tools=None,
        context_length=2048,
    )
    assert kept == [huge]


def test_ambient_block_is_trimmed_line_by_line_not_dropped_whole():
    lines = [f"Alice: message number {i} " + "y" * 100 for i in range(60)]
    ambient = ChatMessage(
        role="user", content=tag("recent", "\n".join(lines)), ambient=True
    )
    current = ChatMessage(role="user", content="what did I just say")

    kept = fit_messages_to_context(
        system_prompt="sys",
        messages=[ambient, current],
        tools=None,
        context_length=2048,
    )

    assert len(kept) == 2
    trimmed = kept[0]
    assert trimmed.ambient is True
    assert trimmed.content.startswith("<recent>")
    # Something survived, but not everything…
    assert len(trimmed.content) < len(ambient.content)
    # …and what survived is the *newest* end of the channel.
    assert "message number 59" in trimmed.content
    assert "message number 0 " not in trimmed.content


def test_tools_are_charged_against_the_budget():
    def a_tool(query: str) -> str:
        return ""

    # A toolset big enough to eat the window on its own — a dozen MCP tools
    # is not far off this, which is the case that used to go out anyway.
    a_tool.__doc__ = "z" * 16_000

    messages = [
        ChatMessage(role="user", content="old " * 200),
        ChatMessage(role="user", content="new"),
    ]
    without = fit_messages_to_context(
        system_prompt="sys", messages=messages, tools=None, context_length=4096
    )
    with_tools = fit_messages_to_context(
        system_prompt="sys", messages=messages, tools=[a_tool], context_length=4096
    )
    assert len(without) == 2
    assert len(with_tools) == 1


def test_conversation_never_starts_on_an_assistant_turn():
    kept = fit_messages_to_context(
        system_prompt="sys",
        messages=[
            ChatMessage(role="assistant", content="I said this first"),
            ChatMessage(role="user", content="and I replied"),
        ],
        tools=None,
        context_length=8192,
    )
    assert [m.role for m in kept] == ["user"]


# ── Shared transcript (/tldr) ─────────────────────────────────────────────────

async def test_tldr_transcript_shares_the_ambient_format_and_cleaning():
    channel = FakeChannel(
        [
            FakeMessage(1, user("Alice", 1), "ship it?", order=1),
            FakeMessage(2, bot(), "Sure.\n-# 💬 model • 12 tok", order=2),
        ]
    )

    transcript, count = await channel_transcript(
        channel, bot_id=BOT_ID, bot_name=BOT_NAME, take=10
    )

    assert count == 2
    assert transcript == "Alice: ship it?\nBananaBot: Sure."
    assert "-#" not in transcript


# ── Markup ────────────────────────────────────────────────────────────────────

def test_tag_shape():
    assert tag("file", "body", name="a.txt") == '<file name="a.txt">\nbody\n</file>'
    # No attribute when the value is empty, and quotes can't break the tag.
    assert tag("env", "x") == "<env>\nx\n</env>"
    assert tag("file", "b", name='we"ird').startswith('<file name="weird">')


@pytest.mark.parametrize(
    "artifact",
    [
        "\n-# 💬 model • 10 tok",
        "\n🗑️ *Cancelled.*",
        "\n⚠️ *(Response cut short — hit the limit)*",
    ],
)
def test_clean_bot_message_strips_every_decoration(artifact: str):
    assert clean_bot_message(f"real content{artifact}") == "real content"
