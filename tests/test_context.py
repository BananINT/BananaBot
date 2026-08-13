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
os.environ.setdefault("DISCORD_TOKEN", "x")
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


class FakeReaction:
    """Unicode reactions carry a plain str emoji; custom ones carry an object
    with a `.name`, which is the half worth rendering."""

    def __init__(self, emoji, count: int = 1) -> None:
        self.emoji = emoji
        self.count = count


class FakeCustomEmoji:
    def __init__(self, name: str) -> None:
        self.name = name

    def __str__(self) -> str:
        return f"<:{self.name}:123456789>"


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
        reactions: list[FakeReaction] | None = None,
        order: int = 0,
    ) -> None:
        self.id = id
        self.author = author
        self.content = content
        self.channel = channel
        self.reference = FakeReference(reply_to) if reply_to else None
        self.attachments = attachments or []
        self.reactions = reactions or []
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


# ── Flat channel history ──────────────────────────────────────────────────────

async def test_history_is_one_named_turn_per_message_in_order():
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
        current=ChatMessage(role="user", content="thanks"),
        speaker="Alice",
    )

    # No tagged blob and no lifted-out chain: the channel, then the question.
    assert [(m.role, m.content) for m in messages] == [
        ("user", "Alice: anyone got the deploy script"),
        ("user", "Bob: it's in ops/"),
        ("assistant", f"{BOT_NAME}: ops/deploy.sh, yes"),
        ("user", "Alice: thanks"),
    ]
    assert "<recent>" not in "".join(m.content for m in messages)
    assert "said:" not in "".join(m.content for m in messages)
    # Only the history is droppable; the question is not.
    assert [m.ambient for m in messages] == [True, True, True, False]


async def test_a_dm_is_named_the_same_way_as_a_guild():
    """One format everywhere. A DM used to drop every speaker prefix, which
    made the same conversation render two different ways depending on where
    it happened — and left a group DM, which has more than two speakers,
    with no way to tell them apart."""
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
        speaker="Alice",
    )

    assert [(m.role, m.content) for m in messages] == [
        ("user", "Alice: hey"),
        ("assistant", f"{BOT_NAME}: hello"),
        ("user", "Alice: how are you"),
    ]


async def test_history_lines_are_truncated_and_name_attachments():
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

    assert "…" in messages[0].content
    assert len(messages[0].content) < len(long_line)
    # Named, not fetched: reading every PDF in the scroll-back is what the
    # line cap exists to avoid.
    assert "[file: spec.pdf]" in messages[1].content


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


def test_a_squeezed_code_block_leaves_nothing_behind():
    """The whole squeeze line goes, attachment mention included.

    live_view appends " — attached as `snippet-N.ext`" after the char/line
    count, and a rule that stopped at the count left that fragment as a line of
    its own — harness prose in a turn attributed to the model, in place of the
    code it actually wrote."""
    from bananabot.helpers import render_code_squeeze

    line = render_code_squeeze("python", "def foo():\n    return 1\n" * 20)
    line += " — attached as `snippet-1.py`"
    cleaned = clean_bot_message(f"Voilà le script :\n\n{line}\n\nDis-moi.")

    assert cleaned == "Voilà le script :\n\nDis-moi."
    assert "attached as" not in cleaned
    assert "💻" not in cleaned
    assert "chars," not in cleaned


async def test_our_own_name_is_never_written_twice():
    """Assembly names our turns, so a `BananaBot:` opener the model wrote
    itself gets prefixed again on the next read. Left in, the doubling is a
    shape that appears nowhere in the channel and that the model then copies,
    deeper every turn."""
    channel = FakeChannel(
        [
            FakeMessage(1, bot(), f"{BOT_NAME}: sure, here it is.", order=1),
            FakeMessage(2, bot(), f"{BOT_NAME}: {BOT_NAME}: and again.", order=2),
        ]
    )

    messages = await build_conversation(
        channel,
        bot_id=BOT_ID,
        bot_name=BOT_NAME,
        current=ChatMessage(role="user", content="thanks"),
    )

    assert messages[0].content == f"{BOT_NAME}: sure, here it is."
    assert messages[1].content == f"{BOT_NAME}: and again."


def test_a_quoted_name_further_down_a_reply_is_left_alone():
    """Leading only — a reply that quotes the transcript format is talking
    about it, not mislabeling itself."""
    quoted = f"Your lines look like this:\n\n{BOT_NAME}: hello"
    assert clean_bot_message(quoted, name=BOT_NAME) == quoted


async def test_a_message_that_is_only_our_name_drops_out_of_the_history():
    """It carries nothing the model said, so it's not a turn — `_recent_messages`
    filters it the same way it filters a reply that was pure footer."""
    channel = FakeChannel(
        [
            FakeMessage(1, bot(), f"{BOT_NAME}:", order=1),
            FakeMessage(2, user("Alice", 1), "hello?", order=2),
        ]
    )

    messages = await build_conversation(
        channel,
        bot_id=BOT_ID,
        bot_name=BOT_NAME,
        current=ChatMessage(role="user", content="?"),
    )

    assert [m.content for m in messages] == ["Alice: hello?", "?"]


# ── Replies and reactions ─────────────────────────────────────────────────────

async def test_a_reply_is_annotated_in_place_not_lifted_out_of_the_channel():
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
        current=ChatMessage(role="user", content="and the schema?"),
        speaker="Alice",
        trigger=trigger,
    )

    # Everything in the channel, in channel order — the replied-to messages
    # stay where they happened instead of being hoisted to the front.
    assert [m.content.splitlines()[-1] for m in messages] == [
        "Alice: what's the rag db path",
        f"{BOT_NAME}: data/rag/knowledge.db",
        *[f"Bob: unrelated {i}" for i in range(5)],
        "Alice: and the schema?",
    ]
    # The reply target is written on the message that answers it, above it.
    assert messages[1].content.startswith("↳ Alice: what's the rag db path")
    assert messages[-1].content.startswith(f"↳ {BOT_NAME}: data/rag/knowledge.db")
    # The trigger appears once: as `current`, never also from history.
    assert sum("and the schema?" in m.content for m in messages) == 1


async def test_reply_excerpt_is_capped():
    long_body = "y" * (context.REPLY_EXCERPT_CHARS + 200)
    parent = FakeMessage(1, user("Alice", 1), long_body, order=1)
    child = FakeMessage(2, user("Bob", 2), "what?", order=2, reply_to=1)
    channel = FakeChannel([parent, child])

    messages = await build_conversation(
        channel,
        bot_id=BOT_ID,
        bot_name=BOT_NAME,
        current=ChatMessage(role="user", content="?"),
    )

    reply_line = messages[1].content.splitlines()[0]
    assert reply_line.startswith("↳ Alice: ")
    assert reply_line.endswith("…")
    assert len(reply_line) < len(long_body)


async def test_reply_fetches_are_bounded():
    """A reply whose parent fell outside the window costs a round trip, so
    only so many are chased. The rest still render, just without a quote."""
    messages_in_channel = [
        FakeMessage(1000 + i, user("Bob", 2), f"m{i}", order=i, reply_to=i)
        for i in range(context.MAX_REPLY_FETCHES + 3)
    ]
    channel = FakeChannel(messages_in_channel)
    channel.fetch_calls = 0
    original = channel.fetch_message

    async def counting_fetch(message_id: int):
        channel.fetch_calls += 1
        return await original(message_id)

    channel.fetch_message = counting_fetch

    await build_conversation(
        channel,
        bot_id=BOT_ID,
        bot_name=BOT_NAME,
        current=ChatMessage(role="user", content="?"),
    )

    assert channel.fetch_calls <= context.MAX_REPLY_FETCHES


async def test_reactions_are_listed_under_the_message():
    channel = FakeChannel(
        [
            FakeMessage(
                1,
                user("Alice", 1),
                "ship it",
                order=1,
                reactions=[FakeReaction("👍", 3), FakeReaction(FakeCustomEmoji("banana"), 1)],
            ),
        ]
    )

    messages = await build_conversation(
        channel,
        bot_id=BOT_ID,
        bot_name=BOT_NAME,
        current=ChatMessage(role="user", content="?"),
    )

    # Under the message, and a custom emoji keeps its name, not its id.
    assert messages[0].content == "Alice: ship it\n[👍 x3, :banana:]"


async def test_a_message_with_no_reactions_gets_no_bracket_line():
    channel = FakeChannel([FakeMessage(1, user("Alice", 1), "plain", order=1)])
    messages = await build_conversation(
        channel,
        bot_id=BOT_ID,
        bot_name=BOT_NAME,
        current=ChatMessage(role="user", content="?"),
    )
    assert messages[0].content == "Alice: plain"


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


def test_scroll_back_merges_too_so_the_role_sequence_stays_legal():
    """Four people speaking before we answer is four `user` turns in a row,
    which Anthropic rejects outright. The names inside carry what the role
    split used to, so folding them costs nothing."""
    merged = context._merge_same_role(
        [
            ChatMessage(role="user", content="Alice: one", ambient=True),
            ChatMessage(role="user", content="Bob: two", ambient=True),
            ChatMessage(role="user", content="Alice: three"),
        ]
    )
    assert [m.content for m in merged] == ["Alice: one\n\nBob: two\n\nAlice: three"]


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


def test_history_is_trimmed_message_by_message_not_dropped_whole():
    history = [
        ChatMessage(
            role="user", content=f"Alice: message number {i} " + "y" * 100, ambient=True
        )
        for i in range(60)
    ]
    current = ChatMessage(role="user", content="what did I just say")

    kept = fit_messages_to_context(
        system_prompt="sys",
        messages=[*history, current],
        tools=None,
        context_length=2048,
    )

    # Same-role turns fold into one block on the way out, so this is the
    # whole conversation: what survived of the channel, then the question.
    assert len(kept) == 1
    survived = kept[0].content
    # Something survived, but not everything…
    assert len(survived) < sum(len(m.content) for m in history)
    # …and what survived is the *newest* end of the channel.
    assert "message number 59" in survived
    assert "message number 0 " not in survived
    assert survived.endswith("what did I just say")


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
    # Counted by what survives, not by turn count: the merge folds a kept
    # run of same-role turns into one block on the way out.
    assert "old" in without[-1].content
    assert "old" not in with_tools[-1].content
    assert with_tools[-1].content == "new"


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
