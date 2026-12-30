"""The message record: SQLite storage, bounds, and its role in context."""
from __future__ import annotations

import asyncio
import os
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import pytest

from bananabot.pipeline import context
from bananabot.platform.discord import channel_prompt
from bananabot.settings.config import config
from bananabot.platform import record
from bananabot.platform.discord.convert import to_message
from bananabot.interfaces.messages import Attachment, Conversation, Message, User

_T0 = datetime.now(timezone.utc).replace(microsecond=0) - timedelta(days=1)
BOT = 4242


@pytest.fixture(autouse=True)
def _db(tmp_path, monkeypatch):
    """A private database per test, and default bounds."""
    monkeypatch.setenv("CONFIG_PATH", str(tmp_path / "config.json"))
    monkeypatch.setattr(config, "message_record_per_conversation", 200)
    monkeypatch.setattr(config, "message_record_retention_days", 30)
    monkeypatch.setattr(record, "_last_age_sweep", 0.0)
    context._anchors.clear()
    yield
    context._anchors.clear()
    record.close()


def make(n: int, *, conv="discord:1", text=None, at=None, author="discord:7", name="Alice",
         bot=False, **kw) -> Message:
    return Message(
        id=f"discord:{n}",
        conversation=Conversation(conv, "group", None, "general"),
        author=User(author, name, bot),
        text=f"message {n}" if text is None else text,
        created_at=at or _T0 + timedelta(minutes=n),
        **kw,
    )


async def test_insert_get_and_recent_are_oldest_first():
    await record.record_many([make(3), make(1), make(2)])
    assert (await record.get("discord:1", "discord:2")).text == "message 2"
    assert await record.get("discord:1", "discord:99") is None
    assert [m.text for m in await record.recent("discord:1", 10)] == [
        "message 1", "message 2", "message 3",
    ]
    assert [m.text for m in await record.recent("discord:1", 2)] == ["message 2", "message 3"]
    before = _T0 + timedelta(minutes=3)
    assert [m.id for m in await record.recent("discord:1", 10, before=before)] == [
        "discord:1", "discord:2",
    ]


async def test_conversations_are_separate():
    await record.record_many([make(1), make(1, conv="discord:2", text="elsewhere")])
    assert [m.text for m in await record.recent("discord:2", 5)] == ["elsewhere"]


async def test_round_trip_keeps_everything_the_core_reads():
    original = make(
        5,
        extras="[poll] who?",
        reply_to="discord:3",
        bot=True,
        attachments=(
            Attachment("9", "a.png", "image/png", 12, "https://cdn/a.png"),
            Attachment("10", "v.ogg", "audio/ogg", 3, "https://cdn/v.ogg", True, 2.5),
        ),
    )
    await record.record(original)
    back = await record.get("discord:1", "discord:5")
    assert back == original  # raw / fetch hooks don't take part in equality
    assert back.author.is_bot and back.conversation.name == "general"
    assert back.attachments[1].is_voice and back.attachments[1].duration == 2.5


async def test_attachment_fetch_downloads_by_url(monkeypatch):
    from bananabot.pipeline import attachments

    seen = []

    async def fake_download(att):
        seen.append(att.url)
        return b"bytes"

    monkeypatch.setattr(attachments, "_download", fake_download)
    await record.record(make(1, attachments=(Attachment("9", "a.txt", "text/plain", 5, "https://cdn/a.txt"),)))
    back = await record.get("discord:1", "discord:1")
    assert await back.attachments[0].fetch() == b"bytes"
    assert seen == ["https://cdn/a.txt"]


async def test_edit_updates_text_and_keeps_extras_unless_given():
    await record.record(make(1, extras="[embed] x"))
    await record.mark_edited("discord:1", "discord:1", "edited")
    m = await record.get("discord:1", "discord:1")
    assert (m.text, m.extras) == ("edited", "[embed] x")
    assert m.edited_at is not None
    await record.mark_edited("discord:1", "discord:1", "again", "")
    assert (await record.get("discord:1", "discord:1")).extras == ""


async def test_delete_and_bulk_delete_hide_messages():
    await record.record_many([make(i) for i in range(1, 6)])
    await record.mark_deleted("discord:1", "discord:2")
    await record.mark_bulk_deleted("discord:1", ["discord:3", "discord:4"])
    assert [m.id for m in await record.recent("discord:1", 10)] == ["discord:1", "discord:5"]
    assert await record.get("discord:1", "discord:2") is None


async def test_a_late_write_through_does_not_resurrect_a_deleted_message():
    await record.record(make(1))
    await record.mark_deleted("discord:1", "discord:1")
    await record.record(make(1, text="stale"))
    assert await record.recent("discord:1", 10) == []


async def test_per_conversation_cap_keeps_the_newest(monkeypatch):
    monkeypatch.setattr(config, "message_record_per_conversation", 3)
    await record.record_many([make(i) for i in range(1, 8)])
    await record.record(make(1, conv="discord:2"))
    assert [m.id for m in await record.recent("discord:1", 10)] == [
        "discord:5", "discord:6", "discord:7",
    ]
    assert len(await record.recent("discord:2", 10)) == 1


async def test_retention_drops_old_messages(monkeypatch):
    now = datetime.now(timezone.utc)
    old = make(1, at=now - timedelta(days=40))
    fresh = make(2, at=now - timedelta(days=1))
    await record.record_many([old, fresh])
    assert [m.id for m in await record.recent("discord:1", 10)] == ["discord:2"]
    monkeypatch.setattr(config, "message_record_retention_days", 1)
    monkeypatch.setattr(record, "_last_age_sweep", 0.0)
    await record.record(make(3, at=now))
    assert [m.id for m in await record.recent("discord:1", 10)] == ["discord:3"]


async def test_zero_turns_recording_off(monkeypatch):
    monkeypatch.setattr(config, "message_record_per_conversation", 0)
    await record.record(make(1))
    assert not record.enabled()
    assert await record.recent("discord:1", 10) == []


async def test_database_follows_config_path(tmp_path, monkeypatch):
    await record.record(make(1))
    assert os.path.exists(tmp_path / "messages.db")
    other = tmp_path / "elsewhere"
    monkeypatch.setenv("CONFIG_PATH", str(other / "config.json"))
    assert record.db_path() == str(other / "messages.db")
    assert await record.recent("discord:1", 10) == []


async def test_a_broken_database_never_raises(tmp_path):
    (tmp_path / "messages.db").write_text("not a database")
    await record.record(make(1))
    assert await record.recent("discord:1", 10) == []
    await record.mark_deleted("discord:1", "discord:1")


def test_settings_have_code_defaults():
    from bananabot.settings import runtime_settings as rs

    for name in ("message_record_per_conversation", "message_record_retention_days"):
        assert name in rs._DEFAULTS_BY_ATTR
    assert rs._DEFAULTS_BY_ATTR["message_record_per_conversation"] == 200
    assert rs._DEFAULTS_BY_ATTR["message_record_retention_days"] == 30


# ── In context ────────────────────────────────────────────────────────────────

def _discord_msg(mid, who, content, channel):
    return SimpleNamespace(
        id=mid, author=who, content=content, clean_content=content, reference=None,
        attachments=[], embeds=[], poll=None, mentions=[], channel=channel,
        created_at=_T0 + timedelta(minutes=mid),
    )


class _Channel:
    def __init__(self, cid, messages=(), *, fail=False, history=True):
        self.id, self.name, self.guild = cid, "general", None
        self.messages, self.fail = list(messages), fail
        if history:
            self.history = self._history

    def _history(self, limit):
        async def gen():
            if self.fail:
                raise RuntimeError("discord is down")
            for m in reversed(self.messages[-limit:]):
                yield m

        return gen()


ALICE = SimpleNamespace(id=7, display_name="Alice", bot=False)
SELF = SimpleNamespace(id=BOT, display_name="BananaBot", bot=True)


async def _flush():
    for _ in range(50):
        if not context._record_tasks:
            return
        await asyncio.sleep(0.01)


async def _window(channel, **kw):
    turns = await channel_prompt.build_conversation(
        channel, bot_id=BOT, bot_name="BananaBot", text="?", speaker="Alice", **kw
    )
    return turns[0].content


async def test_history_is_written_through():
    ch = _Channel(31)
    ch.messages = [_discord_msg(1, ALICE, "hello there", ch), _discord_msg(2, SELF, "hi", ch)]
    await _window(ch)
    await _flush()
    stored = await record.recent("discord:31", 10)
    assert [(m.id, m.text, m.author.is_bot) for m in stored] == [
        ("discord:1", "hello there", False), ("discord:2", "hi", True),
    ]


async def test_failed_history_falls_back_to_the_record():
    ch = _Channel(32)
    ch.messages = [_discord_msg(1, ALICE, "remembered line", ch)]
    await _window(ch)
    await _flush()
    context._anchors.clear()

    ch.fail = True
    assert "<M 1 Alice>remembered line</M>" in await _window(ch)


async def test_a_channel_without_history_is_served_from_the_record():
    await record.record_many([
        make(1, conv="discord:33", text="from the record"),
        make(2, conv="discord:33", text="@bot ping", author=f"discord:{BOT}", name="BananaBot", bot=True),
    ])
    ch = _Channel(33, history=False)
    window = await _window(ch)
    assert "<M 1 Alice>from the record</M>" in window
    assert "<M 2 BananaBot>@bot ping</M>" in window


async def test_deleted_messages_leave_the_fallback_window():
    await record.record_many([make(1, conv="discord:34"), make(2, conv="discord:34")])
    await record.mark_deleted("discord:34", "discord:1")
    window = await _window(_Channel(34, history=False))
    assert "message 1" not in window and "message 2" in window


async def test_conversion_carries_extras_and_own_embeds_are_skipped():
    import discord

    embed = discord.Embed(title="Giveaway", description="win things")
    msg = SimpleNamespace(
        id=5, author=ALICE, content="", clean_content="", reference=None, attachments=[],
        embeds=[embed], poll=None, mentions=[], channel=SimpleNamespace(id=1, guild=None),
        created_at=_T0,
    )
    assert "[embed] Giveaway" in to_message(msg, bot_id=BOT).extras
    msg.author = SELF
    assert to_message(msg, bot_id=BOT).extras == ""


# ── The gateway cog ───────────────────────────────────────────────────────────

async def test_cog_records_messages_edits_and_deletions():
    from bananabot.platform.discord.cogs.record import RecordCog

    cog = RecordCog(SimpleNamespace(user=SimpleNamespace(id=BOT)))
    ch = _Channel(41)
    first = _discord_msg(1, SELF, "thinking…", ch)
    await cog.on_message(first)
    await cog.on_message(_discord_msg(2, SimpleNamespace(id=9, display_name="Other", bot=True), "beep", ch))
    assert [m.author.is_bot for m in await record.recent("discord:41", 10)] == [True, True]

    first.content = first.clean_content = "the final answer"
    await cog.on_raw_message_edit(SimpleNamespace(channel_id=41, message_id=1, message=first, data={}))
    await cog.on_raw_message_edit(
        SimpleNamespace(channel_id=41, message_id=2, message=None, data={"content": "boop"})
    )
    assert [m.text for m in await record.recent("discord:41", 10)] == ["the final answer", "boop"]

    await cog.on_raw_message_delete(SimpleNamespace(channel_id=41, message_id=1))
    await cog.on_raw_bulk_message_delete(SimpleNamespace(channel_id=41, message_ids={2}))
    assert await record.recent("discord:41", 10) == []


async def test_sweep_purges_old_messages_with_recording_off(monkeypatch):
    now = datetime.now(timezone.utc)
    await record.record_many([make(1, at=now - timedelta(days=3)), make(2, at=now)])
    # Recording goes off, then the retention is shortened: no new message will
    # ever trigger the in-write sweep again.
    monkeypatch.setattr(config, "message_record_per_conversation", 0)
    monkeypatch.setattr(config, "message_record_retention_days", 1)
    assert await record.sweep() == 1
    monkeypatch.setattr(config, "message_record_per_conversation", 200)
    assert [m.id for m in await record.recent("discord:1", 10)] == ["discord:2"]


async def test_sweep_does_not_create_the_database(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "message_record_per_conversation", 0)
    assert await record.sweep() == 0
    assert not os.path.exists(tmp_path / "messages.db")


async def test_one_connection_is_reused(monkeypatch):
    opened = []
    real = record._open
    monkeypatch.setattr(record, "_open", lambda path: (opened.append(path), real(path))[1])
    for n in range(5):
        await record.record(make(n))
    await record.recent("discord:1", 10)
    assert len(opened) == 1
